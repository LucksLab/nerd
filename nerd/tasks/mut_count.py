"""The mut_count task: one mut_count result per sample (or derived sample).

The selection is the step's (:func:`nerd.steps.mut_count.select_mut_count`
and :func:`~nerd.steps.mut_count.select_derived_mut_count`), plus
``exclude`` and ``missing_only``. What the step leaves to the task is the
job: one shell script that, per sample, writes the target FASTA, stages or
locates the FASTQs, makes a derived sample's FASTQs, and runs the plugin
into ``artifacts/<sample>/``. It is 0.2's script, so a job behaves the same
on every executor:

* local FASTQs are used where they are, or staged into the job's work
  directory for an executor on another computer (unless its profile says
  ``shared_filesystem``);
* FASTQs on a remote HPC (``fq_source: remote_hpc:<alias>``) are read in
  place, so the job must run on the ``ssh_slurm`` profile named ``<alias>``;
* SRA sources are refused;
* a ShapeMapper container, when the tool config asks for one, is prepared
  on the execution host and recorded in ``core_container_provenance``.

Detached, a selection that spans two or more reaction groups fans out into
one job per group (each sample once, in the first group naming it; samples
and derived samples named directly share one more job), so the groups run in
parallel on Slurm.

Task-level QC adds ``untreated_to_treated_rate_ratio`` for each reaction
group the task touched (median untreated modrate over median treated
modrate, pooling each member's most recent usable result) and
``samples_skipped`` (units whose result was not recorded as usable).
"""

from __future__ import annotations

import re
import shlex
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from nerd import qc
from nerd.errors import ConfigError, NerdUserError, SelectionError
from nerd.fastq_sources import LOCAL, SRA, local_fastq_paths, normalize_source, remote_alias, remote_fastq_paths
from nerd.pipeline.plugins.mutcount import load_mutcount_plugin
from nerd.pipeline.plugins.mutcount import outputs as mc_outputs
from nerd.scheduler.profiles import ExecutorProfile
from nerd.steps import mut_count as mc
from nerd.steps.common import Recorded, Unit, resolve_groups, resolve_samples
from nerd.steps.stores import Workspace
from nerd.store import schema
from nerd.tasks.base import Skipped, StepTask, TaskRun
from nerd.tasks.derived import materializer_for
from nerd.specs.workflows import MutCountOptions as MutCountTaskOptions, as_list

ACTIVE_STATUSES = tuple(schema.USABLE_STATUSES) + ("pending", "running")
SEPARATOR = "#" * 80
_SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]+")
#: What a job writes that collection reads back (relative to its work directory).
STAGE_OUT = [
    "artifacts/*/*_profile.txt", "artifacts/*/*_profile.txtga",
    "artifacts/*/per_read_histogram.txt", "artifacts/*/per_read_histogram.txtga",
    "*_shapemapper_log.txt", ".nerd-exit/*",
]
#: Each sample's exit code, ``.nerd-exit/<sample name>`` in the job's work directory (see :func:`unit_block`).
EXIT_DIR = ".nerd-exit"


def unit_block(name: str, commands: Sequence[str]) -> List[str]:
    """One sample's commands, run so that its failure does not stop the samples after it.

    The commands run in a subshell with ``set -euo pipefail``; its exit
    code goes to ``.nerd-exit/<name>``.
    """
    quoted = _q(name)
    return ["(", "set -euo pipefail"] + list(commands) + [
        ")", "nerd_rc=$?", "printf '%%s\\n' \"$nerd_rc\" > %s/%s" % (EXIT_DIR, quoted),
        'if [ "$nerd_rc" -eq 0 ]; then nerd_ok=$((nerd_ok + 1)); '
        'else nerd_failed=$((nerd_failed + 1)); nerd_last=$nerd_rc; fi']


#: The job ends with a failure (the last failed sample's exit code, its error the log's last line) only
#: when every sample failed; otherwise each sample's result says how it went.
_JOB_HEAD = "set -uo pipefail\nmkdir -p .nerd-tmp %s\nnerd_ok=0\nnerd_failed=0\nnerd_last=0\n" % EXIT_DIR
_JOB_TAIL = ('if [ "$nerd_ok" -eq 0 ] && [ "$nerd_failed" -gt 0 ]; then exit "$nerd_last"; fi\n'
             'echo "nerd: $nerd_ok sample(s) ran, $nerd_failed failed"\n')
#: Generated output a retry clears before reusing a work directory.
RETRY_OUTPUTS = ("artifacts", "shapemapper_temp")
SAMPLES_PARTITION = "samples"


@dataclass
class Job:
    """One job script and what it needs moved."""

    script: str
    stage_in: List[Dict[str, str]] = field(default_factory=list)
    stage_out: List[str] = field(default_factory=list)
    #: Units that could not be prepared, and why (they are recorded as failed).
    failures: Dict[str, str] = field(default_factory=dict)
    commands: List[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.commands


def _q(value: Any) -> str:
    return shlex.quote(str(value))


def fasta_text(nucleotides: Sequence[Mapping[str, Any]], header: str) -> str:
    """The FASTA the plugin reads: T for U, primers (regions 0 and 2) lower case."""
    chars = []
    for nt in sorted(nucleotides, key=lambda item: int(item["site"])):
        base = str(nt.get("base", "")).strip().upper()
        base = "T" if base == "U" else base
        chars.append(base.lower() if str(nt.get("base_region", "")).strip() in {"0", "2"} else base)
    return ">%s\n%s\n" % (header, "".join(chars))


class MutCountTask(StepTask):
    workflow = "mut_count"
    step = "mut_count"
    external = True
    options: MutCountTaskOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        #: sample ID -> labels of the named reaction groups it is in (selection order).
        self.named_groups: Dict[str, List[str]] = {}

    # -- settings ---------------------------------------------------------------

    @property
    def tool_cfg(self) -> Dict[str, Any]:
        tool = self.options.tool
        if tool is None:
            return {}
        return {key: value for key, value in tool.model_dump().items() if value is not None}

    def tool(self) -> Optional[str]:
        return str(self.options.plugin or mc.DEFAULT_PLUGIN).strip().lower()

    def tool_version(self) -> Optional[str]:
        version = self.tool_cfg.get("version")
        return str(version) if version not in (None, "") else None

    def n_proc(self) -> Optional[int]:
        value = (self.options.params or {}).get("n_proc")
        return int(value) if value else None

    def _select_args(self) -> Dict[str, Any]:
        return {"plugin": self.tool(), "params": self.options.params, "version": self.tool_version()}

    # -- select ---------------------------------------------------------------

    def select(self, ws: Workspace, only: Optional[Iterable[Tuple[str, str]]] = None) -> List[Unit]:
        """The units to count; ``only`` re-selects exactly these (subject_kind, subject_id) pairs."""
        if only is not None:
            pairs = list(only)
            units = mc.select_mut_count(ws, samples=[i for k, i in pairs if k == "sample"], **self._select_args()) \
                if any(k == "sample" for k, _ in pairs) else []
            units += mc.select_derived_mut_count(ws, [i for k, i in pairs if k == "derived_sample"],
                                                 **self._select_args())
            return units
        o = self.options
        groups = as_list(o.reaction_groups)
        samples = as_list(o.samples)
        derived = as_list(o.derived_samples)
        if o.missing_only and not (groups or samples or derived):
            samples = [str(r[0]) for r in ws.inputs.execute("SELECT id FROM samples ORDER BY sample_name, id")]
            if not samples:
                raise SelectionError("The inputs have no samples.", hint="Import samples with the create task first.")
        for group in resolve_groups(ws.inputs, groups):
            for row in ws.inputs.execute("SELECT sample_id FROM reaction_group_members WHERE group_id = ?",
                                         (str(group["id"]),)):
                self.named_groups.setdefault(str(row[0]), []).append(str(group["label"]))
        units: List[Unit] = []
        if groups or samples:
            units = mc.select_mut_count(ws, samples=samples, reaction_groups=groups, **self._select_args())
        units += mc.select_derived_mut_count(ws, derived, **self._select_args())
        excluded = {str(row["id"]) for row in resolve_samples(ws.inputs, as_list(o.exclude))}
        kept = []
        for unit in units:
            if unit.subject_id in excluded:
                self.skipped.append(Skipped(unit.label, "Sample %s is excluded." % unit.label,
                                            unit.subject_kind, unit.subject_id))
            elif o.missing_only and ws.results.latest(self.step, unit.subject_kind, unit.subject_id, owner=o.owner,
                                                      statuses=ACTIVE_STATUSES) is not None:
                self.skipped.append(Skipped(unit.label, "Sample %s already has a mut_count result." % unit.label,
                                            unit.subject_kind, unit.subject_id))
            else:
                kept.append(unit)
        if not kept:
            raise SelectionError("mut_count selected no samples to count.",
                                 hint=" ".join(item.reason for item in self.skipped[:3]) or
                                 "Name samples or reaction groups that have members.")
        return kept

    def partitions(self, units: Sequence[Unit]) -> List[Tuple[str, str, List[Unit]]]:
        """(key, label, units) per job when fanned out: one per named reaction group, plus named samples."""
        by_key: Dict[str, Tuple[str, List[Unit]]] = {}
        for unit in units:
            labels = self.named_groups.get(unit.subject_id) if unit.subject_kind == "sample" else None
            label = labels[0] if labels else None
            key = ("rg-%s" % re.sub(r"[^A-Za-z0-9_.-]+", "_", label)) if label else SAMPLES_PARTITION
            by_key.setdefault(key, (label or "named samples", []))[1].append(unit)
        return [(key, label, items) for key, (label, items) in by_key.items()]

    def describe(self, unit: Unit) -> Dict[str, Any]:
        data: mc.MutCountInput = unit.data
        detail = {"sample": data.sample_name, "fq_source": data.fq_source, "fq_dir": data.fq_dir,
                  "r1": data.r1_file, "r2": data.r2_file}
        if data.derived:
            detail["derived_from"] = data.derived["parent_sample_name"]
            detail["kind"] = data.derived["kind"]
        return detail

    # -- the job --------------------------------------------------------------

    def validate_execution(self, profile: Optional[ExecutorProfile]) -> None:
        """Reject the packaged image placeholder before creating a task or contacting a registry."""
        from nerd.containers import container_requested

        if self.tool() != "shapemapper" or not container_requested(self.tool_cfg):
            return
        container = self.tool_cfg.get("container") or {}
        sif = container.get("sif") if isinstance(container, Mapping) else None
        if not sif and profile is not None:
            sif = profile.options.get("container_sif")
        plugin = load_mutcount_plugin("shapemapper", bin_path=self.tool_cfg.get("bin"), version=self.tool_version())
        plugin.container_spec(self.tool_cfg).validate(str(sif) if sif else None)

    def prepare_execution(self, profile: ExecutorProfile, execution_workdir: str
                          ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """(container execution settings, provenance) when the tool config asks for the container."""
        from nerd.containers import container_requested, prepare_container, provenance_payload

        if self.tool() != "shapemapper" or not container_requested(self.tool_cfg):
            return None, None
        plugin = load_mutcount_plugin("shapemapper", bin_path=self.tool_cfg.get("bin"), version=self.tool_version())
        spec = plugin.container_spec(self.tool_cfg)
        readiness = prepare_container(spec, profile, self.tool_cfg)
        execution = {"runtime": asdict(readiness.runtime), "sif_path": readiness.sif_path,
                     "workdir": execution_workdir, "executable": spec.executable}
        provenance = provenance_payload(spec, readiness, "", profile)
        provenance["workdir"] = execution_workdir
        return execution, provenance

    def build_job(self, units: Sequence[Unit], *, profile: Optional[ExecutorProfile],
                  container_execution: Optional[Mapping[str, Any]] = None) -> Job:
        """The job script for ``units``, run from the job's work directory."""
        executor_type = profile.executor_type if profile is not None else "local"
        shared = bool(profile.options.get("shared_filesystem")) if profile is not None else False
        settings = mc.mut_count_settings(self.tool(), self.options.params, self.tool_version())
        options = dict(settings["params"])
        if self.n_proc():
            options["n_proc"] = self.n_proc()
        mode = options.get("unpaired_mode")
        plugin = load_mutcount_plugin(settings["plugin"], bin_path=self.tool_cfg.get("bin"),
                                      version=self.tool_version(),
                                      container_execution=dict(container_execution) if container_execution else None)
        job = Job(script="", stage_out=list(STAGE_OUT))
        for unit in units:
            data: mc.MutCountInput = unit.data
            try:
                job.commands.extend(unit_block(data.sample_name, self._unit_commands(
                    unit, data, plugin, options, mode, executor_type, shared, profile, job)))
            except Exception as exc:
                job.failures[unit.subject_id] = str(exc)
        job.script = _JOB_HEAD + "\n".join(job.commands) + ("\n" if job.commands else "") + _JOB_TAIL
        job.stage_out = list(dict.fromkeys(job.stage_out))
        return job

    def _unit_commands(self, unit: Unit, data: "mc.MutCountInput", plugin, options, mode, executor_type: str,
                       shared: bool, profile: Optional[ExecutorProfile], job: Job) -> List[str]:
        name = data.sample_name
        if _SAFE_NAME.fullmatch(name) is None:
            raise NerdUserError("Sample name %r has characters an external command cannot take." % name,
                                hint="Use letters, numbers, '.', '_' and '-'.")
        source = normalize_source(data.fq_source)
        if source == SRA:
            raise NerdUserError("Sample %s has SRA FASTQs, which nerd cannot fetch yet." % name,
                                hint="Download them and import the sample with fq_source local.")
        if source == LOCAL:
            r1, r2 = local_fastq_paths(data.fq_dir, data.r1_file, data.r2_file)
        else:
            alias = remote_alias(source)
            if executor_type != "ssh_slurm" or profile is None or profile.name != alias:
                raise NerdUserError("Sample %s has its FASTQs on remote HPC %r, so its job must run there."
                                    % (name, alias), hint="Submit the task with executor %r." % alias)
            r1, r2 = remote_fastq_paths(data.fq_dir, data.r1_file, data.r2_file)
        sample_dir = PurePosixPath("artifacts") / name
        target = sample_dir / "target.fa"
        commands = ["mkdir -p %s" % _q(sample_dir),
                    "cat > %s << 'EOF'\n%sEOF" % (_q(target), fasta_text(data.nucleotides, name))]
        stage = source == LOCAL and executor_type != "local" and not shared
        reads = (r1, r2)
        if stage:
            staged = (sample_dir / Path(str(r1)).name, sample_dir / Path(str(r2)).name)
            if data.derived or mode != "R2":
                job.stage_in.append({"src": str(r1), "dst": str(staged[0])})
            if data.derived or mode != "R1":
                job.stage_in.append({"src": str(r2), "dst": str(staged[1])})
            reads = staged
        if data.derived:
            materializer = materializer_for(data.derived["kind"], data.derived["cmd_template"],
                                            data.derived.get("params"))
            out_r1, out_r2, prep, patterns = materializer.prepare(
                sample_name=name, parent_r1_remote=Path(str(reads[0])), parent_r2_remote=Path(str(reads[1])),
                sample_dir=Path(str(sample_dir)), target_fa_remote=Path(str(target)), plugin=plugin,
                plugin_opts={key: options.get(key) for key in ("amplicon", "dms_mode", "output_N7")},
                params=data.derived.get("params"))
            commands.extend(prep)
            job.stage_out.extend(str(p) for p in patterns)
            reads = (out_r1, out_r2)
        else:
            selected = reads if mode is None else ((reads[0],) if mode == "R1" else (reads[1],))
            commands += ["echo '%s'" % SEPARATOR,
                         "echo '# 3 - Verify %s'" % ("staged FASTQ" if stage else "FASTQ inputs"),
                         "echo '%s'" % SEPARATOR, "ls -lh %s || true" % " ".join(_q(p) for p in selected),
                         "echo '%s'" % SEPARATOR, "echo '# 4 - Verify created FASTA'", "echo '%s'" % SEPARATOR,
                         "head -n 2 %s || true" % _q(target)]
        command = plugin.command(sample_name=name, r1_path=Path(str(reads[0])), r2_path=Path(str(reads[1])),
                                 fasta_path=Path(str(target)), out_dir=Path(str(sample_dir)), options=options)
        commands += ["echo '%s'" % SEPARATOR, "echo '# 5 - Create shapemapper'", "echo '%s'" % SEPARATOR,
                     "echo %s" % _q("Command: " + command), "echo '%s'" % SEPARATOR,
                     "echo '# 6 - Run shapemapper'", "echo '%s'" % SEPARATOR, command]
        return commands

    # -- recording ----------------------------------------------------------------

    def record_unit(self, run: TaskRun, unit: Unit, *, failure: Optional[str] = None) -> Recorded:
        from nerd.steps.common import record

        if failure is not None:
            return record(run.ws, unit, workflow=mc.QC_WORKFLOW, failure=failure, task_id=run.task_id,
                          force=run.force)
        sample_dir = run.run_dir / "artifacts" / unit.data.sample_name
        return mc.record_mut_count(run.ws, unit, sample_dir, run_dir=run.run_dir, thresholds=run.thresholds,
                                   task_id=run.task_id, force=run.force)

    def task_observations(self, run: TaskRun) -> List[Dict[str, Any]]:
        ran = [o for o in run.outcomes if not o.cached]
        skipped = sum(1 for o in ran if o.recorded is None or o.recorded.status not in schema.USABLE_STATUSES)
        observations = [qc.observe("samples_skipped", skipped, item="task")]
        sample_ids = sorted({o.unit.subject_id for o in run.outcomes if o.unit.subject_kind == "sample"})
        observations.extend(rate_ratio_observations(run.ws, sample_ids))
        return observations

    def report_plots(self, run: TaskRun) -> List[Dict[str, Any]]:
        conn = run.ws.results.connection_of(run.ws.owner)
        plots: List[Dict[str, Any]] = []
        if conn is None:
            return plots
        for outcome in run.outcomes:
            rec = outcome.recorded
            if outcome.cached or rec is None or rec.status not in schema.USABLE_STATUSES:
                continue
            pairs = conn.execute("SELECT site, read_depth FROM mut_count_values WHERE result_id = ? AND "
                                 "valtype = 'modrate' ORDER BY site", (rec.result_id,)).fetchall()
            if pairs:
                plots.append({"section": "Read depth per sample", "title": outcome.unit.label, "x_label": "site",
                              "y_label": "read depth", "log_y": True,
                              "series": [{"name": "read depth", "kind": "line",
                                          "points": [[int(s), int(d or 0)] for s, d in pairs]}],
                              "note": "Sites with depth 0 are not drawn on the log axis."})
        return plots


def rate_ratio_observations(ws: Workspace, sample_ids: Sequence[str]) -> List[Dict[str, Any]]:
    """``untreated_to_treated_rate_ratio`` for each reaction group holding one of ``sample_ids``.

    The rates are each member's most recent usable mut_count result (from
    anyone), modrate, pooled over sites: the median of the untreated
    samples' rates over the median of the treated samples'.
    """
    if not sample_ids:
        return []
    placeholders = ",".join("?" for _ in sample_ids)
    groups = ws.inputs.execute(
        "SELECT DISTINCT g.id, g.label FROM reaction_group_members m JOIN reaction_groups g ON g.id = m.group_id "
        "WHERE m.sample_id IN (%s) ORDER BY g.label" % placeholders, list(sample_ids)).fetchall()
    observations = []
    for group_id, label in groups:
        untreated: List[float] = []
        treated: List[float] = []
        missing = []
        for row in ws.inputs.execute(
                "SELECT s.id, s.sample_name, s.treated FROM reaction_group_members m JOIN samples s "
                "ON s.id = m.sample_id WHERE m.group_id = ? ORDER BY s.id", (group_id,)):
            found = ws.results.latest("mut_count", "sample", str(row["id"]))
            if found is None:
                missing.append(str(row["sample_name"]))
                continue
            rates = [float(r[0]) for r in found.conn.execute(
                "SELECT fmod FROM mut_count_values WHERE result_id = ? AND valtype = 'modrate' AND fmod IS NOT NULL",
                (found.id,))]
            (treated if int(row["treated"]) else untreated).extend(rates)
        u_median, t_median = qc.median(untreated), qc.median(treated)
        ratio, message = None, None
        if not untreated:
            message = "The group has no untreated sample with a mut_count result."
        elif not treated or not t_median:
            message = "The group has no treated rates to compare against."
        else:
            ratio = u_median / t_median
        if missing and message is None:
            message = "Without %d sample(s) that have no result yet: %s." % (
                len(missing), ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else ""))
        observations.append(qc.observe("untreated_to_treated_rate_ratio", ratio, item="reaction group %s" % label,
                                       entity=("reaction_group", str(group_id)), message=message))
    return observations


def clear_retry_outputs(spec) -> Any:
    """Clear generated mut_count output before an attempt reuses its work directory (0.2's rule)."""
    for name in RETRY_OUTPUTS:
        path = Path(spec.workdir) / name
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
    # The remote copy is cleared by the job itself, limited to these two children.
    cleanup = "rm -rf -- artifacts shapemapper_temp\n"
    if not spec.command.startswith(cleanup):
        spec.command = cleanup + spec.command
    return spec


__all__ = ["MutCountTask", "Job", "fasta_text", "rate_ratio_observations", "clear_retry_outputs", "STAGE_OUT"]
