"""The mut_count step: one result per sample, from a mutation-counting run.

* :func:`select_mut_count` resolves samples (by name, ID or reaction group)
  and the plugin settings; each unit carries the sample's FASTQs and its
  construct's nucleotides.
* :func:`write_target_fasta` and :func:`mut_count_command` build the
  plugin's input and command line for one sample (local FASTQs).
* :func:`record_mut_count` imports the plugin's profiles for one sample as a
  result: ``mut_count_details``, ``mut_count_values`` (``modrate``, and
  ``GAmodrate`` when the run wrote one), ``mut_count_metrics`` (read merging
  and alignment from the tool's log, median depth and rate from the
  profile; only what the tool reported) and read-depth QC.

The settings are the plugin, its version and its options with defaults
filled in, so ``{}`` and ``{amplicon: true}`` are the same result. ``n_proc``
is not a setting: how many processes ShapeMapper used does not change its
counts, so it is passed to :func:`mut_count_command` instead.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from nerd import ids, qc
from nerd.errors import ConfigError, NerdUserError, SelectionError
from nerd.fastq_sources import LOCAL, local_fastq_paths, normalize_source
from nerd.inputs.paths import resolve_input_path
from nerd.pipeline.plugins.mutcount import MUTCOUNT_PLUGINS, load_mutcount_plugin
from nerd.pipeline.plugins.mutcount import outputs as mc_outputs
from nerd.specs import model_errors
from nerd.specs.base import suggest
from nerd.steps.common import (
    Recorded, Unit, group_samples, mark_existing, nucleotides, record, resolve_groups,
    resolve_samples, threshold_param,
)
from nerd.steps.stores import Workspace
from nerd.store import results as R
from nerd.utils.logging import get_logger

log = get_logger(__name__)

STEP = "mut_count"
#: The QC catalog the step's checks come from.
QC_WORKFLOW = "mut_count"
DEFAULT_PLUGIN = "shapemapper"

# External commands get the sample name as an argument and a file name.
_SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class MutCountInput:
    """What one sample's mutation-counting run needs."""

    sample_id: str
    sample_name: str
    construct_id: str
    treated: bool
    nucleotides: Tuple[Dict[str, Any], ...]
    fq_source: str
    fq_dir: str
    r1_file: str
    r2_file: str
    #: For a derived sample (``sample_id`` is its ``smp_`` ID and ``sample_name``
    #: its child_name; the FASTQs are its parent's): kind, tool, cmd_template,
    #: params, parent_sample_id and parent_sample_name.
    derived: Optional[Dict[str, Any]] = None


def mut_count_settings(plugin: str = DEFAULT_PLUGIN, params: Optional[Mapping[str, Any]] = None,
                       version: Optional[str] = None) -> Dict[str, Any]:
    """The settings of a mut_count result: plugin, version and options with defaults."""
    name = str(plugin or "").strip().lower()
    cls = MUTCOUNT_PLUGINS.get(name)
    if cls is None:
        raise ConfigError("Unknown mut_count plugin %r.%s" % (plugin, suggest(name, MUTCOUNT_PLUGINS)),
                          hint="Available: %s." % ", ".join(sorted(MUTCOUNT_PLUGINS)))
    problems = model_errors(cls.OPTIONS, dict(params or {}), "mut_count.params")
    if problems:
        raise ConfigError(problems[0], hint="See 'nerd describe --engine %s'." % name)
    options = cls.OPTIONS.model_validate(dict(params or {})).model_dump()
    options.pop("n_proc", None)
    return {"plugin": name, "version": str(version) if version else None, "params": options}


def select_mut_count(
    ws: Workspace,
    *,
    samples: Iterable[str] = (),
    reaction_groups: Iterable[str] = (),
    plugin: str = DEFAULT_PLUGIN,
    params: Optional[Mapping[str, Any]] = None,
    version: Optional[str] = None,
) -> List[Unit]:
    """One unit per sample named, or in a named reaction group (each sample once)."""
    settings = mut_count_settings(plugin, params, version)
    chosen: Dict[str, Any] = {}
    for group in resolve_groups(ws.inputs, reaction_groups):
        for row in group_samples(ws.inputs, str(group["id"])):
            chosen.setdefault(str(row["id"]), row)
    for row in resolve_samples(ws.inputs, samples):
        chosen.setdefault(str(row["id"]), row)
    if not chosen:
        raise SelectionError("mut_count selected no samples.",
                             hint="Name samples or reaction groups that have members.")
    nt_cache: Dict[str, Tuple[Dict[str, Any], ...]] = {}
    units = []
    for sample_id, row in chosen.items():
        construct_id = str(row["construct_id"])
        if construct_id not in nt_cache:
            nt_cache[construct_id] = tuple(nucleotides(ws.inputs, construct_id))
        if not nt_cache[construct_id]:
            raise SelectionError("Construct %s of sample %s has no nucleotides." % (
                construct_id, row["sample_name"]), hint="Add its nucleotide table to the registry.")
        # A local fq_dir is stored relative to the project root; resolve it
        # where this computer sees the project. A remote one is used as written.
        fq_dir = str(row["fq_dir"])
        if normalize_source(row["fq_source"]) == LOCAL:
            fq_dir = str(resolve_input_path(ws.project, fq_dir))
        data = MutCountInput(
            sample_id=sample_id, sample_name=str(row["sample_name"]), construct_id=construct_id,
            treated=bool(row["treated"]), nucleotides=nt_cache[construct_id],
            fq_source=str(row["fq_source"]), fq_dir=fq_dir,
            r1_file=str(row["r1_file"]), r2_file=str(row["r2_file"]),
        )
        unit = Unit(STEP, "sample", sample_id, str(row["sample_name"]), settings,
                    (R.Use("sample", sample_id, ""),), data)
        units.append(mark_existing(ws, unit))
    return units


def select_derived_mut_count(
    ws: Workspace,
    derived_samples: Iterable[str],
    *,
    plugin: str = DEFAULT_PLUGIN,
    params: Optional[Mapping[str, Any]] = None,
    version: Optional[str] = None,
) -> List[Unit]:
    """One unit per derived sample (by child_name or ``smp_`` ID).

    A derived sample is counted from FASTQs made in the job from its
    parent's (see :mod:`nerd.tasks.derived`); its result's subject is the
    derived sample, and the parent's construct gives the nucleotides.
    """
    settings = mut_count_settings(plugin, params, version)
    units: List[Unit] = []
    nt_cache: Dict[str, Tuple[Dict[str, Any], ...]] = {}
    seen = set()
    for ref in derived_samples:
        text = str(ref).strip()
        column = "d.id" if ids.is_id(text, "sample") else "d.child_name"
        row = ws.inputs.execute(
            "SELECT d.id AS derived_id, d.child_name, d.kind, d.tool, d.cmd_template, d.params_json, s.* "
            "FROM derived_samples d JOIN samples s ON s.id = d.parent_sample_id WHERE %s = ?" % column,
            (text,)).fetchone()
        if row is None:
            names = [r[0] for r in ws.inputs.execute("SELECT child_name FROM derived_samples")]
            raise SelectionError("No derived sample %r in the inputs.%s" % (text, suggest(text, names)),
                                 hint="Import it in a create config's derived_samples section first.")
        if str(row["derived_id"]) in seen:
            continue
        seen.add(str(row["derived_id"]))
        construct_id = str(row["construct_id"])
        if construct_id not in nt_cache:
            nt_cache[construct_id] = tuple(nucleotides(ws.inputs, construct_id))
        fq_dir = str(row["fq_dir"])
        if normalize_source(row["fq_source"]) == LOCAL:
            fq_dir = str(resolve_input_path(ws.project, fq_dir))
        try:
            derived_params = json.loads(row["params_json"]) if row["params_json"] else {}
        except ValueError:
            derived_params = {}
        data = MutCountInput(
            sample_id=str(row["derived_id"]), sample_name=str(row["child_name"]), construct_id=construct_id,
            treated=bool(row["treated"]), nucleotides=nt_cache[construct_id], fq_source=str(row["fq_source"]),
            fq_dir=fq_dir, r1_file=str(row["r1_file"]), r2_file=str(row["r2_file"]),
            derived={"kind": str(row["kind"]), "tool": str(row["tool"]), "cmd_template": str(row["cmd_template"]),
                     "params": derived_params, "parent_sample_id": str(row["id"]),
                     "parent_sample_name": str(row["sample_name"])},
        )
        unit = Unit(STEP, "derived_sample", data.sample_id, data.sample_name, settings,
                    (R.Use("derived_sample", data.sample_id, ""),), data)
        units.append(mark_existing(ws, unit))
    return units


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def _checked_name(name: str) -> str:
    if _SAFE_NAME.fullmatch(name) is None:
        raise NerdUserError("Sample name %r has characters an external command cannot take." % name,
                            hint="Sample names used in commands may contain only letters, numbers, "
                                 "'.', '_' and '-'.")
    return name


def write_target_fasta(unit: Unit, sample_dir: Path) -> Path:
    """``<sample_dir>/target.fa`` for the sample's construct (primers lower case, T for U)."""
    data: MutCountInput = unit.data
    from nerd.pipeline.plugins.mutcount.base import MutCountPlugin

    return MutCountPlugin.nts_to_fasta(list(data.nucleotides), Path(sample_dir) / "target.fa",
                                       header=_checked_name(data.sample_name))


def fastq_paths(unit: Unit) -> Tuple[Path, Path]:
    """The sample's R1 and R2 on this computer (local FASTQs only)."""
    data: MutCountInput = unit.data
    if normalize_source(data.fq_source) != LOCAL:
        raise NerdUserError("Sample %s has FASTQs on %s, not on this computer." % (
            data.sample_name, data.fq_source),
            hint="Remote FASTQs are staged by the task system; run it there.")
    return local_fastq_paths(data.fq_dir, data.r1_file, data.r2_file)


def mut_count_command(
    unit: Unit,
    sample_dir: Path,
    *,
    bin_path: Optional[str] = None,
    n_proc: Optional[int] = None,
    container_execution: Optional[Mapping[str, Any]] = None,
    reads: Optional[Tuple[Path, Path]] = None,
) -> str:
    """Write the target FASTA into ``sample_dir`` and return the plugin's command line.

    ``reads`` overrides the FASTQ paths (for example staged copies).
    """
    data: MutCountInput = unit.data
    settings = unit.settings
    plugin = load_mutcount_plugin(settings["plugin"], bin_path=bin_path, version=settings.get("version"),
                                  container_execution=dict(container_execution) if container_execution else None)
    sample_dir = Path(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    fasta = write_target_fasta(unit, sample_dir)
    r1, r2 = reads if reads is not None else fastq_paths(unit)
    options = dict(settings.get("params") or {})
    if n_proc:
        options["n_proc"] = int(n_proc)
    return plugin.command(sample_name=_checked_name(data.sample_name), r1_path=Path(r1), r2_path=Path(r2),
                          fasta_path=fasta, out_dir=sample_dir, options=options)


def mut_count_argv(command: str) -> List[str]:
    """The command line as arguments, for running without a shell."""
    return shlex.split(command)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

@dataclass
class _Imported:
    details: Dict[str, Any]
    values: List[Tuple[str, int, Optional[float], int]]
    depths: List[int]
    problems: List[str]
    sequence_mismatches: int
    #: mut_count_metrics: name -> (value, units).
    metrics: Dict[str, Tuple[float, str]]


def _metrics(log_path: Optional[Path], values: List[Tuple[str, int, Optional[float], int]],
             depths: List[int]) -> Dict[str, Tuple[float, str]]:
    """The result's mut_count_metrics: the log's read merging and alignment, the profile's medians."""
    metrics: Dict[str, Tuple[float, str]] = {}
    if log_path is not None:
        try:
            text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            log.warning("Could not read %s for alignment metrics: %s", log_path, exc)
        else:
            metrics.update(mc_outputs.alignment_metrics(text))
    rates = [fmod for valtype, _, fmod, _ in values if valtype == "modrate"]
    metrics.update(mc_outputs.profile_metrics(depths, rates))
    return metrics


def _no_profile(name: str, sample_dir: Path, run_dir: Path) -> str:
    """Why sample ``name`` has no profile: ShapeMapper's own error lines, its exit code, or that it never ran.

    A job that runs several samples writes each one's exit code to
    ``.nerd-exit/<name>`` (``nerd.tasks.mut_count.unit_block``); a job that
    ended (failed, or cancelled) before a sample has none for it.
    """
    exit_code = None
    try:
        exit_code = int((Path(run_dir) / ".nerd-exit" / name).read_text().strip())
    except (OSError, ValueError):
        pass
    log_path = mc_outputs.find_shapemapper_log(Path(run_dir), Path(sample_dir), name)
    reason = None
    if log_path is not None:
        try:
            reason = mc_outputs.failure_reason(log_path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            reason = None
    if reason:
        return "ShapeMapper failed for %s%s: %s" % (name, " (exit %d)" % exit_code if exit_code else "", reason)
    if exit_code:
        return ("Sample %s failed (exit %d) before ShapeMapper wrote a log; command.log in %s has its output."
                % (name, exit_code, run_dir))
    if log_path is None and exit_code is None and (Path(run_dir) / ".nerd-exit").is_dir():
        return "Sample %s did not run: the job ended (failed or was cancelled) before its turn." % name
    return "No profile for sample %s under %s." % (name, sample_dir)


def _import_profiles(unit: Unit, sample_dir: Path, run_dir: Path) -> Tuple[Optional[_Imported], Optional[str]]:
    """Read the sample's profiles: (imported values, None) or (None, why nothing was imported)."""
    data: MutCountInput = unit.data
    settings = unit.settings
    name = data.sample_name
    profile = mc_outputs.find_profile(sample_dir, run_dir, name, ga=False)
    if profile is None:
        return None, _no_profile(name, sample_dir, run_dir)
    ga_profile = mc_outputs.find_profile(sample_dir, run_dir, name, ga=True)
    log_path = mc_outputs.find_shapemapper_log(run_dir, sample_dir, name)
    meta = mc_outputs.parse_shapemapper_log(log_path) if log_path else {}
    value_column, depth_column = mc_outputs.rate_columns(meta.get("untreated"), int(data.treated))
    plugin = load_mutcount_plugin(settings["plugin"], version=settings.get("version"))
    bases = [nt["base"] for nt in data.nucleotides]
    sites = [nt["site"] for nt in data.nucleotides]

    values: List[Tuple[str, int, Optional[float], int]] = []
    depths: List[int] = []
    problems: List[str] = []
    mismatches = 0
    for path, valtype in [(profile, "modrate")] + ([(ga_profile, "GAmodrate")] if ga_profile else []):
        rows = list(plugin.parse_profile(path) or [])
        if not rows:
            problems.append("%s profile %s is empty" % (valtype, path.name))
            continue
        matched = mc_outputs.match_profile(rows, bases, value_column, depth_column)
        if matched.problem == "length":
            problems.append("%s profile has %d rows but the construct has %d nucleotides" % (
                valtype, len(rows), len(bases)))
            continue
        if matched.problem is not None:
            mismatches += 1
            problems.append("%s profile sequence does not match construct %s" % (valtype, data.construct_id))
            continue
        for site, (fmod, depth) in zip(sites, matched.values):
            values.append((valtype, site, fmod, depth))
        if valtype == "modrate":
            depths = [depth for _, depth in matched.values]
    if not values:
        return None, "Nothing imported for sample %s: %s." % (name, "; ".join(problems))
    for problem in problems:
        log.warning("Sample %s: %s; imported the rest.", name, problem)

    if settings.get("params", {}).get("per_read_histograms"):
        for valtype, file_name in (("modrate", "per_read_histogram.txt"),
                                   ("GAmodrate", "per_read_histogram.txtga")):
            histogram = (meta.get("histograms") or {}).get(valtype)
            if histogram:
                mc_outputs.write_histogram_file(sample_dir / file_name, histogram)
    details = {
        "software_name": settings["plugin"],
        "software_version": str(meta.get("software_version") or settings.get("version") or "unknown"),
        "run_args": meta.get("run_args") or "",
        "run_datetime": meta.get("run_datetime") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "output_dir": str(Path(sample_dir).resolve()),
    }
    return _Imported(details, values, depths, problems, mismatches, _metrics(log_path, values, depths)), None


def record_mut_count(
    ws: Workspace,
    unit: Unit,
    sample_dir: Path,
    *,
    run_dir: Optional[Path] = None,
    thresholds: Optional[Mapping[str, Mapping[str, float]]] = None,
    task_id: Optional[str] = None,
    force: bool = False,
) -> Recorded:
    """Import one sample's profiles from ``sample_dir`` as a mut_count result.

    ``run_dir`` is searched too (for a profile carrying the sample's name),
    as in 0.2. Files are read, never deleted. A missing profile, or one that
    matches neither the length nor the sequence of the construct, records a
    failed result naming why.
    """
    sample_dir = Path(sample_dir)
    imported, failure = _import_profiles(unit, sample_dir, Path(run_dir) if run_dir else sample_dir)
    if imported is None:
        return record(ws, unit, workflow=QC_WORKFLOW, failure=failure, task_id=task_id, force=force)

    data: MutCountInput = unit.data
    observations: List[Dict[str, Any]] = []
    if imported.depths:
        observations.extend(mc_outputs.read_depth_observations(
            imported.depths, floor=threshold_param(thresholds, "below_depth_floor_fraction", "floor"),
            item="sample %s" % data.sample_name, entity=("sample", data.sample_id)))
    observations.append(qc.observe("sequence_mismatches", imported.sequence_mismatches,
                                   item="sample %s" % data.sample_name,
                                   entity=("sample", data.sample_id)))

    def payload(conn, result_id: str) -> None:
        details = imported.details
        conn.execute(
            "INSERT INTO mut_count_details (result_id, software_name, software_version, run_args, "
            "run_datetime, output_dir) VALUES (?, ?, ?, ?, ?, ?)",
            (result_id, details["software_name"], details["software_version"], details["run_args"],
             details["run_datetime"], details["output_dir"]),
        )
        conn.executemany(
            "INSERT INTO mut_count_values (result_id, valtype, site, fmod, read_depth, outlier) "
            "VALUES (?, ?, ?, ?, ?, 0)",
            [(result_id, valtype, site, fmod, depth) for valtype, site, fmod, depth in imported.values],
        )
        conn.executemany(
            "INSERT INTO mut_count_metrics (result_id, name, value, units) VALUES (?, ?, ?, ?)",
            [(result_id, name, value, units) for name, (value, units) in sorted(imported.metrics.items())],
        )

    message = "; ".join(imported.problems) or None
    return record(ws, unit, workflow=QC_WORKFLOW, payload=payload, observations=observations,
                  thresholds=thresholds, message=message, task_id=task_id, force=force)


__all__ = [
    "STEP", "QC_WORKFLOW", "DEFAULT_PLUGIN", "MutCountInput", "mut_count_settings", "select_mut_count",
    "select_derived_mut_count",
    "write_target_fasta", "fastq_paths", "mut_count_command", "mut_count_argv", "record_mut_count",
]
