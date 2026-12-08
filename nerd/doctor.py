"""``nerd doctor``: is this experiment ready to run?

One pass over everything a run depends on, each reported as ok, warn, fail
or skip:

* settings: the user config and the joined lab are valid (skipped when
  there is none);
* experiment: ``.nerd/experiment.toml`` found and valid;
* stores: the experiment's inputs store (and each person's results file) is
  readable, belongs to this experiment and is at this nerd's schema; a 0.2
  database is reported, since 0.3 does not read it;
* executors: every profile in the experiment (Slurm commands present for
  ``slurm``; an SSH connection for ``ssh_slurm``, skipped with ``offline``);
* configs: any passed explicitly are validated;
* ShapeMapper: native binary or container image, per mut_count config;
* R: ``Rscript`` and the packages the selected R engines load;
* FASTQs: every sample in the inputs store, grouped by (source, dir);
* extras: whether the web UI's dependencies are importable.

Exit codes follow the QC convention: 0 all good, 3 warnings, 1 failures.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from nerd.project import ContextResolutionError, LegacyProjectError, ProjectConfig, ProjectContext
from nerd.scheduler.profiles import ExecutorProfile, load_executor_profile
from nerd.ssh import ssh_destination

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
SSH_TIMEOUT = 10

# R engines -> the R packages their runner scripts load.
R_ENGINE_PACKAGES: Dict[str, Tuple[str, ...]] = {
    "r_integration": ("jsonlite", "nlme"),
    "arrhenius_r": ("jsonlite",),
    "arrhenius_r_bayesian": ("jsonlite", "brms", "posterior"),
}
_R_WORKFLOWS = ("timecourse", "tempgrad")
#: Blocks that make a YAML a nerd config (nmr_create is create's).
_WORKFLOWS = {"create", "mut_count", "nmr_create", "nmr_kinetic_fit", "timecourse", "tempgrad"}
_LISTED = 5


@dataclass
class Check:
    section: str
    name: str
    status: str
    message: str
    hint: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DoctorReport:
    checks: List[Check] = field(default_factory=list)
    project_root: Optional[str] = None
    inputs_store: Optional[str] = None

    def add(self, section: str, name: str, status: str, message: str,
            hint: Optional[str] = None) -> Check:
        check = Check(section, name, status, message, hint)
        self.checks.append(check)
        return check

    @property
    def counts(self) -> Dict[str, int]:
        counts = {OK: 0, WARN: 0, FAIL: 0, SKIP: 0}
        for check in self.checks:
            counts[check.status] = counts.get(check.status, 0) + 1
        return counts

    @property
    def status(self) -> str:
        counts = self.counts
        if counts[FAIL]:
            return "failed"
        if counts[WARN]:
            return "warnings"
        return "ok"

    @property
    def exit_code(self) -> int:
        return {"failed": 1, "warnings": 3}.get(self.status, 0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "2.0", "status": self.status,
            "experiment_root": self.project_root, "inputs_store": self.inputs_store,
            "counts": self.counts, "checks": [c.to_dict() for c in self.checks],
        }


class _BoundedHost:
    """HostCommands with a hard timeout, turning a hang into exit code 124."""

    def __init__(self, profile: ExecutorProfile, timeout: int):
        from nerd.containers import HostCommands

        self._host = HostCommands(profile)
        self._timeout = timeout

    def run(self, command: str, timeout: int = 60) -> subprocess.CompletedProcess:
        try:
            return self._host.run(command, timeout=min(timeout, self._timeout))
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess([], 124, "", "timed out after %ss" % self._timeout)
        except Exception as exc:  # ContainerError for a profile without a host
            return subprocess.CompletedProcess([], 255, "", str(exc))


RunnerFactory = Callable[[ExecutorProfile], Any]


def default_runner(profile: ExecutorProfile) -> Any:
    timeout = SSH_TIMEOUT if profile.executor_type == "ssh_slurm" else 60
    return _BoundedHost(profile, timeout)


def _first_line(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


# ---------------------------------------------------------------- settings

def _check_settings(report: DoctorReport) -> None:
    """The user config and the joined lab. Missing ones are skipped, not failed:
    nerd runs without either."""
    from nerd.settings.errors import SettingsError, SettingsFileUnavailable
    from nerd.settings.lab import load_lab
    from nerd.settings.user import load_user_config, user_config_path

    try:
        user = load_user_config()
    except SettingsError as exc:
        report.add("settings", "user config", FAIL, str(exc), exc.hint)
        return
    if not user.exists:
        report.add("settings", "user config", SKIP, "none at %s" % user_config_path(),
                   "Run `nerd ui` (first-run setup) or `nerd setup --name NAME --netid NETID`.")
    elif not user.netid:
        # `nerd init` records recent experiments without asking who you are.
        report.add("settings", "user config", SKIP, "%s has no [user].netid" % user.path,
                   "Run `nerd ui` (first-run setup) or `nerd setup --name NAME --netid NETID`.")
    else:
        report.add("settings", "user config", OK, "%s (%s) in %s" % (user.name, user.netid, user.path))
    if user.lab_path is None:
        report.add("settings", "lab", SKIP, "no lab joined", "Run `nerd lab join PATH`.")
        return
    try:
        lab = load_lab(user.lab_path)
    except SettingsFileUnavailable as exc:
        # Often a synced folder that has not arrived yet; experiments still
        # load, without the lab's settings.
        report.add("settings", "lab", WARN, str(exc), exc.hint)
        return
    except SettingsError as exc:
        report.add("settings", "lab", FAIL, str(exc), exc.hint)
        return
    report.add("settings", "lab", OK, "%s at %s" % (lab.name, lab.root))


# ---------------------------------------------------------------- experiment / db

def _check_project(report: DoctorReport, context: ProjectContext) -> Optional[ProjectConfig]:
    try:
        project = context.resolve_project()
    except ContextResolutionError as exc:
        hint = exc.hint if isinstance(exc, LegacyProjectError) else "Fix .nerd/experiment.toml."
        report.add("experiment", "experiment", FAIL, str(exc), hint)
        return None
    if project is None:
        report.add("experiment", "experiment", FAIL, "No NERD experiment found from %s." % Path.cwd(),
                   "Run inside an experiment, pass --experiment PATH, or run `nerd init PATH`.")
        return None
    report.project_root = str(project.root)
    report.add("experiment", "experiment", OK, "%s at %s" % (project.name, project.root))
    return project


def _check_stores(report: DoctorReport, project: ProjectConfig):
    """Check the store files; return a read-only connection to the inputs store, or None."""
    from nerd.read.files import project_files
    from nerd.store.connect import open_store, read_meta, refuse_legacy_project
    from nerd.store.errors import StoreError
    from nerd.store.schema import SCHEMA_VERSION

    root = Path(project.root)
    try:
        refuse_legacy_project(root, getattr(project, "database", None))
    except StoreError as exc:
        report.add("stores", "inputs", FAIL, str(exc), exc.hint)
        return None
    path = Path(project.inputs_store)
    report.inputs_store = str(path)
    if not path.is_file():
        report.add("stores", "inputs", FAIL, "No inputs store at %s." % path,
                   "Create the experiment with `nerd experiment new` (or `nerd init`), which makes it.")
        return None
    try:
        conn = open_store(path, "inputs", read_only=True)
    except StoreError as exc:
        report.add("stores", "inputs", FAIL, str(exc), exc.hint)
        return None
    meta = read_meta(conn)
    recorded = meta.get("experiment_id")
    if project.project_uuid and recorded and recorded != project.project_uuid:
        report.add("stores", "inputs", FAIL,
                   "%s belongs to experiment %s, but .nerd/experiment.toml says %s." % (
                       path, recorded, project.project_uuid),
                   "The inputs store was copied from another experiment; restore this experiment's own.")
    else:
        report.add("stores", "inputs", OK, "%s (owner %s, schema v%s)" % (
            path, meta.get("owner"), meta.get("schema_version") or SCHEMA_VERSION))
    try:
        found = project_files(root)
    except Exception as exc:  # a broken results file must not hide the other checks
        report.add("stores", "results", FAIL, "Cannot list the results files: %s" % exc)
        return conn
    if not found.results:
        report.add("stores", "results", SKIP, "no results file yet (each person's is made by their first task)")
    for item in found.results:
        report.add("stores", "results", OK, "%s (owner %s)" % (item.path, item.owner))
    for item in found.skipped:
        report.add("stores", "results", WARN, "skipped %s: %s" % (item.path, item.reason),
                   "Move the file out of .nerd/results/ if it is not this experiment's.")
    return conn


# ---------------------------------------------------------------- executors

def _probe_ssh(profile: ExecutorProfile, runner_factory: RunnerFactory) -> Tuple[bool, str]:
    if shutil.which("ssh") is None and runner_factory is default_runner:
        return False, "OpenSSH (ssh) is not installed on this computer"
    result = runner_factory(profile).run("true", timeout=SSH_TIMEOUT)
    host = profile.options.get("host")
    if result.returncode == 0:
        return True, "connected to %s" % host
    detail = _first_line(result.stderr) or _first_line(result.stdout) or "exit %s" % result.returncode
    return False, "cannot connect to %s: %s" % (host, detail)


def _check_executor(report: DoctorReport, profile: ExecutorProfile, *, offline: bool,
                    runner_factory: RunnerFactory, ssh_cache: Dict[str, Tuple[bool, str]]) -> None:
    label = "%s (%s)" % (profile.name, profile.executor_type)
    if profile.executor_type == "local":
        report.add("executors", label, OK, "runs on this computer")
        return
    if profile.executor_type == "ssh_slurm":
        if offline:
            report.add("executors", label, SKIP, "SSH check skipped (--offline)")
            return
        ok, message = _ssh_reachable(profile, runner_factory, ssh_cache)
        if not ok:
            report.add("executors", label, FAIL, message,
                       "Check `ssh %s true` works without a password prompt (BatchMode)."
                       % ssh_destination(profile.options))
            return
    result = runner_factory(profile).run(
        "for c in sbatch squeue sacct scancel; do command -v \"$c\" >/dev/null 2>&1 || "
        "{ echo \"$c\"; exit 1; }; done"
    )
    if result.returncode == 0:
        report.add("executors", label, OK, "sbatch, squeue, sacct and scancel are available")
    else:
        missing = _first_line(result.stdout) or "one of sbatch, squeue, sacct, scancel"
        report.add("executors", label, FAIL, "Slurm command not found: %s" % missing,
                   "Load Slurm in the profile's preamble or use a host with Slurm.")


def _ssh_reachable(profile: ExecutorProfile, runner_factory: RunnerFactory,
                   cache: Dict[str, Tuple[bool, str]]) -> Tuple[bool, str]:
    key = "%s@%s" % (profile.options.get("user") or "", profile.options.get("host"))
    if key not in cache:
        cache[key] = _probe_ssh(profile, runner_factory)
    return cache[key]


# ---------------------------------------------------------------- configs

def discover_configs(project: ProjectConfig) -> List[Path]:
    """YAML files under the experiment root, skipping hidden dirs and outputs."""
    skip = {project.output_dir.resolve()}
    found: List[Path] = []
    for directory, dirnames, filenames in os.walk(project.root):
        here = Path(directory).resolve()
        dirnames[:] = sorted(
            d for d in dirnames
            if not d.startswith(".") and (here / d).resolve() not in skip
        )
        for name in sorted(filenames):
            if name.endswith((".yaml", ".yml")):
                found.append(here / name)
    return found


def _load_configs(report: DoctorReport, context: ProjectContext, explicit: Sequence[Path],
                  project: Optional[ProjectConfig], profile: Optional[str]) -> List[Tuple[Path, Any]]:
    from nerd.configuration import resolve_config, validate_config

    loaded: List[Tuple[Path, Any]] = []
    seen: Set[Path] = set()
    for path in explicit:
        path = Path(path).expanduser().resolve()
        seen.add(path)
        try:
            cfg, _ = resolve_config(path, context=context, executor=profile)
            workflow = validate_config(cfg, check_inputs=True)
        except Exception as exc:
            report.add("configs", str(path), FAIL, str(exc), "Run `nerd config validate %s`." % path)
            continue
        report.add("configs", str(path), OK, "valid %s config" % workflow)
        loaded.append((path, cfg))
    if project is not None:
        for path in discover_configs(project):
            if path in seen:
                continue
            try:
                cfg, _ = resolve_config(path, context=context, executor=profile)
            except Exception:
                continue  # not every YAML under an experiment is a nerd config
            if any(key in cfg for key in _WORKFLOWS):
                loaded.append((path, cfg))
    return loaded


def _relative(path: Path, project: Optional[ProjectConfig]) -> str:
    if project is not None:
        try:
            return str(path.relative_to(project.root))
        except ValueError:
            pass
    return str(path)


# ---------------------------------------------------------------- ShapeMapper

def _check_shapemapper(report: DoctorReport, configs: Sequence[Tuple[Path, Any]],
                       project: Optional[ProjectConfig], profile_name: Optional[str], *,
                       offline: bool, runner_factory: RunnerFactory,
                       ssh_cache: Dict[str, Tuple[bool, str]]) -> None:
    from nerd.containers import (
        container_requested, inspect_container, inspect_native, shapemapper_container_spec,
    )
    from nerd.pipeline.plugins.mutcount.shapemapper import ShapeMapperPlugin

    checked: Dict[Tuple[Any, ...], Check] = {}
    any_config = False
    for path, cfg in configs:
        block = cfg.get("mut_count")
        if not isinstance(block, Mapping) or str(block.get("plugin", "")).lower() != "shapemapper":
            continue
        any_config = True
        where = _relative(path, project)
        try:
            executor = load_executor_profile(dict(cfg), profile_name)
            tool_cfg = dict(block.get("tool") or {})
            native = not container_requested(tool_cfg)
            spec = None if native else shapemapper_container_spec(tool_cfg)
        except Exception as exc:
            report.add("shapemapper", where, FAIL, str(exc))
            continue
        binary = str(tool_cfg.get("bin") or ShapeMapperPlugin.default_binary())
        what = ("native %s" % binary) if native else ("image %s" % spec.oci_reference)
        target = "%s on %s" % (what, executor.options.get("host") or executor.name)
        key = (executor.executor_type, executor.options.get("host"), native,
               binary if native else spec.oci_reference)
        if key in checked:
            previous = checked[key]
            report.add("shapemapper", where, previous.status,
                       "%s (same as %s)" % (target, previous.name), previous.hint)
            continue
        if executor.executor_type == "ssh_slurm":
            if offline:
                checked[key] = report.add("shapemapper", where, SKIP,
                                          "%s: SSH check skipped (--offline)" % target)
                continue
            ok, message = _ssh_reachable(executor, runner_factory, ssh_cache)
            if not ok:
                checked[key] = report.add("shapemapper", where, FAIL, "%s: %s" % (target, message))
                continue
        runner = runner_factory(executor)
        try:
            result = (inspect_native(binary, executor, runner=runner) if native
                      else inspect_container(spec, executor, tool_cfg, runner=runner))
        except Exception as exc:
            checked[key] = report.add("shapemapper", where, FAIL, "%s: %s" % (target, exc))
            continue
        if result.ready:
            detail = "; ".join("%s: %s" % (c["name"], c["message"]) for c in result.checks
                               if c["name"] in ("binary", "version", "runtime", "image"))
            checked[key] = report.add("shapemapper", where, OK, "%s (%s)" % (target, detail))
        else:
            failed = "; ".join("%s: %s" % (c["name"], c["message"])
                               for c in result.checks if not c["ok"])
            hint = ("Install ShapeMapper on the execution host or set mut_count.tool.bin."
                    if native else "Run `nerd image prepare shapemapper %s`." % path)
            checked[key] = report.add("shapemapper", where, FAIL, "%s: %s" % (target, failed), hint)
    if not any_config:
        report.add("shapemapper", "shapemapper", SKIP, "no mut_count config uses ShapeMapper")


# ---------------------------------------------------------------- R

def resolve_rscript(engine_options: Optional[Mapping[str, Any]],
                    environ: Optional[Mapping[str, str]] = None) -> str:
    """The Rscript an R engine would run, in the engines' own order."""
    env = os.environ if environ is None else environ
    explicit = (engine_options or {}).get("rscript_bin")
    if explicit not in (None, ""):
        return str(explicit)
    return env.get("NERD_RSCRIPT_BIN") or env.get("NERD_RSCRIPT") or "Rscript"


def _r_requirements(configs: Sequence[Tuple[Path, Any]]) -> Dict[str, Dict[str, Any]]:
    """{rscript: {packages: set, engines: set}} across configs selecting R engines."""
    needs: Dict[str, Dict[str, Any]] = {}
    for _, cfg in configs:
        for workflow in _R_WORKFLOWS:
            block = cfg.get(workflow)
            if not isinstance(block, Mapping):
                continue
            engine = str(block.get("engine") or "")
            if engine not in R_ENGINE_PACKAGES:
                continue
            rscript = resolve_rscript(block.get("engine_options") or {})
            entry = needs.setdefault(rscript, {"packages": set(), "engines": set()})
            entry["packages"].update(R_ENGINE_PACKAGES[engine])
            entry["engines"].add(engine)
    return needs


def _check_r(report: DoctorReport, configs: Sequence[Tuple[Path, Any]],
             runner_factory: RunnerFactory) -> None:
    needs = _r_requirements(configs)
    if not needs:
        report.add("r", "R", SKIP, "no config selects an R engine (%s)"
                   % ", ".join(sorted(R_ENGINE_PACKAGES)))
        return
    # R engines run inside the nerd process, i.e. on this computer.
    runner = runner_factory(ExecutorProfile(name="local", executor_type="local"))
    for rscript, entry in sorted(needs.items()):
        engines = ", ".join(sorted(entry["engines"]))
        quoted = shlex.quote(rscript)
        found = runner.run("command -v %s" % quoted)
        if found.returncode != 0:
            report.add("r", rscript, FAIL, "%s not found (needed by %s)" % (rscript, engines),
                       "Install R, or set engine_options.rscript_bin or NERD_RSCRIPT_BIN.")
            continue
        packages = sorted(entry["packages"])
        script = ("for (p in c(%s)) if (!requireNamespace(p, quietly = TRUE)) cat(p, '\\n')"
                  % ", ".join("'%s'" % p for p in packages))
        probe = runner.run("%s -e %s" % (quoted, shlex.quote(script)))
        if probe.returncode != 0:
            report.add("r", rscript, FAIL, "%s failed: %s" % (
                rscript, _first_line(probe.stderr) or "exit %s" % probe.returncode))
            continue
        missing = [p for p in (probe.stdout or "").split() if p in packages]
        if missing:
            report.add("r", rscript, FAIL,
                       "missing R package(s) %s (needed by %s)" % (", ".join(missing), engines),
                       "In R: install.packages(c(%s))" % ", ".join('"%s"' % p for p in missing))
        else:
            report.add("r", rscript, OK, "%s; packages %s (for %s)" % (
                _first_line(found.stdout) or rscript, ", ".join(packages), engines))


# ---------------------------------------------------------------- FASTQs

def _check_fastqs(report: DoctorReport, conn, project: Optional[ProjectConfig], *,
                  offline: bool, ssh_cache: Dict[str, Tuple[bool, str]],
                  runner_factory: RunnerFactory) -> None:
    from nerd.fastq_sources import (
        LOCAL, SRA, FastqSourceError, check_remote_fastqs, local_fastq_paths,
        normalize_source, profile_for_source,
    )

    from nerd.inputs import resolve_input_path

    if conn is None:
        report.add("fastqs", "fastqs", SKIP, "no inputs store to read samples from")
        return
    try:
        rows = conn.execute("SELECT fq_source, fq_dir, r1_file, r2_file FROM samples").fetchall()
    except Exception as exc:
        report.add("fastqs", "fastqs", FAIL, "cannot read the samples: %s" % exc)
        return
    if not rows:
        report.add("fastqs", "fastqs", SKIP, "no samples in the inputs store")
        return
    groups: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for row in rows:
        try:
            source = normalize_source(row["fq_source"])
        except FastqSourceError:
            source = str(row["fq_source"])
        directory = str(row["fq_dir"])
        if source == LOCAL and project is not None:
            # Local folders are stored relative to the experiment root (experiment:...).
            directory = str(resolve_input_path(project.root, directory))
        groups.setdefault((source, directory), []).append(
            (str(row["r1_file"]), str(row["r2_file"])))
    executors = project.executors if project is not None else {}
    for (source, directory), pairs in sorted(groups.items()):
        label = "%s:%s" % (source, directory)
        count = "%d sample(s)" % len(pairs)
        if source == SRA:
            report.add("fastqs", label, SKIP, "%s use the reserved SRA source" % count)
            continue
        if source == LOCAL:
            missing = []
            for r1, r2 in pairs:
                try:
                    paths = local_fastq_paths(directory, r1, r2)
                except ValueError as exc:
                    missing.append(str(exc))
                    continue
                missing.extend(str(p) for p in paths if not p.is_file())
            if missing:
                report.add("fastqs", label, FAIL, "%d of %d file(s) missing: %s" % (
                    len(missing), 2 * len(pairs), ", ".join(missing[:_LISTED])),
                    "Restore the files; the inputs store keeps each sample's FASTQ location.")
            else:
                report.add("fastqs", label, OK, "%s, all files present" % count)
            continue
        try:
            profile = profile_for_source(source, executors)
        except FastqSourceError as exc:
            report.add("fastqs", label, FAIL, str(exc))
            continue
        if offline:
            report.add("fastqs", label, SKIP, "%s on %s: SSH check skipped (--offline)"
                       % (count, profile.options.get("host")))
            continue
        ok, message = _ssh_reachable(profile, runner_factory, ssh_cache)
        if not ok:
            report.add("fastqs", label, FAIL, "%s: %s" % (count, message))
            continue
        try:
            check_remote_fastqs(directory, [name for pair in pairs for name in pair], profile)
        except (FileNotFoundError, FastqSourceError) as exc:
            report.add("fastqs", label, FAIL, str(exc))
        else:
            report.add("fastqs", label, OK, "%s, all files present on %s"
                       % (count, profile.options.get("host")))


# ---------------------------------------------------------------- extras

def _check_extras(report: DoctorReport) -> None:
    missing = [name for name in ("fastapi", "uvicorn") if importlib.util.find_spec(name) is None]
    if missing:
        report.add("extras", "webui", WARN, "%s not installed; `nerd ui` is unavailable"
                   % ", ".join(missing), "Reinstall nerd: nerd upgrade, or pip install -e . in a checkout")
    else:
        report.add("extras", "webui", OK, "fastapi and uvicorn are installed")


# ---------------------------------------------------------------- entry point

def run_doctor(
    context: ProjectContext,
    configs: Iterable[Path] = (),
    *,
    profile: Optional[str] = None,
    offline: bool = False,
    runner_factory: RunnerFactory = default_runner,
) -> DoctorReport:
    report = DoctorReport()
    ssh_cache: Dict[str, Tuple[bool, str]] = {}
    _check_settings(report)
    project = _check_project(report, context)
    conn = _check_stores(report, project) if project is not None else None
    try:
        if project is not None:
            names = [profile] if profile else sorted(set(project.executors) | (
                {project.default_executor} if project.default_executor else set()))
            if not names:
                report.add("executors", "executors", SKIP, "no executor profiles configured")
            for name in names:
                try:
                    executor = load_executor_profile(
                        {"executors": {k: dict(v) for k, v in project.executors.items()}}, name)
                except ValueError as exc:
                    report.add("executors", str(name), FAIL, str(exc))
                    continue
                _check_executor(report, executor, offline=offline,
                                runner_factory=runner_factory, ssh_cache=ssh_cache)
        loaded = _load_configs(report, context, list(configs), project, profile)
        _check_shapemapper(report, loaded, project, profile, offline=offline,
                           runner_factory=runner_factory, ssh_cache=ssh_cache)
        _check_r(report, loaded, runner_factory)
        _check_fastqs(report, conn, project, offline=offline, ssh_cache=ssh_cache,
                      runner_factory=runner_factory)
        _check_extras(report)
    finally:
        if conn is not None:
            conn.close()
    return report


# ---------------------------------------------------------------- for other commands

def check_settings(report: DoctorReport) -> None:
    """Add the user-config and lab checks to ``report`` (``nerd setup`` uses these)."""
    _check_settings(report)


def check_executor(report: DoctorReport, profile: ExecutorProfile, *, offline: bool = False,
                   runner_factory: RunnerFactory = default_runner,
                   ssh_cache: Optional[Dict[str, Tuple[bool, str]]] = None) -> None:
    """Add one executor's checks (SSH, then Slurm) to ``report``.

    ``nerd executor test`` and ``nerd setup`` call this with their own report.
    """
    _check_executor(report, profile, offline=offline, runner_factory=runner_factory,
                    ssh_cache={} if ssh_cache is None else ssh_cache)


_LABELS = {OK: "OK", WARN: "WARN", FAIL: "FAIL", SKIP: "SKIP"}


def render(report: DoctorReport) -> str:
    lines: List[str] = []
    section = None
    for check in report.checks:
        if check.section != section:
            section = check.section
            lines.append("%s:" % section)
        lines.append("  %-4s  %s: %s" % (_LABELS[check.status], check.name, check.message))
        if check.hint and check.status in (WARN, FAIL):
            lines.append("        hint: %s" % check.hint)
    counts = report.counts
    lines.append("doctor: %d ok, %d warning(s), %d failure(s), %d skipped" % (
        counts[OK], counts[WARN], counts[FAIL], counts[SKIP]))
    return "\n".join(lines) + "\n"
