"""``nerd doctor``: is this project ready to run?

One pass over everything a run depends on, each reported as ok, warn, fail
or skip:

* settings: the user config and the joined lab are valid (skipped when
  there is none);
* project: ``.nerd/project.toml`` found and valid;
* database: readable and at the latest schema;
* executors: every profile in the project (Slurm commands present for
  ``slurm``; an SSH connection for ``ssh_slurm``, skipped with ``offline``);
* configs: any passed explicitly are validated;
* ShapeMapper: native binary or container image, per mut_count config;
* R: ``Rscript`` and the packages the selected R engines load;
* FASTQs: every sample in the database, grouped by (source, dir);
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

from nerd.project import ContextResolutionError, ProjectConfig, ProjectContext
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
_R_WORKFLOWS = ("probe_timecourse", "tempgrad_fit")
_WORKFLOWS = {
    "create", "mut_count", "nmr_create", "nmr_kinetic_fit", "drop",
    "probe_timecourse", "tempgrad_fit",
}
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
    database: Optional[str] = None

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
            "schema_version": "1.0", "status": self.status,
            "project_root": self.project_root, "database": self.database,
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
                   "Run `nerd setup --name NAME --netid NETID`.")
    elif not user.netid:
        # `nerd init` records recent projects without asking who you are.
        report.add("settings", "user config", SKIP, "%s has no [user].netid" % user.path,
                   "Run `nerd setup --name NAME --netid NETID`.")
    else:
        report.add("settings", "user config", OK, "%s (%s) in %s" % (user.name, user.netid, user.path))
    if user.lab_path is None:
        report.add("settings", "lab", SKIP, "no lab joined", "Run `nerd lab join PATH`.")
        return
    try:
        lab = load_lab(user.lab_path)
    except SettingsFileUnavailable as exc:
        # Often a synced folder that has not arrived yet; projects still
        # load, without the lab's settings.
        report.add("settings", "lab", WARN, str(exc), exc.hint)
        return
    except SettingsError as exc:
        report.add("settings", "lab", FAIL, str(exc), exc.hint)
        return
    report.add("settings", "lab", OK, "%s at %s" % (lab.name, lab.root))


# ---------------------------------------------------------------- project / db

def _check_project(report: DoctorReport, context: ProjectContext) -> Optional[ProjectConfig]:
    try:
        project = context.resolve_project()
    except ContextResolutionError as exc:
        report.add("project", "project", FAIL, str(exc), "Fix .nerd/project.toml.")
        return None
    if project is None:
        report.add("project", "project", FAIL, "No NERD project found from %s." % Path.cwd(),
                   "Run inside a project, pass --project PATH, or run `nerd init PATH`.")
        return None
    report.project_root = str(project.root)
    report.add("project", "project", OK, "%s at %s" % (project.name, project.root))
    return project


def _check_database(report: DoctorReport, context: ProjectContext):
    from nerd.db import api as db_api

    try:
        path = context.resolve_database(must_exist=True)
    except ContextResolutionError as exc:
        report.add("database", "database", FAIL, str(exc),
                   "Run `nerd init` or a create step to make the database.")
        return None
    report.database = str(path)
    try:
        conn = db_api.connect(path, read_only=True)
    except Exception as exc:
        report.add("database", "database", FAIL, "Cannot open %s: %s" % (path, exc))
        return None
    try:
        from nerd.cli import _database_info

        info = _database_info(conn, path)
    except Exception as exc:
        conn.close()
        report.add("database", "database", FAIL, "Cannot read %s: %s" % (path, exc))
        return None
    version, latest = info["schema_version"], info["latest_schema_version"]
    if version > latest:
        report.add("database", "schema", FAIL,
                   "schema v%s is newer than this nerd supports (v%s)" % (version, latest),
                   "Upgrade nerd.")
    elif info["needs_migration"]:
        report.add("database", "schema", WARN,
                   "schema v%s; v%s is available (needs_migration)" % (version, latest),
                   "Run `nerd db migrate`.")
    else:
        report.add("database", "schema", OK, "%s (schema v%s)" % (path, version))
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
    """YAML files under the project root, skipping hidden dirs and outputs."""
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
                continue  # not every YAML under a project is a nerd config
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

    if conn is None:
        report.add("fastqs", "fastqs", SKIP, "no database to read samples from")
        return
    try:
        rows = conn.execute(
            "SELECT fq_source, fq_dir, r1_file, r2_file FROM sequencing_samples "
            "WHERE to_drop = 0"
        ).fetchall()
    except Exception as exc:
        report.add("fastqs", "fastqs", FAIL, "cannot read sequencing_samples: %s" % exc)
        return
    if not rows:
        report.add("fastqs", "fastqs", SKIP, "no samples in the database")
        return
    groups: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for row in rows:
        try:
            source = normalize_source(row["fq_source"])
        except FastqSourceError:
            source = str(row["fq_source"])
        groups.setdefault((source, str(row["fq_dir"])), []).append(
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
                    "Restore the files, or re-create the samples with the new location.")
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
        report.add("extras", "webui", WARN, "%s not installed; `nerd webui` is unavailable"
                   % ", ".join(missing), "pip install 'nerd[webui]'")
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
    conn = _check_database(report, context) if project is not None or context.db else None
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
