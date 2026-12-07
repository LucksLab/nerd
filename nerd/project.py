"""Typed NERD experiment configuration and deterministic context discovery.

In the code an experiment is still called a project (``ProjectConfig``,
``find_project``); users see "experiment" everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import tomllib

from nerd.errors import ContextError
from nerd.store.errors import LegacyDatabaseError


PROJECT_FILE = Path(".nerd/experiment.toml")
#: Where nerd 0.2 kept its project file; a folder with it and no
#: experiment.toml is a 0.2 project, refused with a hint to re-create it.
LEGACY_PROJECT_FILE = Path(".nerd/project.toml")
#: The environment variable naming the experiment when nothing else does,
#: and its 0.2 name (refused with a hint).
ENV_VAR = "NERD_EXPERIMENT"
LEGACY_ENV_VAR = "NERD_PROJECT"
_CREDENTIAL_KEYS = {
    "password", "passphrase", "private_key", "identity_file", "key_file",
    "token", "secret", "api_key", "access_key", "secret_key",
}


class ContextResolutionError(ContextError):
    """Raised when a command has no valid, unambiguous experiment context."""


class ProjectConfigError(ContextError):
    """Raised when ``.nerd/experiment.toml`` is malformed or unsafe."""


class LegacyProjectError(ContextResolutionError):
    """A nerd 0.2 project: ``.nerd/project.toml`` and no ``.nerd/experiment.toml``."""

    hint = LegacyDatabaseError.hint


class LegacyProjectDatabaseError(LegacyProjectError, LegacyDatabaseError):
    """A 0.2 project whose 0.2 database is still there: refused naming the database."""


def legacy_project_error(root: Path) -> LegacyProjectError:
    """The one-line refusal of the 0.2 project at ``root`` (with its hint).

    When the folder holds its 0.2 database, the line names the database, as
    :func:`nerd.store.connect.refuse_legacy_project` does, and the error is
    also a :class:`~nerd.store.errors.LegacyDatabaseError`.
    """
    from nerd.store.connect import is_legacy_database

    root = Path(root)
    database = root / ".nerd" / "nerd.sqlite"
    try:
        with (root / LEGACY_PROJECT_FILE).open("rb") as handle:
            written = ((tomllib.load(handle).get("paths") or {}).get("database"))
        if isinstance(written, str) and written.strip():
            database = Path(written).expanduser()
            database = database if database.is_absolute() else root / database
    except (OSError, tomllib.TOMLDecodeError, AttributeError):
        pass
    if database.is_file() and is_legacy_database(database):
        return LegacyProjectDatabaseError("%s is a nerd 0.2 database, which this nerd does not read or "
                                          "migrate." % database.resolve())
    return LegacyProjectError(
        "%s is a nerd 0.2 project (.nerd/project.toml, no .nerd/experiment.toml), which this "
        "nerd does not read or migrate." % root)


def validate_project_name(name: str) -> str:
    """Return a non-empty experiment name or raise an actionable error.

    ``XXX.00.00.000`` remains the recommended Lucks Lab convention, but NERD
    also supports informal names such as ``test``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ProjectConfigError(
            "Invalid NERD experiment name %r. Use a non-empty name. "
            "Lucks Lab convention: EKC.07.00.000." % name
        )
    return name


@dataclass(frozen=True)
class ProjectConfig:
    """Stable experiment context loaded from ``.nerd/experiment.toml``."""

    name: str
    root: Path
    source_path: Path
    #: ``[paths].database``: where a 0.2 project kept its database (default
    #: ``.nerd/nerd.sqlite``). nerd 0.3 reads it only to refuse a 0.2
    #: database; an experiment's stores are always ``.nerd/inputs.sqlite`` and
    #: ``.nerd/results/``.
    database: Path
    output_dir: Path
    default_executor: Optional[str] = None
    executors: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    containers: Dict[str, Any] = field(default_factory=dict)
    #: QC thresholds: workflow -> check -> {warn, fail, ...}. The lab's
    #: ``[qc]``, with each check the experiment sets replacing the lab's.
    qc: Dict[str, Dict[str, Dict[str, float]]] = field(default_factory=dict)
    #: Who owns the experiment (a NetID), and its global ID
    #: (``[experiment].experiment_id``, ``exp_...``). Both are optional.
    owner: Optional[str] = None
    project_uuid: Optional[str] = None
    #: ``[defaults.<workflow>]`` from the lab and the experiment, merged key
    #: by key (the experiment wins), with relative paths resolved.
    defaults: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    #: The settings layers this experiment was resolved with (nerd.settings).
    settings: Any = field(default=None, compare=False, repr=False)

    @property
    def inputs_store(self) -> Path:
        """The experiment's inputs store (written by the owner's create tasks)."""
        return self.root / ".nerd" / "inputs.sqlite"

    @property
    def results_dir(self) -> Path:
        """The folder holding each person's results file (``<netid>.sqlite``)."""
        return self.root / ".nerd" / "results"

    def analysis_defaults(self) -> Dict[str, Any]:
        run: Dict[str, Any] = {"output_dir": str(self.output_dir)}
        if self.default_executor:
            run["executor"] = self.default_executor
        result: Dict[str, Any] = {"run": run}
        if self.executors:
            result["executors"] = {key: dict(value) for key, value in self.executors.items()}
        if self.containers:
            result["containers"] = dict(self.containers)
        if self.qc:
            result["qc"] = {name: {check: dict(levels) for check, levels in block.items()}
                            for name, block in self.qc.items()}
        return result


def _resolve_from_root(value: Any, root: Path, field_name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ProjectConfigError("experiment.toml %s must be a non-empty path string." % field_name)
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _reject_credentials(value: Any, location: str = "executors") -> None:
    if not isinstance(value, dict):
        return
    for key, item in value.items():
        key_text = str(key).lower()
        here = "%s.%s" % (location, key)
        if key_text in _CREDENTIAL_KEYS or any(
            part in key_text for part in ("password", "secret", "private_key")
        ):
            raise ProjectConfigError(
                "%s must not contain credentials or private keys; use OpenSSH config, "
                "ssh-agent, or the relevant environment-based credential provider." % here
            )
        _reject_credentials(item, here)


def project_file_for(value: Path, *, require: bool = True) -> Path:
    """Normalize an experiment root, ``.nerd`` directory, or direct TOML path.

    With ``require``, a folder holding a 0.2 ``.nerd/project.toml`` and no
    ``experiment.toml`` is refused (:class:`LegacyProjectError`).
    """
    candidate = value.expanduser()
    if candidate.name == PROJECT_FILE.name:
        source = candidate
    elif candidate.name == LEGACY_PROJECT_FILE.name:
        source = candidate.parent / PROJECT_FILE.name
    elif candidate.name == ".nerd":
        source = candidate / PROJECT_FILE.name
    else:
        source = candidate / PROJECT_FILE
    source = source.resolve()
    if require and not source.is_file():
        legacy = source.parent / LEGACY_PROJECT_FILE.name
        if legacy.is_file():
            raise legacy_project_error(legacy.parent.parent)
        raise ContextResolutionError(
            "No .nerd/experiment.toml found at %s. Run 'nerd experiment new PATH' "
            "or pass --experiment PATH." % source
        )
    return source


def load_project(value: Path) -> ProjectConfig:
    source = project_file_for(value)
    try:
        with source.open("rb") as handle:
            raw = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ProjectConfigError("Malformed TOML in %s: %s" % (source, exc)) from exc
    except OSError as exc:
        raise ProjectConfigError("Could not read %s: %s" % (source, exc)) from exc
    unknown = set(raw) - {"experiment", "paths", "executors", "containers", "qc", "defaults"}
    if unknown:
        raise ProjectConfigError(
            "%s has unknown top-level section(s): %s." % (source, ", ".join(sorted(unknown)))
        )
    project = raw.get("experiment") or {}
    paths = raw.get("paths") or {}
    executors = raw.get("executors") or {}
    containers = raw.get("containers") or {}
    for label, table in (("experiment", project), ("paths", paths),
                         ("executors", executors), ("containers", containers)):
        if not isinstance(table, dict):
            raise ProjectConfigError("%s [%s] must be a table." % (source, label))
    unknown_project = set(project) - {"name", "default_executor", "owner", "experiment_id"}
    unknown_paths = set(paths) - {"database", "output"}
    if unknown_project or unknown_paths:
        bad = sorted(unknown_project | unknown_paths)
        raise ProjectConfigError("%s has unknown experiment setting(s): %s." % (source, ", ".join(bad)))
    name = validate_project_name(project.get("name", ""))
    owner = project.get("owner")
    if owner is not None and (not isinstance(owner, str) or not owner.strip()):
        raise ProjectConfigError("%s [experiment].owner must be a non-empty string." % source)
    project_uuid = project.get("experiment_id")
    if project_uuid is not None:
        from nerd.ids import is_id

        if not isinstance(project_uuid, str) or not is_id(project_uuid, "experiment"):
            raise ProjectConfigError(
                "%s [experiment].experiment_id %r is not an experiment ID (exp_ + 32 hex digits)."
                % (source, project_uuid))
    root = source.parent.parent.resolve()
    database = _resolve_from_root(paths.get("database", ".nerd/nerd.sqlite"), root, "paths.database")
    output = _resolve_from_root(paths.get("output", "outputs"), root, "paths.output")
    normalized_executors: Dict[str, Dict[str, Any]] = {}
    for profile_name, profile in executors.items():
        if not isinstance(profile_name, str) or not profile_name:
            raise ProjectConfigError("Executor profile names must be non-empty strings.")
        if isinstance(profile, str):
            profile = {"type": profile}
        if not isinstance(profile, dict):
            raise ProjectConfigError("Executor profile %r must be a table or type string." % profile_name)
        normalized = dict(profile)
        for path_key in ("container_sif", "cache_dir", "script_path"):
            if isinstance(normalized.get(path_key), str):
                normalized[path_key] = str(_resolve_from_root(
                    normalized[path_key], root, "executors.%s.%s" % (profile_name, path_key)
                ))
        normalized_executors[profile_name] = normalized
    unknown_containers = set(containers) - {"cache_dir", "runtime", "runtime_dir"}
    if unknown_containers:
        raise ProjectConfigError(
            "%s has unsupported container setting(s): %s." % (
                source, ", ".join(sorted(unknown_containers))
            )
        )
    normalized_containers = dict(containers)
    for path_key in ("cache_dir", "runtime_dir"):
        if isinstance(normalized_containers.get(path_key), str):
            normalized_containers[path_key] = str(_resolve_from_root(
                normalized_containers[path_key], root, "containers.%s" % path_key
            ))
    _reject_credentials(normalized_containers, "containers")
    _reject_credentials(normalized_executors)
    from nerd.qc import QCConfigError, validate_project_qc
    try:
        qc_thresholds = validate_project_qc(raw.get("qc"), "%s [qc]" % source)
    except QCConfigError as exc:
        raise ProjectConfigError(str(exc)) from exc
    # Executors, QC thresholds and defaults merge with the user config and
    # the joined lab (nerd.settings). Experiment paths are root-relative, so
    # experiment defaults resolve against the root too.
    from nerd.settings.errors import SettingsError
    from nerd.settings.defaults import validate_defaults
    from nerd.settings.resolve import Layer, Settings
    try:
        project_defaults = validate_defaults(raw.get("defaults"), "%s [defaults]" % source, root)
        settings = Settings.load(project=Layer("experiment", str(source), {
            "experiment": dict(project), "paths": dict(paths),
            "executors": normalized_executors, "containers": normalized_containers,
            "qc": qc_thresholds, "defaults": project_defaults,
        }))
        merged_executors = settings.merged_executors()
        merged_qc = settings.merged_qc()
        merged_defaults = settings.merged_defaults()
    except SettingsError as exc:
        raise ProjectConfigError(str(exc), hint=exc.hint) from exc
    default_executor = project.get("default_executor")
    if default_executor is not None:
        default_executor = str(default_executor)
        defined = default_executor in merged_executors or default_executor in {
            "local", "process", "local_process", "slurm", "local_slurm",
            "ssh_slurm", "remote_slurm",
        }
        # When the joined lab has not synced, a default executor it defines
        # is missing too. The experiment still loads (status, queries, local
        # runs); using that executor fails then, after the lab warning.
        if not defined and settings.lab_warning is None:
            raise ProjectConfigError(
                "Default executor %r is not defined in [executors]." % default_executor
            )
    if merged_executors:
        try:
            from nerd.scheduler.profiles import load_executor_profile
            cfg = {"executors": merged_executors}
            for profile_name in merged_executors:
                # {user} is filled when a profile is used, not on every load.
                load_executor_profile(cfg, profile_name, fill_user=False)
        except ValueError as exc:
            raise ProjectConfigError(str(exc)) from exc
    return ProjectConfig(
        name=name, root=root, source_path=source, database=database,
        output_dir=output, default_executor=default_executor,
        executors=merged_executors, containers=normalized_containers,
        qc=merged_qc, owner=owner, project_uuid=project_uuid,
        defaults=merged_defaults, settings=settings,
    )


def discover_project(start: Path) -> Optional[ProjectConfig]:
    """Find the experiment whose root contains ``start`` (a directory or file).

    The nearest folder with a ``.nerd/experiment.toml`` wins; a nearer 0.2
    project (``.nerd/project.toml`` alone) is refused.
    """
    directory = start.expanduser().resolve()
    if directory.is_file() or not directory.exists():
        directory = directory.parent
    for parent in (directory, *directory.parents):
        source = parent / PROJECT_FILE
        if source.exists():
            if not source.is_file():
                raise ContextResolutionError("Experiment marker %s is not a regular file." % source)
            try:
                return load_project(source)
            except ProjectConfigError as exc:
                raise ContextResolutionError(str(exc)) from exc
        if (parent / LEGACY_PROJECT_FILE).is_file():
            raise legacy_project_error(parent)
    return None


def _config_and_cwd_project(
    config_path: Optional[Path], cwd: Optional[Path],
) -> Optional[ProjectConfig]:
    """The experiment that contains the config, else the one found from cwd.

    A config inside one experiment run from inside another is ambiguous, so
    it is an error rather than a silent choice.
    """
    from_config = discover_project(Path(config_path)) if config_path is not None else None
    try:
        from_cwd = discover_project(cwd if cwd is not None else Path.cwd())
    except LegacyProjectError:
        if from_config is None:
            raise
        from_cwd = None
    if from_config is not None and from_cwd is not None and from_config.root != from_cwd.root:
        raise ContextResolutionError(
            "Config %s belongs to experiment %r (%s), but the current directory is in "
            "experiment %r (%s). Run from the config's experiment, or pass --experiment to choose."
            % (Path(config_path).resolve(), from_config.name, from_config.root,
               from_cwd.name, from_cwd.root)
        )
    return from_config or from_cwd


@dataclass(frozen=True)
class ProjectContext:
    """Invocation-scoped explicit selectors plus experiment discovery.

    Order: ``--experiment`` -> the experiment containing the config file ->
    the experiment found from the working directory -> ``NERD_EXPERIMENT``.
    (0.2's ``--db`` and ``NERD_DB`` are gone: an experiment's stores are
    always under its ``.nerd/``.) ``project`` is the ``--experiment`` path.
    """

    project: Optional[Path] = None

    def with_overrides(self, *, project: Optional[Path] = None) -> "ProjectContext":
        return ProjectContext(project=project or self.project)

    def resolve_project(
        self, *, environ: Optional[Mapping[str, str]] = None,
        cwd: Optional[Path] = None, required: bool = False,
        config_path: Optional[Path] = None,
    ) -> Optional[ProjectConfig]:
        env = os.environ if environ is None else environ
        try:
            if self.project is not None:
                return load_project(self.project)
            discovered = _config_and_cwd_project(config_path, cwd)
            if discovered is not None:
                return discovered
            if env.get(ENV_VAR):
                return load_project(Path(env[ENV_VAR]))
            if env.get(LEGACY_ENV_VAR):
                raise ContextResolutionError(
                    "%s is set, but nerd 0.3 reads %s." % (LEGACY_ENV_VAR, ENV_VAR),
                    hint="Rename it: export %s=%s" % (ENV_VAR, env[LEGACY_ENV_VAR]))
        except ProjectConfigError as exc:
            raise ContextResolutionError(str(exc)) from exc
        if required:
            raise ContextResolutionError(
                "No NERD experiment found. Run 'nerd init PATH --name NAME' or pass --experiment PATH."
            )
        return None


def render_project_toml(
    name: str, *, database: Optional[str] = None,
    output: str = "outputs", default_executor: Optional[str] = "local",
    owner: Optional[str] = None, project_uuid: Optional[str] = None,
) -> str:
    """Deterministically render the small experiment file controlled by ``nerd init``.

    ``project_uuid`` is written as ``experiment_id``.
    """
    name = validate_project_name(name)
    lines = ["[experiment]", "name = %s" % json.dumps(name, ensure_ascii=False)]
    if owner:
        lines.append("owner = %s" % json.dumps(owner, ensure_ascii=False))
    if project_uuid:
        lines.append("experiment_id = %s" % json.dumps(project_uuid, ensure_ascii=False))
    if default_executor:
        lines.append("default_executor = %s" % json.dumps(default_executor, ensure_ascii=False))
    lines.extend(["", "[paths]"])
    if database:
        lines.append("database = %s" % json.dumps(database, ensure_ascii=False))
    lines.append("output = %s" % json.dumps(output, ensure_ascii=False))
    if default_executor == "local":
        lines.extend(["", "[executors.local]", 'type = "local"'])
    return "\n".join(lines) + "\n"
