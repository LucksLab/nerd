"""Typed NERD project configuration and deterministic context discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import tomllib

from nerd.errors import ContextError


PROJECT_FILE = Path(".nerd/project.toml")
_CREDENTIAL_KEYS = {
    "password", "passphrase", "private_key", "identity_file", "key_file",
    "token", "secret", "api_key", "access_key", "secret_key",
}


class ContextResolutionError(ContextError):
    """Raised when a command has no valid, unambiguous project context."""


class ProjectConfigError(ContextError):
    """Raised when ``.nerd/project.toml`` is malformed or unsafe."""


def validate_project_name(name: str) -> str:
    """Return a non-empty project name or raise an actionable error.

    ``XXX.00.00.000`` remains the recommended Lucks Lab convention, but NERD
    also supports informal names such as ``test``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ProjectConfigError(
            "Invalid NERD project name %r. Use a non-empty name. "
            "Lucks Lab convention: EKC.07.00.000." % name
        )
    return name


@dataclass(frozen=True)
class ProjectConfig:
    """Stable project context loaded from ``.nerd/project.toml``."""

    name: str
    root: Path
    source_path: Path
    database: Path
    output_dir: Path
    default_executor: Optional[str] = None
    executors: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    containers: Dict[str, Any] = field(default_factory=dict)
    #: QC thresholds: workflow -> check -> {warn, fail, ...}. The lab's
    #: ``[qc]``, with each check the project sets replacing the lab's.
    qc: Dict[str, Dict[str, Dict[str, float]]] = field(default_factory=dict)
    #: Who owns the project (a NetID), and its global ID (``prj_...``).
    #: Both are None for a project created before 0.3.
    owner: Optional[str] = None
    project_uuid: Optional[str] = None
    #: ``[defaults.<workflow>]`` from the lab and the project, merged key by
    #: key (the project wins), with relative paths resolved.
    defaults: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    #: The settings layers this project was resolved with (nerd.settings).
    settings: Any = field(default=None, compare=False, repr=False)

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
        raise ProjectConfigError("project.toml %s must be a non-empty path string." % field_name)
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
    """Normalize a project root, ``.nerd`` directory, or direct TOML path."""
    candidate = value.expanduser()
    if candidate.name == "project.toml":
        source = candidate
    elif candidate.name == ".nerd":
        source = candidate / "project.toml"
    else:
        source = candidate / PROJECT_FILE
    source = source.resolve()
    if require and not source.is_file():
        raise ContextResolutionError(
            "No .nerd/project.toml found at %s. Run 'nerd init PATH --name NAME' "
            "or pass --db PATH for a legacy project." % source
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
    unknown = set(raw) - {"project", "paths", "executors", "containers", "qc", "defaults"}
    if unknown:
        raise ProjectConfigError(
            "%s has unknown top-level section(s): %s." % (source, ", ".join(sorted(unknown)))
        )
    project = raw.get("project") or {}
    paths = raw.get("paths") or {}
    executors = raw.get("executors") or {}
    containers = raw.get("containers") or {}
    for label, table in (("project", project), ("paths", paths),
                         ("executors", executors), ("containers", containers)):
        if not isinstance(table, dict):
            raise ProjectConfigError("%s [%s] must be a table." % (source, label))
    unknown_project = set(project) - {"name", "default_executor", "owner", "project_uuid"}
    unknown_paths = set(paths) - {"database", "output"}
    if unknown_project or unknown_paths:
        bad = sorted(unknown_project | unknown_paths)
        raise ProjectConfigError("%s has unknown project setting(s): %s." % (source, ", ".join(bad)))
    name = validate_project_name(project.get("name", ""))
    owner = project.get("owner")
    if owner is not None and (not isinstance(owner, str) or not owner.strip()):
        raise ProjectConfigError("%s [project].owner must be a non-empty string." % source)
    project_uuid = project.get("project_uuid")
    if project_uuid is not None:
        from nerd.ids import is_id

        if not isinstance(project_uuid, str) or not is_id(project_uuid, "project"):
            raise ProjectConfigError(
                "%s [project].project_uuid %r is not a project ID (prj_ + 32 hex digits)."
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
    # the joined lab (nerd.settings). Project paths are root-relative, so
    # project defaults resolve against the root too.
    from nerd.settings.errors import SettingsError
    from nerd.settings.defaults import validate_defaults
    from nerd.settings.resolve import Layer, Settings
    try:
        project_defaults = validate_defaults(raw.get("defaults"), "%s [defaults]" % source, root)
        settings = Settings.load(project=Layer("project", str(source), {
            "project": dict(project), "paths": dict(paths),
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
        # is missing too. The project still loads (status, queries, local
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
    """Find the project whose root contains ``start`` (a directory or file)."""
    directory = start.expanduser().resolve()
    if directory.is_file() or not directory.exists():
        directory = directory.parent
    for parent in (directory, *directory.parents):
        source = parent / PROJECT_FILE
        if source.exists():
            if not source.is_file():
                raise ContextResolutionError("Project marker %s is not a regular file." % source)
            try:
                return load_project(source)
            except ProjectConfigError as exc:
                raise ContextResolutionError(str(exc)) from exc
    return None


def _config_and_cwd_project(
    config_path: Optional[Path], cwd: Optional[Path],
) -> Optional[ProjectConfig]:
    """The project that contains the config, else the one found from cwd.

    A config inside one project run from inside another is ambiguous, so it
    is an error rather than a silent choice.
    """
    from_config = discover_project(Path(config_path)) if config_path is not None else None
    from_cwd = discover_project(cwd if cwd is not None else Path.cwd())
    if from_config is not None and from_cwd is not None and from_config.root != from_cwd.root:
        raise ContextResolutionError(
            "Config %s belongs to project %r (%s), but the current directory is in "
            "project %r (%s). Run from the config's project, or pass --project to choose."
            % (Path(config_path).resolve(), from_config.name, from_config.root,
               from_cwd.name, from_cwd.root)
        )
    return from_config or from_cwd


@dataclass(frozen=True)
class ProjectContext:
    """Invocation-scoped explicit selectors plus project discovery.

    Order: ``--db``/``--project`` -> the project containing the config file ->
    the project found from the working directory -> ``NERD_PROJECT``/``NERD_DB``.
    """

    db: Optional[Path] = None
    project: Optional[Path] = None

    def with_overrides(
        self, *, db: Optional[Path] = None, project: Optional[Path] = None
    ) -> "ProjectContext":
        return ProjectContext(db=db or self.db, project=project or self.project)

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
            if env.get("NERD_PROJECT"):
                return load_project(Path(env["NERD_PROJECT"]))
        except ProjectConfigError as exc:
            raise ContextResolutionError(str(exc)) from exc
        if required:
            raise ContextResolutionError(
                "No NERD project found. Run 'nerd init PATH --name NAME' or pass --project PATH."
            )
        return None

    def resolve_database(
        self, *, config_path: Optional[Path] = None, must_exist: bool = False,
        environ: Optional[Mapping[str, str]] = None,
        cwd: Optional[Path] = None,
    ) -> Path:
        """Resolve the database: explicit, config's project, cwd project, environment."""
        env = os.environ if environ is None else environ
        candidate: Optional[Path] = None
        if self.db is not None:
            candidate = self.db
        elif self.project is not None:
            candidate = _database_for_project(self.project)
        else:
            project = _config_and_cwd_project(config_path, cwd)
            if project is not None:
                candidate = project.database
            elif env.get("NERD_PROJECT"):
                candidate = _database_for_project(Path(env["NERD_PROJECT"]))
            elif env.get("NERD_DB"):
                candidate = Path(env["NERD_DB"])
        if candidate is None:
            if config_path is not None:
                raise ContextResolutionError(
                    "No nerd project found for %s; run `nerd init` or pass --db."
                    % Path(config_path).resolve()
                )
            raise ContextResolutionError(
                "No NERD database context found. Pass --db PATH or --project PATH, "
                "set NERD_PROJECT/NERD_DB, or run inside a project created with "
                "'nerd init PATH --name NAME'."
            )
        resolved = candidate.expanduser()
        if not resolved.is_absolute():
            # --db and NERD_DB are typed on the command line, so a relative
            # value means relative to where the command was typed.
            resolved = (cwd if cwd is not None else Path.cwd()) / resolved
        resolved = resolved.resolve()
        if must_exist and not resolved.is_file():
            raise ContextResolutionError(
                "NERD database does not exist at %s. Read-only commands never initialize "
                "a database; select an existing one with --db or --project." % resolved
            )
        return resolved


def _database_for_project(project: Path) -> Path:
    marker = project_file_for(project, require=False)
    try:
        return load_project(marker).database if marker.exists() else _legacy_database_for_project(project)
    except ProjectConfigError as exc:
        raise ContextResolutionError(str(exc)) from exc


def _legacy_database_for_project(project: Path) -> Path:
    project = project.expanduser()
    if project.name == "project.toml":
        project = project.parent.parent
    if project.suffix in {".sqlite", ".sqlite3", ".db"}:
        return project
    hidden = project / ".nerd" / "nerd.sqlite"
    return hidden if hidden.is_file() else project / "nerd.sqlite"


def render_project_toml(
    name: str, *, database: str = ".nerd/nerd.sqlite",
    output: str = "outputs", default_executor: Optional[str] = "local",
    owner: Optional[str] = None, project_uuid: Optional[str] = None,
) -> str:
    """Deterministically render the small project file controlled by ``nerd init``."""
    name = validate_project_name(name)
    lines = ["[project]", "name = %s" % json.dumps(name, ensure_ascii=False)]
    if owner:
        lines.append("owner = %s" % json.dumps(owner, ensure_ascii=False))
    if project_uuid:
        lines.append("project_uuid = %s" % json.dumps(project_uuid, ensure_ascii=False))
    if default_executor:
        lines.append("default_executor = %s" % json.dumps(default_executor, ensure_ascii=False))
    lines.extend([
        "", "[paths]", "database = %s" % json.dumps(database, ensure_ascii=False),
        "output = %s" % json.dumps(output, ensure_ascii=False),
    ])
    if default_executor == "local":
        lines.extend(["", "[executors.local]", 'type = "local"'])
    return "\n".join(lines) + "\n"
