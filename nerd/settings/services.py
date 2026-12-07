"""What the setup, lab, experiment, config-where and executor commands do.

Each function takes plain arguments, never prompts, and returns a
JSON-ready dict (or a dataclass with ``to_dict``). The CLI in
:mod:`nerd.settings.commands` only parses flags and prints; the interactive
prompts planned for wave 4.5b call these same functions.
"""

from __future__ import annotations

import getpass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from nerd.settings import registry
from nerd.settings.errors import SettingsError
from nerd.settings.lab import LabConfig, init_lab, load_lab
from nerd.settings.resolve import Settings, Setting
from nerd.settings.user import (
    UserConfig, load_user_config, remember_project, save_user_config, update_identity,
)


def _lab_summary(lab: Optional[LabConfig]) -> Optional[Dict[str, Any]]:
    return {"name": lab.name, "path": str(lab.root)} if lab else None


def _register_person(lab: LabConfig, user: UserConfig) -> Optional[Dict[str, Any]]:
    """Add the user to ``registry/people`` once; never fail a join over it.

    A person entry that already exists (perhaps with an older spelling of
    the name) is left as it is.
    """
    if not (user.netid and user.name):
        return None
    entry = registry.person_entry(name=user.name, netid=user.netid)
    path = registry.entry_path(lab.root, "person", entry["id"])
    if path.exists():
        return {"status": "unchanged", "id": entry["id"], "path": str(path)}
    result = registry.add_entry(lab.root, entry, added_by=user.netid)
    return {"status": result.status, "id": result.id, "path": str(result.path)}


# ------------------------------------------------------------------ setup

def setup_user(*, name: str, netid: str, lab: Optional[Path] = None,
               environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Write ``[user]`` (and ``[lab]`` when given) to the user config."""
    lab_config = load_lab(lab) if lab is not None else None  # check before writing
    config = update_identity(name=name, netid=netid,
                             lab_path=lab_config.root if lab_config else None, environ=environ)
    warnings = []
    if lab_config is None and config.lab_path is not None:
        try:
            lab_config = load_lab(config.lab_path)
        except SettingsError as exc:  # identity is saved; the lab can be fixed later
            warnings.append("Joined lab is unreadable: %s" % exc)
    person = _register_person(lab_config, config) if lab_config else None
    payload = {
        "schema_version": "1.0", "status": "saved", "user_config": str(config.path),
        "name": config.name, "netid": config.netid, "lab": _lab_summary(lab_config),
        "person": person,
        "next_command": None if lab_config else "nerd lab join PATH",
    }
    if warnings:
        payload["warnings"] = warnings
    return payload


# ------------------------------------------------------------------ lab

def lab_init(path: Path, *, name: str,
             environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    user = load_user_config(environ=environ)
    lab = init_lab(path, name=name, created_by=user.netid)
    # A new lab starts with the probes nerd ships, so its imports resolve
    # them the same way a lab-less install does.
    seeded = [registry.add_entry(lab.root, entry, added_by=registry.BUILTIN_ADDED_BY).id
              for entry in registry.builtin_entries()]
    return {
        "schema_version": "1.0", "status": "created", "name": lab.name,
        "path": str(lab.root), "lab_file": str(lab.path),
        "registry": str(lab.registry_dir), "saved": str(lab.saved_dir),
        "builtin_entries": seeded,
        "next_command": "nerd lab join %s" % lab.root,
    }


def lab_join(path: Path, *, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Check the folder is a lab and record it in the user config."""
    lab = load_lab(path)
    config = load_user_config(environ=environ)
    previous = config.lab_path
    config.lab_path = lab.root
    save_user_config(config)
    person = _register_person(lab, config)
    return {
        "schema_version": "1.0", "status": "joined", "name": lab.name, "path": str(lab.root),
        "previous_lab": str(previous) if previous and previous != lab.root else None,
        "user_config": str(config.path), "person": person,
        "next_command": None if config.netid else "nerd setup --name NAME --netid NETID",
    }


def lab_preview(path: Path) -> Dict[str, Any]:
    """What joining a lab folder brings, without joining it.

    ``is_lab`` is False (with a ``message``) for a folder without lab.toml;
    a lab.toml that is there but wrong is an error.
    """
    from nerd.settings.errors import SettingsFileUnavailable
    from nerd.settings.lab import REGISTRY_TYPES

    try:
        lab = load_lab(path)
    except SettingsFileUnavailable as exc:
        return {"schema_version": "1.0", "is_lab": False, "path": str(Path(path).expanduser()),
                "message": str(exc), "hint": exc.hint}
    registry_counts = {kind: len(list((lab.registry_dir / folder).glob("*.yaml")))
                       for kind, folder in REGISTRY_TYPES.items()}
    executors = {name: {key: table[key] for key in ("preset", "type", "account", "partition")
                        if key in table}
                 for name, table in lab.executors.items()}
    return {
        "schema_version": "1.0", "is_lab": True, "name": lab.name, "path": str(lab.root),
        "executors": executors, "defaults": sorted(lab.defaults),
        "qc_checks": sum(len(checks) for checks in lab.qc.values()), "registry": registry_counts,
    }


def describe_lab_preview(preview: Mapping[str, Any]) -> str:
    """One plain sentence: what joining the lab brings."""
    parts = []
    for name, table in (preview.get("executors") or {}).items():
        details = ", ".join("%s %s" % (key, table[key]) for key in ("account", "partition")
                            if key in table)
        parts.append("the %s executor%s" % (name, " (%s)" % details if details else ""))
    if preview.get("defaults"):
        parts.append("defaults for %s" % ", ".join(preview["defaults"]))
    if preview.get("qc_checks"):
        parts.append("%d QC threshold%s" % (preview["qc_checks"], "" if preview["qc_checks"] == 1 else "s"))
    from nerd.settings.lab import REGISTRY_TYPES

    counts = preview.get("registry") or {}
    # REGISTRY_TYPES maps each kind to its plural folder name (person -> people).
    listed = ["%d %s" % (count, (kind if count == 1 else REGISTRY_TYPES.get(kind, kind)).replace("_", " "))
              for kind, count in counts.items() if count]
    if listed:
        parts.append("a registry of %s" % ", ".join(listed))
    brings = "; ".join(parts) if parts else "nothing yet (an empty lab)"
    return "%s: %s." % (preview.get("name"), brings)


def current_lab(lab: Optional[Path] = None, *,
                environ: Optional[Mapping[str, str]] = None) -> LabConfig:
    """The lab from ``--lab``, else the user config; an error when there is none.

    Unlike loading an experiment, these commands act on the lab, so a joined lab
    that is missing (not synced yet) is an error here, not a warning.
    """
    if lab is not None:
        return load_lab(lab)
    config = load_user_config(environ=environ)
    if config.lab_path is None:
        raise SettingsError("No lab joined on this computer.",
                            hint="Run `nerd lab join PATH`, or pass --lab PATH.")
    try:
        return load_lab(config.lab_path)
    except SettingsError as exc:
        raise type(exc)("%s (lab from %s [lab].path)." % (str(exc).rstrip("."), config.path),
                        hint=exc.hint) from exc


def current_netid(environ: Optional[Mapping[str, str]] = None) -> str:
    config = load_user_config(environ=environ)
    if not config.netid:
        raise SettingsError("nerd does not know who you are, so it cannot record added_by.",
                            hint="Run `nerd setup --name NAME --netid NETID` first.")
    return config.netid


def current_person(environ: Optional[Mapping[str, str]] = None) -> str:
    """Who you are in an experiment: your NetID from `nerd setup`, else your OS login.

    `nerd init` names the same person the owner when no NetID is set, so the
    owner can import before running setup.
    """
    return load_user_config(environ=environ).netid or _os_user()


def lab_add(entry_type: str, *, lab: Optional[Path] = None,
            environ: Optional[Mapping[str, str]] = None,
            **fields: Any) -> registry.RegistryResult:
    """Add one registry entry. ``fields`` are the ``*_entry`` builder arguments."""
    kind = registry.normalize_kind(entry_type)
    builders = {
        "construct": registry.construct_entry, "buffer": registry.buffer_entry,
        "additive": registry.additive_entry, "probe": registry.probe_entry,
        "sequencing_run": registry.sequencing_run_entry,
    }
    if kind not in builders:
        raise SettingsError("`nerd lab add` takes construct, buffer, additive, probe or seqrun, not %s."
                            % kind, hint="People are added by `nerd lab join`.")
    added_by = current_netid(environ)
    lab_config = current_lab(lab, environ=environ)
    entry = builders[kind](**fields)
    return registry.add_entry(lab_config.root, entry, added_by=added_by)


def lab_import(paths: Sequence[Any], *, lab: Optional[Path] = None, dry_run: bool = False,
               environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Add the constructs, buffers and sequencing runs of entry files to the lab registry, all or nothing.

    Every entry is read as an import reads it, then checked against the lab
    registry and the other files: a construct's ID comes from its sequence,
    a buffer's from its name and a sequencing run's from its run_name, so
    the same ID with other content (another name, disp_name, pH,
    composition, site numbering, date, sequencer or run manager) is an
    error and nothing is written. An identical entry is ``unchanged``.
    """
    from nerd.inputs import entries as entry_files
    from nerd.inputs import registry as reg
    from nerd.inputs.issues import Issues, Where

    lab_config = current_lab(lab, environ=environ)
    added_by = current_netid(environ)
    issues = Issues()
    known = {(entry.kind, entry.id): entry
             for entry in reg.lab_entries(lab_config.root, issues) + reg.lab_runs(lab_config.root, issues)}
    planned: Dict[Any, Any] = {}
    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    for path in entry_files.collect(paths):
        kind, row = entry_files.read_entry_file(path)
        try:
            entry = _entry_of(kind, row, path, reg, Issues, Where, entry_files)
        except SettingsError as exc:
            errors.append({"file": str(path), "error": str(exc), "hint": exc.hint})
            continue
        key = (entry.kind, entry.id)
        if key in planned:
            base, where = planned[key]
        elif key in known:
            base, where = known[key], known[key].path or "the lab registry"
        else:
            base, where = None, None
        diffs = _entry_differences(kind, base, entry, reg) if base is not None else []
        if diffs:
            errors.append({"file": str(path), "error": "%s %s is already defined in %s with different content: %s." % (
                kind, entry.id, where, "; ".join(diffs)), "hint": _entry_hint(kind, base, reg)})
            continue
        if key in planned:
            results.append({"file": str(path), "type": kind, "id": entry.id, "name": entry.name,
                            "status": "duplicate", "note": "same as %s" % where})
            continue
        planned[key] = (entry, str(path))
        results.append({"file": str(path), "type": kind, "id": entry.id, "name": entry.name,
                        "status": "unchanged" if key in known else "added"})
    payload = {"schema_version": "1.0", "lab": _lab_summary(lab_config), "dry_run": dry_run,
               "ok": not errors, "written": False, "entries": results, "errors": errors}
    if errors or dry_run:
        return payload
    for key, (entry, _) in planned.items():
        if key not in known:
            written = reg.run_lab_entry(entry.id, entry.content) if entry.kind == "sequencing_run" \
                else reg.lab_entry(entry)
            registry.add_entry(lab_config.root, written, added_by=added_by)
    payload["written"] = True
    return payload


def _entry_of(kind, row, path, reg, Issues, Where, entry_files):
    """One entry file as a registry entry, or SettingsError naming what is wrong."""
    from nerd import ids

    if kind == "sequencing_run":
        content = {key: str(row.get(key) or "").strip() for key in reg.RUN_FIELDS}
        extra = sorted(set(row) - set(reg.RUN_FIELDS) - {"file", "row", "kind"})
        if extra:
            raise SettingsError("a sequencing run has no key %s." % ", ".join(map(repr, extra)),
                                hint="Keys of a sequencing run: %s." % ", ".join(reg.RUN_FIELDS))
        missing = [key for key in reg.RUN_FIELDS if not content[key]]
        if missing:
            raise SettingsError("sequencing run %s has no %s." % (content["run_name"] or "?", ", ".join(missing)))
        try:
            return reg.Entry(kind, ids.run_id(content["run_name"]), content, "import")
        except ids.IdError as exc:
            raise SettingsError(str(exc)) from None
    found = Issues()
    entry = reg.read_definition(kind, {k: v for k, v in row.items() if k not in ("file", "kind")},
                                Where(entry_files.SECTION[kind], 1, str(path)), found, lambda value, where: value)
    if entry is None:
        first = next(issue for issue in found.items if issue.is_error)
        raise SettingsError(first.message, hint=first.hint)
    return entry


def _entry_differences(kind, base, entry, reg) -> List[str]:
    if kind == "sequencing_run":
        return ["%s: %r vs %r" % (key, base.content.get(key), entry.content.get(key))
                for key in reg.RUN_FIELDS if str(base.content.get(key)) != str(entry.content.get(key))]
    return reg.differences(kind, base.content, entry.content)


def _entry_hint(kind, base, reg) -> str:
    if kind == "sequencing_run":
        return "The ID comes from the run name; make the file match the lab's entry (%s)." % (base.path or base.id)
    return reg._conflict_hint(kind, base)


def construct_fields(*, name: str, disp_name: Optional[str], sequence: Optional[str],
                     fasta: Optional[Path]) -> Dict[str, Any]:
    """Arguments for :func:`registry.construct_entry` from --sequence or --fasta."""
    if bool(sequence) == bool(fasta):
        raise SettingsError("Give the construct's sequence with --sequence or --fasta (one of them).")
    if fasta is not None:
        _, sequence = registry.read_fasta(fasta)
    return {"name": name, "disp_name": disp_name, "sequence": sequence}


def registry_list(kind: Optional[str] = None, *, lab: Optional[Path] = None,
                  environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    lab_config = current_lab(lab, environ=environ)
    entries = registry.list_entries(lab_config.root, kind)
    return {"schema_version": "1.0", "lab": _lab_summary(lab_config),
            "type": registry.normalize_kind(kind) if kind else None,
            "count": len(entries), "entries": entries}


# ------------------------------------------------------------------ experiments

def _os_user() -> str:
    try:
        return getpass.getuser()
    except Exception:  # no passwd entry (some containers)
        return "unknown"


def project_new(path: Path, *, name: Optional[str] = None, existing: bool = False,
                output_dir: str = "outputs", environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Create an experiment folder: ``nerd experiment new`` and ``nerd init``.

    Writes ``.nerd/experiment.toml`` (with ``owner`` and ``experiment_id``),
    the output folder, AGENTS.md and the empty inputs store
    (``.nerd/inputs.sqlite``, owned by the owner), then lists the experiment
    first in the user config's recent experiments. Each person's results
    file is created by their first task.
    """
    from nerd.ids import new_id
    from nerd.store.connect import open_store
    from nerd.project import (
        PROJECT_FILE, ProjectConfigError, load_project, render_project_toml, validate_project_name,
    )
    from nerd.settings.tomlio import atomic_write_text

    target = Path(path).expanduser().resolve()
    inferred = target.name or None
    if name is None and inferred is None:
        raise ProjectConfigError(
            "Cannot infer an experiment name from directory %r. Pass --name NAME." % target.name)
    project_name = validate_project_name(name if name is not None else inferred or "")
    if target.exists() and not target.is_dir():
        raise ProjectConfigError("Initialization target is not a directory: %s" % target)
    if target.exists() and any(target.iterdir()) and not existing:
        raise ProjectConfigError(
            "%s is not empty. Re-run with --existing to add only NERD experiment assets safely." % target)
    project_file = target / PROJECT_FILE
    if project_file.exists():
        raise ProjectConfigError(
            "A NERD experiment already exists at %s; refusing to overwrite it." % project_file)
    # Read the settings before writing anything, so a broken user config or
    # lab stops here instead of leaving half an experiment.
    settings = Settings.load(environ=environ)
    owner = settings.user.netid or _os_user()
    project_uuid = new_id("experiment")
    target.mkdir(parents=True, exist_ok=True)
    atomic_write_text(project_file, render_project_toml(
        project_name, output=output_dir, owner=owner, project_uuid=project_uuid))
    project_cfg = load_project(project_file)
    project_cfg.output_dir.mkdir(parents=True, exist_ok=True)
    agents_file = target / "AGENTS.md"
    if not agents_file.exists():
        from nerd.specs.agents import render_agents_md

        agents_file.write_text(render_agents_md(project=True), encoding="utf-8")
    open_store(project_cfg.inputs_store, "inputs", create=True, owner=owner, project_uuid=project_uuid).close()
    payload = {
        "schema_version": "2.0", "status": "initialized",
        "name": project_cfg.name, "experiment_root": str(project_cfg.root),
        "inputs_store": str(project_cfg.inputs_store), "results_dir": str(project_cfg.results_dir),
        "output_directory": str(project_cfg.output_dir),
        "owner": owner, "owner_source": "user" if settings.user.netid else "os",
        "experiment_id": project_uuid,
        "next_command": "nerd create samples SHEET.csv",
    }
    try:
        remember_project(project_cfg.root, name=project_cfg.name, project_uuid=project_uuid,
                         environ=environ)
    except OSError as exc:  # the experiment is made; the recent list is a convenience
        payload["warnings"] = ["Could not record the experiment in %s: %s"
                               % (settings.user.path, exc)]
    return payload


def project_summary(project: Any) -> Dict[str, Any]:
    settings = getattr(project, "settings", None)
    return {
        "name": project.name, "owner": project.owner, "experiment_id": project.project_uuid,
        "root": str(project.root), "inputs_store": str(project.inputs_store),
        "inputs_store_exists": Path(project.inputs_store).is_file(),
        "results_files": sorted(str(path) for path in Path(project.results_dir).glob("*.sqlite")),
        "output_directory": str(project.output_dir),
        "default_executor": project.default_executor,
        "executors": sorted(project.executors),
        "lab": _lab_summary(settings.lab if settings else None),
        "lab_warning": settings.lab_warning if settings else None,
    }


def project_open(path: Path, *, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Check an experiment loads (and is not a 0.2 project), list it first in recent experiments, and summarize it."""
    from nerd.project import load_project
    from nerd.store.connect import refuse_legacy_project

    project = load_project(Path(path))
    refuse_legacy_project(project.root, getattr(project, "database", None))
    remember_project(project.root, name=project.name, project_uuid=project.project_uuid,
                     environ=environ)
    return dict({"schema_version": "1.0", "status": "opened"}, **project_summary(project))


def project_list(*, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    config = load_user_config(environ=environ)
    from nerd.project import PROJECT_FILE

    experiments = []
    for item in config.recent_projects:
        entry = item.to_dict()
        entry["exists"] = (Path(item.path) / PROJECT_FILE).is_file()
        experiments.append(entry)
    return {"schema_version": "1.0", "user_config": str(config.path), "experiments": experiments}


# ------------------------------------------------------------------ where / executors

def settings_for(project: Any = None, *, flags: Optional[Mapping[str, Any]] = None,
                 environ: Optional[Mapping[str, str]] = None) -> Settings:
    layer = getattr(getattr(project, "settings", None), "project_layer", None)
    return Settings.load(project=layer, flags=flags, environ=environ)


def config_where(key: str, *, project: Any = None, flags: Optional[Mapping[str, Any]] = None,
                 environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The resolved value of one dotted key, its source, and what it overrode."""
    settings = settings_for(project, flags=flags, environ=environ)
    setting: Setting = settings.where(key)
    payload = dict({"schema_version": "1.0"}, **setting.to_dict())
    payload["lab_warning"] = settings.lab_warning
    parts = key.split(".")
    if parts[0] == "executors" and len(parts) >= 3 and setting.has_placeholder:
        resolved = settings.executor(parts[1])
        payload["user"] = resolved.user.to_dict() if resolved.user else None
        if resolved.user_error is not None:
            payload["user_error"] = str(resolved.user_error)
    return payload


def executor_show(name: str, *, project: Any = None,
                  environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    settings = settings_for(project, environ=environ)
    payload = settings.executor(name).to_dict()
    payload["user_only_executors"] = settings.user_only_executors()
    payload["lab_warning"] = settings.lab_warning
    return payload


def known_executors(project: Any = None, *,
                    environ: Optional[Mapping[str, str]] = None) -> Iterable[str]:
    return settings_for(project, environ=environ).executor_names()
