"""What the web UI does instead of asking you to type a command.

Each function is the CLI command's own service, called with the values the
page collected, so a button and its command write the same files:

* :func:`open_experiment`: ``nerd experiment open PATH``
* :func:`import_sheet`: ``nerd create samples SHEET``
* :func:`save_setting`: ``nerd defaults set STEP KEY=VALUE`` (step defaults) and
  ``nerd executor add NAME --...`` (an executor's fields)
* :func:`save_identity`: ``nerd setup --name NAME --netid NETID``
* :func:`join_lab`: ``nerd lab join PATH``
* :func:`executor_setup_status`: whether the lab defines an executor yet
* :func:`save_executor_login`: ``nerd executor add NAME --ssh-host ALIAS --netid NETID``
  (plus ``--scope lab --account --partition`` when the lab does not define it yet)
* :func:`add_registry_entry`: ``nerd lab add KIND ...``
* :func:`ssh_aliases`: the Host aliases in ``~/.ssh/config``

A change to the shared ``lab.toml`` needs ``confirm_lab``, as the CLI needs
``--yes``: without it the call raises :class:`LabWriteNotConfirmed` and
writes nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from nerd.errors import NerdUserError

#: Executor fields kept in your user config, never in experiment.toml or lab.toml.
PERSONAL_EXECUTOR_FIELDS = ("host", "netid", "remote_base_dir", "container_cache_dir")


def _project(root: Optional[Path]) -> Any:
    if root is None:
        return None
    from nerd.project import load_project

    return load_project(Path(root))


def open_experiment(path: str, *, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Open an experiment folder (list it first on Home) and return Home's item for it."""
    from nerd.services import who
    from nerd.settings.services import project_open

    if not str(path).strip():
        raise NerdUserError("Name the experiment's folder.")
    opened = project_open(Path(str(path).strip()).expanduser(), environ=environ)
    entry = {"experiment_id": opened["experiment_id"], "name": opened["name"], "opened_at": who._utc_now()}
    return who._summary(Path(opened["root"]), entry=entry, me_id=who._me_id(environ))


def import_sheet(root: Path, sheet: str, *, person: Optional[str] = None,
                 label: Optional[str] = None) -> Dict[str, Any]:
    """Import a sample sheet or create config, all or nothing (the owner only).

    Planned first: any error is returned and nothing is written. Returns
    ``ok``, ``status``, ``task_id``, ``counts``, ``errors`` and ``warnings``
    (each issue with a ``line`` to show), as the draft's import does.
    """
    from nerd.inputs.issues import added_counts
    from nerd.project import load_project
    from nerd.services.draft import _import_issues, _imported, require_owner
    from nerd.services.inputs import prepare_samples, run_create

    source = Path(str(sheet).strip()).expanduser()
    if not source.is_file():
        raise NerdUserError("No file at %s." % source, hint="Choose a sample sheet (CSV/TSV) or a create config (YAML).")
    cfg = load_project(Path(root))
    require_owner(cfg, person)
    request = prepare_samples(source, label=label or None, project=cfg.root)
    planned = run_create(request, project=cfg.root, person=person, dry_run=True)
    issues = _import_issues(planned.plan or {})
    errors = [item for item in issues if item["severity"] == "error"]
    warnings = [item for item in issues if item["severity"] != "error"]
    if errors:
        return _imported(False, "invalid", errors=errors, warnings=warnings)
    outcome = run_create(request, project=cfg.root, person=person)
    metrics = (getattr(outcome.summary, "metrics", None) or {}) if outcome.summary is not None else {}
    report = metrics.get("inputs") or {}
    issues = _import_issues({"inputs": report, "derived_samples": metrics.get("derived_samples")})
    errors = [item for item in issues if item["severity"] == "error"]
    warnings = [item for item in issues if item["severity"] != "error"]
    ok = outcome.status in ("completed", "completed_with_warnings", "cached")
    if not ok and not errors:
        errors = [{"source": "import", "severity": "error", "code": "failed", "rows": [], "column": None,
                   "line": getattr(outcome.summary, "message", None) or "The create task failed.", "hint": None}]
    return _imported(ok, outcome.status, task_id=outcome.task_id,
                     counts=added_counts(report.get("counts") or {}) if ok else {},
                     errors=errors, warnings=warnings)


def _nested(key: str, value: Any) -> Dict[str, Any]:
    parts = key.split(".")
    out: Dict[str, Any] = {parts[-1]: value}
    for part in reversed(parts[:-1]):
        out = {part: out}
    return out


def save_setting(section: str, key: str, value: str, *, root: Optional[Path] = None,
                 confirm_lab: bool = False, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Save one value from the Settings page.

    ``section`` is the page's: ``STEP defaults`` writes ``[defaults.STEP]``
    (an empty value removes the key); ``executor NAME`` writes the field to
    your user config when it is personal (host, netid, your folders) and to
    ``[executors.NAME]`` otherwise. Shared values go to the experiment when
    ``root`` names one, else to the lab. Values are read as the CLI reads
    ``KEY=VALUE`` (TOML syntax, else text).
    """
    from nerd.settings.errors import SettingsError
    from nerd.settings.services import settings_for
    from nerd.settings.step_defaults import STEPS, parse_assignments, save_defaults

    project = _project(root)
    settings = settings_for(project, environ=environ)
    scope = "experiment" if project is not None else "lab"
    key = str(key).strip()
    raw = str(value).strip()
    if section.endswith(" defaults"):
        step = section[: -len(" defaults")]
        if step not in STEPS:
            raise SettingsError("Unknown step %r." % step)
        changes = {key: None} if raw == "" else parse_assignments(["%s=%s" % (key, raw)])
        return save_defaults(step, changes, scope=scope, project=project, settings=settings,
                             confirmed=confirm_lab)
    if section.startswith("executor "):
        from nerd.settings.executors import save_personal_fields, write_shared_table

        name = section[len("executor "):].strip()
        parsed = parse_assignments(["%s=%s" % (key, raw)])[key]
        fields = _nested(key, parsed)
        if key.split(".")[0] in PERSONAL_EXECUTOR_FIELDS:
            written = save_personal_fields(name, fields, environ=environ)
            return {"status": "saved", "scope": "user", "file": written["file"]}
        written = write_shared_table(name, fields, scope=scope, project=project, settings=settings,
                                     confirmed=confirm_lab)
        return {"status": "saved", "scope": scope, "file": written["file"]}
    raise SettingsError("The Settings page has no section %r." % section)


def save_identity(name: str, netid: str, *, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """``nerd setup --name NAME --netid NETID``."""
    from nerd.settings.services import setup_user

    return setup_user(name=name, netid=netid, environ=environ)


def join_lab(path: str, *, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """``nerd lab join PATH``."""
    from nerd.settings.services import lab_join

    return lab_join(Path(str(path).strip()).expanduser(), environ=environ)


def executor_setup_status(name: str = "quest", *,
                          environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """What the setup page needs to know about an executor before saving your login.

    ``defined`` is False when no lab (and no flag) defines it yet: saving
    then also adds its shared part to the joined lab's ``lab.toml``
    (``lab`` is None when no lab is joined, and then it can't be added).
    """
    from nerd.settings.executors import _first, current_fields
    from nerd.settings.lab import LUCKSLAB_SHAPEMAPPER_SIF
    from nerd.settings.services import settings_for

    settings = settings_for(None, environ=environ)
    defined = name in settings.executor_names()
    current = current_fields(settings, name) if defined else {}
    personal = settings.user.executors.get(name) or {}
    return {
        "name": name, "defined": defined,
        "lab": str(settings.lab.path) if settings.lab is not None else None,
        "account": _first(current, "account", "resources.account"),
        "partition": _first(current, "partition", "resources.partition"),
        "container_sif": current.get("container_sif"),
        "suggested_container_sif": LUCKSLAB_SHAPEMAPPER_SIF,
        "host": personal.get("host"),
    }


def save_executor_login(name: str, *, ssh_host: str, netid: Optional[str] = None,
                        account: Optional[str] = None, partition: Optional[str] = None,
                        container_sif: Optional[str] = None, confirm_lab: bool = False,
                        environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Your own fields for an executor (its SSH alias and NetID) go in your user config.

    When the lab already defines the executor, nothing else is written. When
    nothing defines it yet, your login alone would be ignored ("only an
    experiment or lab defines one"), so its shared part (the preset of the
    same name, e.g. ``quest``, ``account``, ``partition`` and the ShapeMapper
    image ``container_sif``, empty to pull one) is added to the
    joined lab's ``lab.toml``, as ``nerd executor add quest --scope lab``
    does; that needs ``confirm_lab``. With no lab joined, only your login is
    saved, with a note saying so.
    """
    from nerd.settings.executors import ExecutorAnswers, plan_executor, save_executor
    from nerd.settings.services import settings_for

    settings = settings_for(None, environ=environ)
    answers = ExecutorAnswers(ssh_host=ssh_host.strip() or None, netid=(netid or "").strip() or None)
    defined = name in settings.executor_names()
    if defined or settings.lab is None:
        plan = plan_executor(name, answers, settings=settings, personal_only=True)
        if not defined:
            plan.notes = ["No lab is joined, so nothing defines executor %r yet and your login is "
                          "not used. Join the lab (`nerd lab join PATH`), then save this again."
                          % name]
        return save_executor(plan, settings=settings, environ=environ)
    answers.account = (account or "").strip() or None
    answers.partition = (partition or "").strip() or None
    answers.container_sif = (container_sif or "").strip() or None
    plan = plan_executor(name, answers, settings=settings, scope="lab")
    if plan.shared and not confirm_lab:
        from nerd.settings.errors import LabWriteNotConfirmed

        shared = ", ".join("%s = %s" % (key, value) for key, value in sorted(plan.shared.items()))
        raise LabWriteNotConfirmed(
            "The lab does not define executor %r yet, so your login alone would not be used. "
            "Saving adds [executors.%s] (%s) to the shared lab file %s." % (
                name, name, shared, settings.lab.path),
            hint="Confirm to add it for everyone in the lab.")
    return save_executor(plan, settings=settings, environ=environ, confirmed=confirm_lab)


def add_registry_entry(kind: str, fields: Mapping[str, Any], *,
                       environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """``nerd lab add construct|buffer|additive|probe|seqrun``: ``{status, id, path}``."""
    from nerd.settings.services import lab_add

    allowed = {
        "construct": ("name", "disp_name", "sequence"), "buffer": ("name", "ph", "components"),
        "additive": ("name", "kind"), "probe": ("name",),
        "sequencing_run": ("run_name", "date", "sequencer", "run_manager"),
    }
    kind = str(kind).strip().lower().rstrip("s")
    kind = {"seqrun": "sequencing_run", "run": "sequencing_run"}.get(kind, kind)
    if kind not in allowed:
        raise NerdUserError("The registry takes a construct, buffer, additive, probe or sequencing run, not %r."
                            % kind)
    given = {key: value for key, value in fields.items() if key in allowed[kind] and value not in (None, "")}
    extra = sorted(set(fields) - set(allowed[kind]))
    if extra:
        raise NerdUserError("A %s has no field %s." % (kind, ", ".join(extra)))
    if kind == "buffer" and isinstance(given.get("components"), str):
        given["components"] = [part.strip() for part in given["components"].split(",") if part.strip()]
    result = lab_add(kind, environ=environ, **given)
    return {"status": result.status, "id": result.id, "path": str(result.path)}


def ssh_aliases() -> List[str]:
    """The Host aliases of ``~/.ssh/config`` (none when it is missing)."""
    from nerd.settings.sshconfig import all_aliases, read_host_entries

    try:
        return [alias for alias in all_aliases(read_host_entries()) if "*" not in alias and "?" not in alias]
    except OSError:
        return []


def found_lab_folder() -> Optional[str]:
    """The lab folder in your Dropbox that ``nerd setup`` offers (LucksLab/DataDrop/nerd_main), or None."""
    from nerd.settings.lab import find_lab_folder

    try:
        found = find_lab_folder()
    except Exception:
        return None
    return str(found) if found else None


def quest_ssh(netid: Optional[str] = None, *, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """What ``nerd setup`` knows about reaching Quest from ``~/.ssh/config``.

    ``reaching``: the aliases whose Host connects to Quest's login node;
    when there is none, ``suggested`` is the alias and Host block nerd would
    add (as ``nerd setup`` offers to), for ``netid``.
    """
    from nerd.settings.sshconfig import (QUEST_LOGIN, aliases_reaching, free_alias, quest_host_block,
                                         read_host_entries, ssh_config_path)

    path = ssh_config_path(environ)
    try:
        entries = read_host_entries(path)
    except OSError:
        entries = []
    reaching = aliases_reaching(QUEST_LOGIN, entries)
    out: Dict[str, Any] = {"config": str(path), "login": QUEST_LOGIN, "reaching": reaching, "suggested": None}
    if not reaching and netid:
        alias = free_alias(entries, "quest")
        out["suggested"] = {"alias": alias, "block": quest_host_block(netid, alias)}
    return out


def add_quest_ssh_host(netid: str, alias: Optional[str] = None, *,
                       environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Add the Quest ``Host`` block to ``~/.ssh/config`` (as ``nerd setup`` does after a yes); its alias."""
    from nerd.settings.sshconfig import (append_host_block, free_alias, quest_host_block, read_host_entries,
                                         ssh_config_path, validate_alias)
    from nerd.settings.user import validate_netid

    netid = validate_netid(netid)
    path = ssh_config_path(environ)
    try:
        entries = read_host_entries(path)
    except OSError:
        entries = []
    alias = validate_alias(alias) if alias else free_alias(entries, "quest")
    written = append_host_block(quest_host_block(netid, alias), path)
    return {"status": "saved", "alias": alias, "config": str(written),
            "message": "Added Host %s to %s. Log in once with `ssh %s` (password and Duo); nerd then "
                       "reuses that login for 15 minutes." % (alias, written, alias)}


def make_executor_folders(name: str = "quest", *, runner_factory: Any = None,
                          environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """``mkdir -p`` the executor's task and container folders on the cluster (``nerd setup`` offers this)."""
    from nerd.settings.errors import SettingsError
    from nerd.settings.executors import executor_profile_for
    from nerd.settings.remote import make_dirs
    from nerd.settings.services import settings_for

    settings = settings_for(None, environ=environ)
    profile = executor_profile_for(name, settings)
    alias = profile.options.get("host")
    if not alias:
        raise SettingsError("Executor %r has no SSH alias yet." % name, hint="Save your SSH alias first.")
    folders = [f for f in (profile.options.get("remote_base_dir"), profile.options.get("container_cache_dir")) if f]
    made = make_dirs(str(alias), folders, runner_factory=runner_factory)
    return {"status": "saved" if made["ok"] else "failed", **made}


def setup_checks(name: Optional[str] = "quest", *, runner_factory: Any = None,
                 environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The checks ``nerd setup`` ends with: you, the lab, then the executor (SSH, Slurm, folders, image)."""
    from nerd.settings.executors import plain_summary
    from nerd.settings.services import settings_for
    from nerd.settings.wizard import setup_checks as checks

    settings = settings_for(None, environ=environ)
    executor = name if name and name in settings.executor_names() else None
    report = checks(settings, executor, runner_factory=runner_factory)
    data = report.to_dict()
    return {"summary": plain_summary(report), "checks": data.get("checks", data), "executor": executor}


__all__ = ["found_lab_folder", "add_registry_entry", "add_quest_ssh_host", "make_executor_folders", "quest_ssh", "setup_checks", "executor_setup_status", "import_sheet", "join_lab", "open_experiment", "save_executor_login",
           "save_identity", "save_setting", "ssh_aliases"]
