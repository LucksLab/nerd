"""What the web UI does instead of asking you to type a command.

Each function is the CLI command's own service, called with the values the
page collected, so a button and its command write the same files:

* :func:`open_experiment`: ``nerd experiment open PATH``
* :func:`import_sheet`: ``nerd create samples SHEET``
* :func:`save_setting`: ``nerd defaults set STEP KEY=VALUE`` (step defaults) and
  ``nerd executor add NAME --...`` (an executor's fields)
* :func:`save_identity`: ``nerd setup --name NAME --netid NETID``
* :func:`join_lab`: ``nerd lab join PATH``
* :func:`save_executor_login`: ``nerd executor add NAME --ssh-host ALIAS --netid NETID``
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


def save_executor_login(name: str, *, ssh_host: str, netid: Optional[str] = None,
                        environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Your own fields for an executor (its SSH alias and NetID), in your user config only.

    An executor the lab or experiment does not define yet starts from the
    preset of the same name (``quest``), as ``nerd executor add quest`` does.
    """
    from nerd.settings.executors import ExecutorAnswers, plan_executor, save_executor
    from nerd.settings.services import settings_for

    settings = settings_for(None, environ=environ)
    answers = ExecutorAnswers(ssh_host=ssh_host.strip() or None, netid=(netid or "").strip() or None)
    plan = plan_executor(name, answers, settings=settings, personal_only=True)
    return save_executor(plan, settings=settings, environ=environ)


def add_registry_entry(kind: str, fields: Mapping[str, Any], *,
                       environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """``nerd lab add construct|buffer|additive|probe``: ``{status, id, path}``."""
    from nerd.settings.services import lab_add

    allowed = {
        "construct": ("name", "disp_name", "sequence"), "buffer": ("name", "ph", "components"),
        "additive": ("name", "kind"), "probe": ("name",),
    }
    kind = str(kind).strip().lower().rstrip("s")
    if kind not in allowed:
        raise NerdUserError("The registry takes a construct, buffer, additive or probe, not %r." % kind)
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


__all__ = ["add_registry_entry", "import_sheet", "join_lab", "open_experiment", "save_executor_login",
           "save_identity", "save_setting", "ssh_aliases"]
