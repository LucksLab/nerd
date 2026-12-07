"""What ``nerd executor add|list|test|remove`` do, and who still needs to set one up.

An executor's fields split by owner (:mod:`nerd.settings.schema`):

* **shared** fields (type, preset, partition, the module preamble) describe
  the cluster and the lab's allocation. ``executor add`` writes them to the
  experiment's ``.nerd/experiment.toml`` or the lab's ``lab.toml`` (``--scope``);
* **personal** fields (your SSH alias, NetID, ``/scratch`` folders, and an
  account or resources of your own) describe you on this computer. They go
  to your user config, where they beat the experiment's values and stay out of
  the cache hash.

``account`` and ``resources`` may be either: they are shared when ``add``
defines a new executor, and personal when the executor already exists (your
own allocation, in a labmate's experiment).

Every function takes plain arguments, never prompts, and returns a
JSON-ready dict or a dataclass with ``to_dict``. The terminal wizard
(:mod:`nerd.settings.wizard`) and, later, the web UI call these same
functions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from nerd.settings.errors import LabWriteNotConfirmed, SettingsError
from nerd.settings.presets import PRESETS, preset as packaged_preset
from nerd.settings.resolve import Settings, _TYPE_ALIASES, fill
from nerd.settings.schema import LAB_EXECUTOR_FIELDS, USER_EXECUTOR_FIELDS, check_executor_table
from nerd.settings.tomlio import read_toml, replace_table
from nerd.settings.user import load_user_config, save_user_config, validate_netid

SCOPES = ("experiment", "lab")
REMOVE_SCOPES = ("experiment", "lab", "user")
#: Starting values offered for a new cluster executor (Quest's guide values).
DEFAULT_RESOURCES = {"cpus": 8, "memory": "32G", "time": "04:00:00"}
RESOURCE_ANSWERS = ("cpus", "memory", "time")


def executor_type(value: Any) -> Optional[str]:
    """``local``, ``slurm`` or ``ssh_slurm`` for any accepted spelling (None when unknown)."""
    return _TYPE_ALIASES.get(str(value).lower()) if value not in (None, "") else None


def default_scope(project: Any, settings: Settings) -> Optional[str]:
    """Where shared fields go when ``--scope`` is not given: the experiment, else the joined lab."""
    if project is not None:
        return "experiment"
    if settings.lab is not None:
        return "lab"
    return None


def scope_file(scope: str, *, project: Any, settings: Settings) -> Path:
    """The file a scope writes: ``.nerd/experiment.toml`` or ``lab.toml``."""
    if scope == "experiment":
        if project is None:
            raise SettingsError("--scope experiment needs an experiment, and none was found here.",
                                hint="Run inside an experiment, pass --experiment PATH, or use --scope lab.")
        return Path(project.source_path)
    if scope == "lab":
        if settings.lab is None:
            raise SettingsError("--scope lab needs a lab, and none is joined on this computer.",
                                hint="Run `nerd lab join PATH`, or use --scope experiment.")
        return Path(settings.lab.path)
    raise SettingsError("Unknown scope %r." % scope, hint="Use --scope experiment or --scope lab.")


def _first(flat: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if flat.get(key) not in (None, ""):
            return flat[key]
    return None


def _flatten(table: Mapping[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for key, value in table.items():
        if key in ("resources", "env") and isinstance(value, Mapping):
            for sub, item in value.items():
                flat["%s.%s" % (key, sub)] = item
        else:
            flat[str(key)] = value
    return flat


def _netid_for(settings: Settings, name: str, given: Optional[str] = None) -> Optional[str]:
    return given or settings.user.executor_netid(name) or settings.user.netid


def current_fields(settings: Settings, name: str, *, preset: Optional[str] = None,
                   netid: Optional[str] = None) -> Dict[str, Any]:
    """An executor's resolved fields, flat (``resources.cpus``) with ``{user}`` filled.

    For an executor no layer defines yet, the named preset's fields.
    """
    user = _netid_for(settings, name, netid)
    if name in settings.executor_names():
        resolved = settings.executor(name)
        if user:
            return {key: fill(setting.value, user) for key, setting in resolved.fields.items()}
        return {key: setting.effective for key, setting in resolved.fields.items()}
    if not preset:
        return {}
    flat = _flatten(packaged_preset(preset, "--preset"))
    flat["preset"] = preset
    return fill(flat, user) if user else flat


# ------------------------------------------------------------------ add

@dataclass
class ExecutorAnswers:
    """Everything ``executor add`` can be told, by flags or by the wizard (None: not given)."""

    preset: Optional[str] = None
    type: Optional[str] = None
    ssh_host: Optional[str] = None
    netid: Optional[str] = None
    account: Optional[str] = None
    partition: Optional[str] = None
    module: Optional[str] = None
    cpus: Optional[int] = None
    memory: Optional[str] = None
    time: Optional[str] = None
    remote_base_dir: Optional[str] = None
    container_cache_dir: Optional[str] = None
    #: A prepared ShapeMapper image on the cluster (shared); "" means pull one.
    container_sif: Optional[str] = None


@dataclass
class ExecutorPlan:
    """What ``executor add`` will write, before it writes anything."""

    name: str
    #: experiment or lab, for ``shared`` (None when nothing shared is written).
    scope: Optional[str]
    #: Fields merged into ``[executors.NAME]`` of the scope's file.
    shared: Dict[str, Any] = field(default_factory=dict)
    #: Fields merged into ``[executors.NAME]`` of your user config.
    personal: Dict[str, Any] = field(default_factory=dict)
    #: Set ``[experiment].default_executor`` to this executor.
    make_default: bool = False
    #: True when no layer defined the executor before.
    new: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _preamble_with(existing: Any, module: str) -> List[str]:
    """``existing`` with its ``module load`` line replaced (or one added first)."""
    from nerd.settings.remote import preamble_module

    lines = [existing] if isinstance(existing, str) else list(existing or [])
    wanted = "module load %s" % module
    replaced, done = [], False
    for line in lines:
        if not done and preamble_module([line]):
            replaced.append(wanted)
            done = True
        else:
            replaced.append(str(line))
    return replaced if done else [wanted] + replaced


def plan_executor(name: str, answers: ExecutorAnswers, *, settings: Settings, project: Any = None,
                  scope: Optional[str] = None, make_default: bool = False,
                  personal_only: bool = False) -> ExecutorPlan:
    """Sort the answers into shared and personal fields.

    Values equal to what nerd already resolves are left out, so the files
    hold only what differs. ``personal_only`` (setting yourself up in a
    labmate's experiment) never writes the experiment or the lab: an account or
    resources become yours, and shared-only answers are dropped with a note.
    """
    from nerd.settings.remote import preamble_module

    name = str(name).strip()
    if not name:
        raise SettingsError("Name the executor, e.g. `nerd executor add quest`.")
    if scope is not None and scope not in SCOPES:
        raise SettingsError("Unknown scope %r." % scope, hint="Use --scope experiment or --scope lab.")
    defined = name in settings.executor_names()
    preset_name = answers.preset
    if preset_name:
        packaged_preset(preset_name, "--preset")
    if answers.type and executor_type(answers.type) is None:
        raise SettingsError("Unknown executor type %r." % answers.type,
                            hint="Use --type local, slurm or ssh_slurm.")
    if not defined and not preset_name and not answers.type:
        if name in PRESETS:
            preset_name = name
        else:
            raise SettingsError("Executor %r is not defined yet, so nerd needs to know what kind it is."
                                % name, hint="Pass --preset quest, or --type local|slurm|ssh_slurm.")
    current = current_fields(settings, name, preset=None if defined else preset_name,
                             netid=answers.netid)
    if not defined and answers.type and not preset_name:
        current = {"type": answers.type}
    plan = ExecutorPlan(name=name, scope=None, make_default=make_default, new=not defined)
    shared, personal = plan.shared, plan.personal

    if not defined:
        if preset_name:
            shared["preset"] = preset_name
        # A type is written when there is no preset, or when it differs from the preset's.
        if answers.type and (not preset_name or executor_type(answers.type) != executor_type(
                packaged_preset(preset_name).get("type"))):
            shared["type"] = executor_type(answers.type)
    else:
        if preset_name and preset_name != current.get("preset"):
            shared["preset"] = preset_name
        if answers.type and executor_type(answers.type) != executor_type(current.get("type")):
            shared["type"] = executor_type(answers.type)
    if answers.partition and answers.partition != _first(current, "partition", "resources.partition"):
        shared["partition"] = answers.partition
    if answers.container_sif and answers.container_sif != current.get("container_sif"):
        shared["container_sif"] = answers.container_sif
    if answers.module and answers.module != preamble_module(current.get("preamble")):
        shared["preamble"] = _preamble_with(current.get("preamble"), answers.module)

    resources = {key: getattr(answers, key) for key in RESOURCE_ANSWERS
                 if getattr(answers, key) not in (None, "")
                 and getattr(answers, key) != current.get("resources.%s" % key)}
    account_differs = answers.account and answers.account != _first(
        current, "account", "resources.account")
    if not defined:
        if account_differs:
            shared["account"] = answers.account
        if resources:
            shared["resources"] = resources
    else:
        if account_differs:
            personal["account"] = answers.account
        if resources:
            personal["resources"] = resources

    if answers.ssh_host:
        from nerd.settings.sshconfig import validate_alias

        # Written even when it matches the preset: it records that this alias is yours.
        alias = validate_alias(answers.ssh_host)
        if alias != (settings.user.executors.get(name) or {}).get("host"):
            personal["host"] = alias
    if answers.netid:
        netid = validate_netid(answers.netid, "--netid")
        if netid != settings.user.netid:
            personal["netid"] = netid
    for key in ("remote_base_dir", "container_cache_dir"):
        given = getattr(answers, key)
        if given and given != current.get(key):
            personal[key] = given

    if personal_only:
        for key in ("account", "resources"):
            if key in shared:
                personal[key] = shared.pop(key)
        if shared:
            plan.notes.append("Not changed (they are shared by the experiment or lab): %s."
                              % ", ".join(sorted(shared)))
            shared.clear()
        if make_default:
            plan.notes.append("Not changed: the experiment's default executor is the owner's choice.")
            plan.make_default = False
    if shared:
        plan.scope = scope or default_scope(project, settings)
        if plan.scope is None:
            raise SettingsError(
                "Executor %r is not defined by an experiment or the lab, and there is neither here to "
                "define it in." % name,
                hint="Run inside an experiment, join a lab (`nerd lab join PATH`), or pass --scope.")
    if plan.make_default and project is None:
        raise SettingsError("--default sets the experiment's default executor, and no experiment was found.",
                            hint="Run inside an experiment, or pass --experiment PATH.")
    return plan


def _restore_on_failure(path: Path, original: Optional[str], check) -> None:
    """Run ``check()``; when it fails, put ``path`` back as it was and re-raise."""
    from nerd.settings.tomlio import atomic_write_text

    try:
        check()
    except Exception:
        if original is None:
            path.unlink(missing_ok=True)
        else:
            atomic_write_text(path, original)
        raise


def _read_text(path: Path) -> Optional[str]:
    return path.read_text(encoding="utf-8") if path.exists() else None


def _scope_header(scope: str) -> Optional[str]:
    if scope == "lab":
        from nerd.settings.lab import _HEADER

        return _HEADER
    return None


def write_shared_table(name: str, fields: Mapping[str, Any], *, scope: str, project: Any,
                       settings: Settings, confirmed: bool = False,
                       remove: bool = False) -> Dict[str, Any]:
    """Merge ``fields`` into ``[executors.NAME]`` of the scope's file (or remove the table).

    Writing ``lab.toml`` needs ``confirmed``: it is shared by the whole lab.
    The file is checked after the write and restored if it no longer loads.
    """
    path = scope_file(scope, project=project, settings=settings)
    if scope == "lab" and not confirmed:
        raise LabWriteNotConfirmed("This changes the shared lab file %s." % path)
    allowed = LAB_EXECUTOR_FIELDS
    where = "%s [executors.%s]" % (path, name)
    elsewhere = {"netid": "is personal; nerd keeps it in your user config."}
    if fields:
        check_executor_table(fields, allowed, where, elsewhere=elsewhere)
    data = read_toml(path, "%s file" % scope) if path.exists() else {}
    raw = (data.get("executors") or {}).get(name)
    existing = {"type": raw} if isinstance(raw, str) else dict(raw or {})
    if remove:
        merged = None
    else:
        merged = dict(existing)
        for key, value in fields.items():
            if key in ("resources", "env") and isinstance(value, Mapping):
                merged[key] = {**dict(merged.get(key) or {}), **dict(value)}
            else:
                merged[key] = value
    original = _read_text(path)
    kept = replace_table(path, ["executors", name], merged, header=_scope_header(scope))
    _restore_on_failure(path, original, lambda: _check_file(scope, path))
    return {"file": str(path), "scope": scope, "table": merged, "previous": existing or None,
            "comments_kept": kept}


def _check_file(scope: str, path: Path) -> None:
    if scope == "lab":
        from nerd.settings.lab import load_lab

        load_lab(path)
    else:
        from nerd.project import load_project

        load_project(path)


def set_default_executor(name: Optional[str], *, project: Any) -> Dict[str, Any]:
    """Write ``[experiment].default_executor`` (None removes it)."""
    path = Path(project.source_path)
    data = read_toml(path, "experiment file")
    table = dict(data.get("experiment") or {})
    previous = table.get("default_executor")
    if name is None:
        table.pop("default_executor", None)
    else:
        table["default_executor"] = name
    original = _read_text(path)
    replace_table(path, ["experiment"], table)
    _restore_on_failure(path, original, lambda: _check_file("experiment", path))
    return {"file": str(path), "default_executor": name, "previous": previous}


def save_personal_fields(name: str, fields: Mapping[str, Any], *,
                         environ: Optional[Mapping[str, str]] = None,
                         remove: bool = False) -> Dict[str, Any]:
    """Merge ``fields`` into ``[executors.NAME]`` of the user config (or remove the entry)."""
    config = load_user_config(environ=environ)
    previous = dict(config.executors.get(name) or {})
    if remove:
        config.executors.pop(name, None)
    else:
        table = dict(previous)
        for key, value in fields.items():
            if key == "resources" and isinstance(value, Mapping):
                table["resources"] = {**dict(table.get("resources") or {}), **dict(value)}
            else:
                table[key] = value
        where = "%s [executors.%s]" % (config.path, name)
        checked = check_executor_table(table, USER_EXECUTOR_FIELDS, where)
        if "netid" in checked:
            checked["netid"] = validate_netid(checked["netid"], "%s.netid" % where)
        config.executors[name] = checked
    save_user_config(config)
    return {"file": str(config.path), "table": config.executors.get(name), "previous": previous or None}


def save_executor(plan: ExecutorPlan, *, project: Any = None, settings: Settings,
                  environ: Optional[Mapping[str, str]] = None,
                  confirmed: bool = False) -> Dict[str, Any]:
    """Write a plan: shared fields to its scope's file, personal ones to the user config.

    Nothing is written when the lab file needs a confirmation that was not
    given.
    """
    if plan.shared and plan.scope == "lab" and not confirmed:
        raise LabWriteNotConfirmed(
            "Adding executor %r writes the shared lab file %s." % (
                plan.name, settings.lab.path if settings.lab else "lab.toml"))
    payload: Dict[str, Any] = {
        "schema_version": "1.0", "status": "saved", "name": plan.name, "new": plan.new,
        "scope": plan.scope, "shared": plan.shared or None, "personal": plan.personal or None,
        "shared_file": None, "user_config": None, "default_executor": None,
        "notes": list(plan.notes), "warnings": [],
    }
    if plan.shared:
        written = write_shared_table(plan.name, plan.shared, scope=plan.scope, project=project,
                                     settings=settings, confirmed=confirmed)
        payload["shared_file"] = written["file"]
        if not written["comments_kept"]:
            payload["warnings"].append("Comments in %s were not kept." % written["file"])
    if plan.make_default:
        payload["default_executor"] = set_default_executor(plan.name, project=project)
    if plan.personal:
        payload["user_config"] = save_personal_fields(plan.name, plan.personal,
                                                      environ=environ)["file"]
    if not (plan.shared or plan.personal or plan.make_default):
        payload["status"] = "unchanged"
    payload["next_command"] = "nerd executor test %s" % plan.name
    return payload


# ------------------------------------------------------------------ list / remove

def executor_list(settings: Settings, *, project: Any = None) -> Dict[str, Any]:
    """Every executor the experiment or the lab defines, each field with its source."""
    executors = []
    for name in settings.executor_names():
        try:
            executors.append(settings.executor(name).to_dict())
        except SettingsError as exc:
            executors.append({"name": name, "error": str(exc), "hint": exc.hint})
    return {
        "schema_version": "1.0", "executors": executors,
        "default_executor": getattr(project, "default_executor", None),
        "user_only_executors": settings.user_only_executors(),
        "lab_warning": settings.lab_warning,
    }


def executor_remove(name: str, *, scope: str, project: Any = None, settings: Settings,
                    environ: Optional[Mapping[str, str]] = None,
                    confirmed: bool = False) -> Dict[str, Any]:
    """Remove ``[executors.NAME]`` from the experiment, the lab or your user config.

    When the experiment's default executor would no longer exist, the default
    goes back to ``local``.
    """
    if scope not in REMOVE_SCOPES:
        raise SettingsError("Unknown scope %r." % scope, hint="Use --scope experiment, lab or user.")
    payload: Dict[str, Any] = {"schema_version": "1.0", "status": "removed", "name": name,
                               "scope": scope, "file": None, "removed": None, "notes": []}
    if scope == "user":
        if name not in settings.user.executors:
            raise SettingsError("Your user config has no [executors.%s]." % name,
                                hint=_where_defined(settings, name))
        result = save_personal_fields(name, {}, environ=environ, remove=True)
        payload.update(file=result["file"], removed=result["previous"])
        return payload
    path = scope_file(scope, project=project, settings=settings)
    data = read_toml(path, "%s file" % scope)
    if name not in (data.get("executors") or {}):
        raise SettingsError("%s has no [executors.%s]." % (path, name),
                            hint=_where_defined(settings, name))
    if scope == "lab" and not confirmed:
        raise LabWriteNotConfirmed("Removing executor %r changes the shared lab file %s." % (name, path))
    if scope == "experiment" and getattr(project, "default_executor", None) == name:
        lab_defines = settings.lab is not None and name in (settings.lab.executors or {})
        if not lab_defines:
            payload["notes"].append("The experiment's default executor was %s; it is now local." % name)
            # Change the default first, so the experiment loads after the removal.
            set_default_executor("local", project=project)
    result = write_shared_table(name, {}, scope=scope, project=project, settings=settings,
                                confirmed=confirmed, remove=True)
    payload.update(file=result["file"], removed=result["previous"])
    return payload


def _where_defined(settings: Settings, name: str) -> str:
    layers = []
    for layer in (settings.project_layer, settings.lab_layer):
        if name in (layer.data.get("executors") or {}):
            layers.append("%s (%s)" % (layer.source, layer.origin))
    if name in settings.user.executors:
        layers.append("user (%s)" % settings.user.path)
    if not layers:
        return "No layer defines an executor named %r; `nerd executor list` shows them." % name
    return "It is set in: %s." % ", ".join(layers)


# ------------------------------------------------------------------ first use

def label_for(name: str, fields: Mapping[str, Any]) -> str:
    """"Quest" for an executor that uses the quest preset or reaches Quest, else its name."""
    from nerd.settings.sshconfig import QUEST_LOGIN

    host = str(fields.get("host") or "")
    if fields.get("preset") == "quest" or QUEST_LOGIN in host or name.lower() == "quest":
        return "Quest"
    return name


def missing_personal_fields(name: str, *, settings: Settings,
                            ssh_config: Optional[Path] = None) -> Dict[str, Any]:
    """Which of your personal fields an executor still needs before you can use it.

    For an ``ssh_slurm`` executor:

    * ``host``: no SSH alias is set, or the alias the experiment or lab names
      is not a Host in your ``~/.ssh/config``;
    * ``netid``: a field uses ``{user}`` and nerd cannot tell your NetID;
    * ``remote_base_dir``: no layer sets one;
    * ``account``: no layer sets a Slurm account.

    Other executor types need nothing personal. Use it on first use in a
    labmate's experiment: when ``needs_setup`` is True, ask ``question`` and
    run the Quest branch with ``personal_only=True``.
    """
    from nerd.settings.sshconfig import all_aliases, read_host_entries

    resolved = settings.executor(name)
    fields = {key: setting.effective for key, setting in resolved.fields.items()}
    kind = executor_type(fields.get("type", name))
    payload: Dict[str, Any] = {
        "schema_version": "1.0", "executor": name, "type": kind,
        "configured": name in settings.user.executors, "missing": [], "reasons": {},
        "needs_setup": False, "label": label_for(name, fields), "question": None,
    }
    if kind != "ssh_slurm":
        return payload
    missing, reasons = payload["missing"], payload["reasons"]
    host = resolved.fields.get("host")
    if host is None:
        missing.append("host")
        reasons["host"] = "No SSH alias is set for %s." % name
    elif host.source not in ("user", "env", "flag"):
        aliases = all_aliases(read_host_entries(ssh_config))
        if str(host.value) not in aliases:
            missing.append("host")
            reasons["host"] = ("The %s names the SSH alias %r, and your ~/.ssh/config has no "
                               "Host %s." % (host.source, host.value, host.value))
    if resolved.user_error is not None:
        missing.append("netid")
        reasons["netid"] = str(resolved.user_error)
    if "remote_base_dir" not in fields:
        missing.append("remote_base_dir")
        reasons["remote_base_dir"] = "No remote folder for task work is set."
    if not _first(fields, "account", "resources.account"):
        missing.append("account")
        reasons["account"] = "No Slurm account (allocation) is set."
    payload["needs_setup"] = bool(missing)
    if missing:
        label = payload["label"]
        payload["question"] = "This experiment runs jobs on %s. Set up your %s login?" % (label, label)
    return payload


# ------------------------------------------------------------------ test

def executor_profile_for(name: str, settings: Settings):
    """The ExecutorProfile nerd would use for ``name`` (``{user}`` filled, env alias applied)."""
    from nerd.scheduler.profiles import load_executor_profile

    if name not in settings.executor_names():
        settings.executor(name)  # raises the "not defined" error with its hint
    return load_executor_profile({"executors": settings.merged_executors()}, name)


def executor_test(name: str, *, settings: Settings, offline: bool = False,
                  runner_factory: Any = None) -> Any:
    """Check an executor is usable: SSH, Slurm, remote folders, container runtime and cache.

    Returns a :class:`nerd.doctor.DoctorReport` (exit 0 ok, 3 warnings, 1
    failures). Nothing is created on the cluster.
    """
    from nerd import doctor
    from nerd.settings.remote import check_dirs, default_runner_factory

    factory = runner_factory or default_runner_factory()
    report = doctor.DoctorReport()
    try:
        profile = executor_profile_for(name, settings)
    except (SettingsError, ValueError) as exc:
        report.add("executor", name, doctor.FAIL, str(exc), getattr(exc, "hint", None))
        return report
    ssh_cache: Dict[str, Any] = {}
    doctor.check_executor(report, profile, offline=offline, runner_factory=factory,
                          ssh_cache=ssh_cache)
    label = "%s (%s)" % (profile.name, profile.executor_type)
    if profile.executor_type == "local":
        return report
    if profile.executor_type == "ssh_slurm":
        if offline:
            report.add("folders", label, doctor.SKIP, "remote folder checks skipped (--offline)")
            report.add("containers", label, doctor.SKIP, "container checks skipped (--offline)")
            return report
        if not ssh_cache or not all(ok for ok, _ in ssh_cache.values()):
            report.add("folders", label, doctor.SKIP, "not checked: nerd cannot connect")
            return report
    runner = factory(profile)
    folders = {}
    if profile.options.get("remote_base_dir"):
        folders["remote_base_dir"] = str(profile.options["remote_base_dir"])
    cache = _cache_dir(profile)
    if cache:
        folders["container_cache_dir"] = cache
    if profile.executor_type == "ssh_slurm" and "remote_base_dir" not in folders:
        report.add("folders", "remote_base_dir", doctor.FAIL, "no remote_base_dir is set",
                   "Run `nerd executor add %s` to set your folders." % name)
    for key, result in check_dirs(runner, folders).items():
        if result["ok"]:
            report.add("folders", key, doctor.OK, "%s exists and is writable" % result["folder"])
        else:
            report.add("folders", key, doctor.FAIL, "%s is missing or not writable" % result["folder"],
                       "Create it: ssh %s 'mkdir -p %s' (or run `nerd executor add %s`)."
                       % (profile.options.get("host") or "HOST", result["folder"], name))
    _check_containers(report, profile, runner, cache, name)
    return report


def _cache_dir(profile: Any) -> Optional[str]:
    from nerd.containers import ContainerError, _cache_dir as container_cache_dir

    try:
        return container_cache_dir(profile, {})
    except ContainerError:
        return None


def _check_containers(report: Any, profile: Any, runner: Any, cache: Optional[str], name: str) -> None:
    import shlex

    from nerd import doctor
    from nerd.containers import ContainerError, _cache_path, shapemapper_container_spec

    runtimes = ([str(profile.options["container_runtime"])] if profile.options.get("container_runtime")
                else ["apptainer", "singularity"])
    found = None
    for runtime in runtimes:
        result = runner.run("command -v %s >/dev/null 2>&1 && %s --version" % (
            shlex.quote(runtime), shlex.quote(runtime)), timeout=60)
        if result.returncode == 0:
            found = (runtime, (result.stdout or result.stderr or "").strip().splitlines()[:1])
            break
    if found is None:
        report.add("containers", "runtime", doctor.FAIL,
                   "%s not found after the preamble" % " or ".join(runtimes),
                   "Set the module in the preamble (`nerd executor add %s --module NAME`)." % name)
    else:
        version = found[1][0] if found[1] else found[0]
        report.add("containers", "runtime", doctor.OK, version)
    sif = profile.options.get("container_sif")
    if sif:
        result = runner.run("test -r %s" % shlex.quote(str(sif)), timeout=60)
        report.add("containers", "image", doctor.OK if result.returncode == 0 else doctor.FAIL,
                   "%s %s" % (sif, "is readable" if result.returncode == 0 else "is not readable"))
        return
    if not cache:
        return
    try:
        target = _cache_path(shapemapper_container_spec({}), cache)
    except ContainerError:
        return
    result = runner.run("test -f %s" % shlex.quote(target), timeout=60)
    if result.returncode == 0:
        report.add("containers", "image", doctor.OK, "the ShapeMapper image is prepared (%s)" % target)
    else:
        report.add("containers", "image", doctor.WARN, "the ShapeMapper image is not prepared yet",
                   "Run `nerd image prepare shapemapper CONFIG --profile %s` once (a large download)."
                   % name)


def plain_summary(report: Any) -> List[str]:
    """A few plain sentences from a doctor report, for the end of ``nerd setup``."""
    from nerd import doctor

    lines: List[str] = []
    by_section: Dict[str, List[Any]] = {}
    for check in report.checks:
        by_section.setdefault(check.section, []).append(check)
    for check in by_section.get("settings", []):
        if check.name == "user config":
            lines.append("You: %s" % (check.message if check.status == doctor.OK else
                                      "not set up (%s)" % check.message))
        elif check.name == "lab":
            lines.append("Lab: %s" % (check.message if check.status != doctor.SKIP else "none joined"))
    for section, words in (("executors", "Jobs"), ("folders", "Folders"), ("containers", "Containers")):
        checks = by_section.get(section, [])
        if not checks:
            continue
        bad = [c for c in checks if c.status in (doctor.FAIL, doctor.WARN)]
        if not bad:
            skipped = all(c.status == doctor.SKIP for c in checks)
            lines.append("%s: %s" % (words, "not checked" if skipped else "; ".join(
                c.message for c in checks if c.status == doctor.OK)))
        else:
            for check in bad:
                lines.append("%s: %s%s" % (words, check.message,
                                           " (hint: %s)" % check.hint if check.hint else ""))
    return lines
