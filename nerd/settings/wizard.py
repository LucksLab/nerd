"""The interactive flows: the setup wizard, the Quest branch, the defaults form.

These functions only ask questions (with :mod:`nerd.prompts`) and print
short explanations; every decision and every write is a service function
(:mod:`nerd.settings.services`, :mod:`~nerd.settings.executors`,
:mod:`~nerd.settings.step_defaults`, :mod:`~nerd.settings.remote`,
:mod:`~nerd.settings.sshconfig`). The web UI calls the same services with
its own screens.

Call them only when :func:`nerd.prompts.interactive` is True; the commands
check that and fall back to flags otherwise.

* :func:`setup_wizard`: ``nerd setup`` in a terminal;
* :func:`quest_branch`: SSH alias, connection test, allocation, module,
  ShapeMapper image and scratch folders, shared by ``nerd setup`` and ``nerd executor add``;
* :func:`executor_add_wizard`: ``nerd executor add`` in a terminal;
* :func:`offer_personal_setup`: "This experiment runs jobs on Quest. Set up
  your Quest login?" on first use in a labmate's experiment (not wired into
  ``nerd run`` yet);
* :func:`defaults_form`: ``nerd defaults edit``.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, Mapping, Optional

from nerd import prompts as p
from nerd.settings.errors import SettingsError
from nerd.settings.executors import (
    DEFAULT_RESOURCES, ExecutorAnswers, current_fields, executor_type, label_for,
    missing_personal_fields, plan_executor, save_executor,
)
from nerd.settings.resolve import Settings

_TIME = re.compile(r"^(\d+-)?\d{1,3}:\d{2}:\d{2}$")
_MEMORY = re.compile(r"^\d+(\.\d+)?\s*[KMGT]?B?$", re.I)


def _validate_time(value: str) -> None:
    if not _TIME.match(value.strip()):
        raise ValueError("Write the time limit as HH:MM:SS (or D-HH:MM:SS), e.g. 04:00:00.")


def _validate_memory(value: str) -> None:
    if not _MEMORY.match(value.strip()):
        raise ValueError("Write memory like 32G or 64000M.")


def _reload(project: Any, environ: Optional[Mapping[str, str]]) -> Settings:
    from nerd.settings.services import settings_for

    return settings_for(project, environ=environ)


# ------------------------------------------------------------------ SSH alias

def _choose_alias(name: str, netid: str, current: Mapping[str, Any], label: str,
                  ssh_config: Optional[Path]) -> str:
    from nerd.settings.sshconfig import (
        QUEST_LOGIN, aliases_reaching, all_aliases, append_host_block, free_alias,
        quest_host_block, read_host_entries, ssh_config_path, validate_alias,
    )

    path = Path(ssh_config) if ssh_config is not None else ssh_config_path()
    entries = read_host_entries(path)
    configured = current.get("host")
    other = object()
    if label == "Quest":
        reaching = aliases_reaching(QUEST_LOGIN, entries)
        if reaching:
            default = configured if configured in reaching else reaching[0]
            choices = [p.Choice(alias, alias, description="Host %s in %s" % (alias, p.tilde(path)))
                       for alias in reaching]
            choices.append(p.Choice("Another alias...", other))
            picked = p.select("SSH alias for Quest", choices, default=default)
            if picked is not other:
                return picked
            return p.text("SSH alias (a Host in %s)" % p.tilde(path), default=configured,
                          validate=validate_alias)
        alias = free_alias(entries, "quest")
        block = quest_host_block(netid, alias)
        p.note("No Host in %s reaches %s. nerd can add this one:" % (p.tilde(path), QUEST_LOGIN))
        p.say("")
        p.say("\n".join("    " + line for line in block.rstrip("\n").split("\n")))
        p.say("")
        p.note("It holds no password. You log in yourself, once; ControlMaster then reuses "
               "that login for 15 minutes, so nerd's own connections need no password.")
        if p.confirm("Add this block to %s?" % p.tilde(path), default=True):
            append_host_block(block, path)
            p.info("Added Host %s to %s." % (alias, p.tilde(path)))
            return alias
        p.info("Not added. Add a Host for %s to %s yourself (the block above works), then run "
               "`nerd executor test %s`." % (QUEST_LOGIN, p.tilde(path), name))
        return p.text("SSH alias to use", default=configured or alias, validate=validate_alias)
    names = all_aliases(entries)
    if names:
        choices = [p.Choice(alias, alias) for alias in names] + [p.Choice("Another alias...", other)]
        picked = p.select("SSH alias for %s (from %s)" % (label, p.tilde(path)), choices,
                          default=configured if configured in names else None)
        if picked is not other:
            return picked
    return p.text("SSH alias for %s (a Host in %s)" % (label, p.tilde(path)), default=configured,
                  validate=validate_alias)


def _test_connection(alias: str, runner_factory: Any) -> bool:
    from nerd.settings.remote import try_ssh

    while True:
        result = try_ssh(alias, runner_factory=runner_factory)
        p.info(result["message"])
        if result["ok"]:
            return True
        p.note(result["hint"])
        if not p.confirm("Try the connection again?", default=True):
            p.info("Skipped. Run `ssh %s` once, then `nerd executor test` to check." % alias)
            return False


# ------------------------------------------------------------------ Quest branch

def quest_branch(name: str = "quest", *, settings: Settings, project: Any = None,
                 scope: Optional[str] = None, answers: Optional[ExecutorAnswers] = None,
                 personal_only: bool = False, make_default: bool = False, yes: bool = False,
                 ssh_config: Optional[Path] = None, runner_factory: Any = None,
                 environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Ask for everything an SSH Slurm executor needs, then save it.

    Values already given in ``answers`` (from flags) are not asked again.
    Personal fields go to the user config; shared ones to ``scope`` (asked
    when both an experiment and a lab could hold them; the lab only after a
    yes). ``personal_only`` never writes the experiment or the lab.
    """
    from nerd.settings.executors import _first
    from nerd.settings.remote import make_dirs, preamble_module, singularity_modules
    from nerd.settings.resolve import fill, has_placeholder
    from nerd.settings.user import validate_netid

    answers = answers or ExecutorAnswers()
    defined = name in settings.executor_names()
    if not defined and not answers.preset and not answers.type:
        answers.preset = "quest"
    preset_name = None if defined else answers.preset
    netid = answers.netid or settings.user.executor_netid(name) or settings.user.netid
    current = current_fields(settings, name, preset=preset_name, netid=netid)
    label = label_for(name, current)

    p.section("%s login" % label)
    p.note("nerd sends long jobs to %s over SSH, as you, with your own ssh. It never asks "
           "for or stores your password." % label)
    if not netid:
        netid = p.text("Your NetID (your %s login)" % label, validate=validate_netid)
    answers.netid = netid
    current = current_fields(settings, name, preset=preset_name, netid=netid)

    if not answers.ssh_host:
        answers.ssh_host = _choose_alias(name, netid, current, label, ssh_config)
    alias = answers.ssh_host
    connected = _test_connection(alias, runner_factory)

    p.section("%s jobs" % label)
    shared_account = _first(current, "account", "resources.account")
    shared_partition = _first(current, "partition", "resources.partition")
    if answers.account is None and answers.partition is None:
        if shared_account and shared_partition:
            if p.confirm("Use the allocation account %s, partition %s?" % (
                    shared_account, shared_partition), default=True):
                pass
            else:
                answers.account = p.text("Your Slurm account (allocation)", default=shared_account)
                if not personal_only:
                    answers.partition = p.text("Slurm partition", default=shared_partition)
        else:
            answers.account = shared_account or p.text(
                "Slurm account (allocation, e.g. b1044)", default=shared_account)
            if not personal_only:
                answers.partition = shared_partition or p.text(
                    "Slurm partition (e.g. buyin)", default=shared_partition)
    for key, ask in (("cpus", "CPUs per job"), ("memory", "Memory per job (e.g. 32G)"),
                     ("time", "Time limit per job (HH:MM:SS)")):
        if getattr(answers, key) is not None:
            continue
        default = current.get("resources.%s" % key) or DEFAULT_RESOURCES[key]
        if key == "cpus":
            setattr(answers, key, p.integer(ask, default=int(default), minimum=1))
        else:
            setattr(answers, key, p.text(ask, default=default,
                                         validate=_validate_time if key == "time" else _validate_memory))

    preamble_owner = None
    if defined:
        resolved = settings.executor(name)
        preamble_owner = resolved.fields.get("preamble").source if "preamble" in resolved.fields else None
    asks_module = answers.module is None and not personal_only and preamble_owner in (None, "preset")
    sif_owner = None
    if defined:
        resolved = settings.executor(name)
        sif_owner = (resolved.fields["container_sif"].source
                     if "container_sif" in resolved.fields else None)
    asks_sif = answers.container_sif is None and not personal_only and sif_owner in (None, "preset")
    if asks_module or asks_sif:
        p.section("ShapeMapper on %s" % label)
    if asks_module:
        fallback = preamble_module(current.get("preamble"))
        if connected:
            found = singularity_modules(alias, fallback=fallback, runner_factory=runner_factory)
        else:
            found = {"modules": [fallback] if fallback else [], "default": fallback,
                     "message": "Not connected, so nerd uses the preset's module %s." % fallback}
        modules = found["modules"]
        if len(modules) > 1 and found.get("ok", True):
            p.note("%s has %d Singularity modules; the newest is shown." % (alias, len(modules)))
        else:
            p.note(found["message"])
        if len(modules) > 1:
            answers.module = p.select("Singularity module to load before each job", modules,
                                      default=found["default"])
        else:
            answers.module = found["default"]

    if asks_sif:
        from nerd.settings.lab import LUCKSLAB_SHAPEMAPPER_SIF

        p.note("ShapeMapper runs from a container image. A prepared .sif on %s that everyone in "
               "the allocation can read keeps results the same for the whole lab. Leave it "
               "empty and nerd pulls an image into your container folder." % label)
        answers.container_sif = p.text(
            "ShapeMapper image (.sif)",
            default=current.get("container_sif") or LUCKSLAB_SHAPEMAPPER_SIF, allow_empty=True)

    def _filled(value: Any) -> Any:
        return fill(value, netid) if value and has_placeholder(value) else value

    base_default = _filled(current.get("remote_base_dir")) or "/scratch/%s/nerd-runs" % netid
    cache_default = (_filled(current.get("container_cache_dir"))
                     or "/scratch/%s/nerd-container-cache" % netid)
    if answers.remote_base_dir is None or answers.container_cache_dir is None:
        p.section("Folders on %s" % label)
        p.note("nerd keeps each task's work in one folder on %s, and the ShapeMapper image in "
               "another. /scratch is not backed up; nerd copies results back." % label)
    if answers.remote_base_dir is None:
        answers.remote_base_dir = p.text("Folder for task work on %s" % label, default=base_default)
    if answers.container_cache_dir is None:
        answers.container_cache_dir = p.text("Folder for container images on %s" % label,
                                             default=cache_default)
    folders = [answers.remote_base_dir, answers.container_cache_dir]
    made = None
    if connected and p.confirm("Create these folders on %s now (mkdir -p)?" % label, default=True):
        made = make_dirs(alias, folders, runner_factory=runner_factory)
        p.info(made["message"])
        if not made["ok"] and made.get("hint"):
            p.note(made["hint"])

    try:
        plan = plan_executor(name, answers, settings=settings, project=project, scope=scope,
                             make_default=make_default, personal_only=personal_only)
    except SettingsError:
        if defined or personal_only:
            raise
        # Nowhere to define it: keep the personal half, and say how to add the rest.
        plan = plan_executor(name, answers, settings=settings, project=project,
                             personal_only=True)
        plan.notes = ["No experiment or lab defines %r yet, so only your own settings were saved. "
                      "Inside an experiment, `nerd executor add %s` adds the shared part." % (name, name)]
    if plan.shared and ((scope is None and project is not None and settings.lab is not None)
                        or plan.scope == "lab"):
        p.section("Save")
    if plan.shared and scope is None and project is not None and settings.lab is not None:
        chosen = p.select("Where should the shared part of %r go?" % name, [
            p.Choice("This experiment (.nerd/experiment.toml)", "experiment"),
            p.Choice("The lab (lab.toml, used by everyone in the lab)", "lab")], default="experiment")
        if chosen != plan.scope:
            plan = plan_executor(name, answers, settings=settings, project=project, scope=chosen,
                                 make_default=make_default, personal_only=personal_only)
    confirmed = False
    if plan.shared and plan.scope == "lab":
        lab_path = settings.lab.path if settings.lab else "lab.toml"
        p.note("The shared part (%s) goes in %s, which everyone in the lab uses."
               % (", ".join(sorted(plan.shared)), p.tilde(lab_path)))
        if plan.new:
            # Without it nothing defines the executor, and the login saved below is ignored.
            p.note("The lab does not define %r yet; until it does, nerd cannot use %s." % (name, label))
        confirmed = p.approve("Add %r to the shared lab file?" % name if plan.new
                              else "Change the shared lab file?", yes=yes, default=plan.new,
                              what="Changing the shared lab file")
        if not confirmed:
            plan.notes.append("Not written to the lab: %s." % ", ".join(sorted(plan.shared)))
            if plan.new:
                plan.notes.append("Nothing defines %r yet, so your settings for it are not used. "
                                  "Run `nerd executor add %s --scope lab` (or inside an experiment, "
                                  "`--scope experiment`) to add it." % (name, name))
            plan.shared = {}
            plan.scope = None
    result = save_executor(plan, project=project, settings=settings, environ=environ,
                           confirmed=confirmed)
    result["ssh"] = {"alias": alias, "connected": connected}
    result["folders"] = made
    return result


# ------------------------------------------------------------------ executor add

def executor_add_wizard(name: str, answers: ExecutorAnswers, *, settings: Settings, project: Any = None,
                        scope: Optional[str] = None, make_default: Optional[bool] = None,
                        yes: bool = False, ssh_config: Optional[Path] = None,
                        runner_factory: Any = None,
                        environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """``nerd executor add NAME`` in a terminal."""
    from nerd.settings.presets import PRESETS

    defined = name in settings.executor_names()
    current = current_fields(settings, name) if defined else {}
    kind = executor_type(answers.type) or executor_type(current.get("type"))
    if kind is None and (answers.preset or name in PRESETS):
        kind = executor_type(PRESETS[answers.preset or name]["type"])
    if kind is None:
        kind = p.select("Where do jobs for %r run?" % name, [
            p.Choice("On Quest, from this computer over SSH", "quest"),
            p.Choice("On another Slurm cluster, over SSH", "ssh_slurm"),
            p.Choice("On Slurm on this machine (nerd runs on the cluster)", "slurm"),
            p.Choice("On this computer", "local")])
        if kind == "quest":
            answers.preset, kind = "quest", "ssh_slurm"
        else:
            answers.type = kind
    if make_default is None and project is not None and project.default_executor != name:
        make_default = p.confirm("Run this experiment's jobs on %s by default?" % name, default=False)
    if kind == "ssh_slurm":
        if defined and name in settings.user.executors:
            status = missing_personal_fields(name, settings=settings, ssh_config=ssh_config)
            if not status["needs_setup"] and not p.confirm(
                    "Your settings for %s are complete (alias %s). Go through them again?" % (
                        name, current.get("host")), default=False):
                plan = plan_executor(name, answers, settings=settings, project=project, scope=scope,
                                     make_default=bool(make_default))
                return save_executor(plan, project=project, settings=settings, environ=environ)
        return quest_branch(name, settings=settings, project=project, scope=scope, answers=answers,
                            make_default=bool(make_default), yes=yes, ssh_config=ssh_config,
                            runner_factory=runner_factory, environ=environ)
    plan = plan_executor(name, answers, settings=settings, project=project, scope=scope,
                         make_default=bool(make_default))
    confirmed = bool(plan.shared and plan.scope == "lab" and p.approve(
        "Write executor %r to the shared lab file?" % name, yes=yes,
        what="Changing the shared lab file"))
    return save_executor(plan, project=project, settings=settings, environ=environ,
                         confirmed=confirmed)


def offer_personal_setup(name: str, *, project: Any = None, settings: Optional[Settings] = None,
                         no_input: bool = False, ssh_config: Optional[Path] = None,
                         runner_factory: Any = None,
                         environ: Optional[Mapping[str, str]] = None) -> Optional[Dict[str, Any]]:
    """On first use of a labmate's executor: offer to set up your own login.

    Returns None when nothing is missing or there is no terminal (callers
    without one can read :func:`~nerd.settings.executors.missing_personal_fields`
    and print its ``question`` as a hint). Writes only your user config.
    """
    settings = settings or _reload(project, environ)
    status = missing_personal_fields(name, settings=settings, ssh_config=ssh_config)
    if not status["needs_setup"] or not p.interactive(no_input):
        return None
    if not p.confirm(status["question"], default=True):
        return {"schema_version": "1.0", "status": "declined", "name": name,
                "missing": status["missing"]}
    return quest_branch(name, settings=settings, project=project, personal_only=True,
                        ssh_config=ssh_config, runner_factory=runner_factory, environ=environ)


# ------------------------------------------------------------------ setup

def _ask_lab(current: Optional[Path], *, environ: Optional[Mapping[str, str]]) -> Optional[Path]:
    from nerd.settings.services import describe_lab_preview, lab_init, lab_preview

    from nerd.settings.lab import find_lab_folder

    p.section("Lab")
    found = None if current else find_lab_folder()
    p.note("The lab's shared Dropbox folder, with lab.toml. Leave it empty to skip.")
    if found:
        p.note("Found it in your Dropbox.")
    default = p.tilde(current or found) if (current or found) else None
    while True:
        folder = p.path("Lab folder", default=default, only_directories=True, allow_empty=True)
        if folder is None:
            p.info("No lab for now; join one later with `nerd lab join PATH`.")
            return None
        preview = lab_preview(folder)
        if preview["is_lab"]:
            p.info("Joining %s" % describe_lab_preview(preview))
            return folder
        p.info(preview["message"])
        action = p.select("What now?", [
            p.Choice("Pick another folder", "again"),
            p.Choice("Create a new lab in %s (the lab maintainer does this once)" % folder, "init"),
            p.Choice("Skip; join a lab later with `nerd lab join PATH`", "skip")])
        if action == "skip":
            return None
        if action == "init":
            lab_name = p.text("The lab's name (e.g. Lucks Lab)")
            created = lab_init(folder, name=lab_name, environ=environ)
            p.info("Created the lab %s at %s." % (created["name"], p.tilde(created["path"])))
            return Path(created["path"])
        default = None


def _quest_executor_name(settings: Settings) -> str:
    """The executor the Quest question sets up: an ssh_slurm one the lab or experiment defines, else quest."""
    candidates = []
    for name in settings.executor_names():
        try:
            fields = {k: s.value for k, s in settings.executor(name).fields.items()}
        except SettingsError:
            continue
        if executor_type(fields.get("type", name)) == "ssh_slurm":
            candidates.append(name)
    if "quest" in candidates or not candidates:
        return "quest"
    return candidates[0]


def setup_checks(settings: Settings, executor: Optional[str], *, runner_factory: Any = None) -> Any:
    """The doctor checks that need no experiment: settings, then one executor."""
    from nerd import doctor
    from nerd.settings.executors import executor_test

    report = doctor.DoctorReport()
    doctor.check_settings(report)
    if executor and executor in settings.executor_names():
        for check in executor_test(executor, settings=settings,
                                   runner_factory=runner_factory).checks:
            report.checks.append(check)
    return report


def setup_wizard(*, name: Optional[str] = None, netid: Optional[str] = None,
                 lab: Optional[Path] = None, project: Any = None, yes: bool = False,
                 ssh_config: Optional[Path] = None, runner_factory: Any = None,
                 environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """``nerd setup`` in a terminal: who you are, your lab, and Quest.

    Values given as flags are not asked again. Ends with a plain summary
    of the doctor checks and one next step.
    """
    from nerd.settings.executors import plain_summary
    from nerd.settings.services import setup_user
    from nerd.settings.user import load_user_config, validate_netid, validate_person_name

    config = load_user_config(environ=environ)
    p.say("nerd setup: who you are, your lab, and Quest. Press Enter to keep a shown value.")
    if name is None or netid is None:
        p.section("You")
    if name is None:
        name = p.text("Your full name (as labmates know you)", default=config.name,
                      validate=validate_person_name)
    if netid is None:
        netid = p.text("Your NetID", default=config.netid, validate=validate_netid)
    if lab is None:
        lab = _ask_lab(config.lab_path, environ=environ)
    payload = setup_user(name=name, netid=netid, lab=lab, environ=environ)
    settings = _reload(project, environ)

    executor = _quest_executor_name(settings)
    defined = executor in settings.executor_names()
    has_quest = defined or executor in settings.user.executors
    quest_result = None
    p.section("Quest")
    uses_quest = p.confirm("Do you run jobs on Quest?", default=has_quest)
    if uses_quest:
        status = (missing_personal_fields(executor, settings=settings, ssh_config=ssh_config)
                  if defined else None)
        redo = True
        if status is not None and not status["needs_setup"] and executor in settings.user.executors:
            redo = p.confirm("Your Quest login is set up (alias %s). Go through it again?" % (
                settings.user.executors[executor].get("host") or "?"), default=False)
        if redo:
            quest_result = quest_branch(
                executor, settings=settings, project=project, yes=yes,
                personal_only=project is None and settings.lab is None and not defined,
                ssh_config=ssh_config, runner_factory=runner_factory, environ=environ)
            settings = _reload(project, environ)
    payload["quest"] = quest_result
    report = setup_checks(settings, executor if uses_quest else None, runner_factory=runner_factory)
    payload["checks"] = report.to_dict()
    payload["summary"] = plain_summary(report)
    payload["next_command"] = "nerd create samples" if project is not None else "nerd experiment new PATH"
    return payload


# ------------------------------------------------------------------ defaults form

def defaults_form(step: str, *, scope: str, settings: Settings, project: Any = None,
                  yes: bool = False) -> Dict[str, Any]:
    """``nerd defaults edit STEP``: a form over the step's spec; saves to one scope."""
    from nerd.settings.step_defaults import check_changes, save_defaults, step_fields

    found = step_fields(step, settings, include_extra=False)
    step = found["step"]
    where = "the lab (lab.toml)" if scope == "lab" else "this experiment (.nerd/experiment.toml)"
    p.say("Defaults for %s, saved to %s. Each line shows the value and where it comes from."
          % (step, where))
    if found["engine"]:
        p.say("Engine options are those of %s (%s.*)." % (found["engine"], found["options_key"]))

    def as_changes(changes: Dict[str, Any]) -> Dict[str, Any]:
        return {key: (None if value is p.UNSET else value) for key, value in changes.items()}

    def validate(changes: Dict[str, Any]) -> None:
        check_changes(step, as_changes(changes), scope=scope, project=project, settings=settings)

    changes = p.edit_form(found["fields"], message="%s defaults: choose one to change" % step,
                          validate=validate)
    if changes is None:
        return {"schema_version": "1.0", "status": "cancelled", "step": step, "scope": scope}
    if not changes:
        return {"schema_version": "1.0", "status": "unchanged", "step": step, "scope": scope,
                "changes": {}}
    confirmed = scope != "lab" or p.approve(
        "Save %d change%s to the shared lab file?" % (len(changes), "" if len(changes) == 1 else "s"),
        yes=yes, what="Changing the shared lab file")
    if not confirmed:
        return {"schema_version": "1.0", "status": "cancelled", "step": step, "scope": scope}
    return save_defaults(step, as_changes(changes), scope=scope, project=project, settings=settings,
                         confirmed=True)
