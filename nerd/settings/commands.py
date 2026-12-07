"""CLI commands: ``setup``, ``lab``, ``experiment``, ``config where``, ``executor``, ``defaults``.

These are thin: each parses flags, calls the services
(:mod:`nerd.settings.services`, :mod:`~nerd.settings.executors`,
:mod:`~nerd.settings.step_defaults`) and prints the result (``--json``
prints only JSON).

``setup``, ``executor add`` and ``defaults edit`` ask questions in an
interactive terminal (:mod:`nerd.settings.wizard`); with ``--no-input``,
``NERD_NO_INPUT``, ``--json`` or without a terminal they never prompt and
take flags instead. Writing the shared lab file asks first, or needs
``--yes`` without a terminal. :func:`register` attaches the commands to the
main app from ``nerd.cli``.
"""

from __future__ import annotations

import enum
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, NoReturn, Optional

import typer

from nerd.errors import NerdUserError
from nerd.settings import services

#: Errors printed as one line plus a hint.
_ERRORS = (NerdUserError, OSError)

lab_app = typer.Typer(no_args_is_help=True,
                      help="The lab folder: shared settings and the registry.")
lab_add_app = typer.Typer(no_args_is_help=True,
                          help="Add a construct, buffer, additive, probe or sequencing run to the lab registry.")
lab_registry_app = typer.Typer(no_args_is_help=True, help="Read the lab registry.")
project_app = typer.Typer(no_args_is_help=True, help="Create, open and list experiments.")
executor_app = typer.Typer(no_args_is_help=True,
                           help="Where jobs run: add, list, test, show and remove executors.")
defaults_app = typer.Typer(no_args_is_help=True,
                           help="Step defaults in the experiment or the lab: "
                                "show, set and edit.")


class Scope(str, enum.Enum):
    experiment = "experiment"
    lab = "lab"


class RemoveScope(str, enum.Enum):
    experiment = "experiment"
    lab = "lab"
    user = "user"


class AdditiveKind(str, enum.Enum):
    ligand = "ligand"
    metal = "metal"
    other = "other"


def _fail(prefix: str, exc: BaseException, json_output: bool) -> NoReturn:
    message, hint = str(exc), getattr(exc, "hint", None)
    if json_output:
        typer.echo(json.dumps({"schema_version": "1.0", "status": "failed",
                               "error": message, "hint": hint}, indent=2, ensure_ascii=False))
    else:
        typer.echo("%s: %s" % (prefix, message), err=True)
        if hint:
            typer.echo("hint: %s" % hint, err=True)
    # A missing answer without a terminal is a usage error (exit 2), like a missing option.
    raise typer.Exit(code=getattr(exc, "exit_code", 1))


def _emit(payload: Dict[str, Any], json_output: bool, human: Callable[[Dict[str, Any]], None]) -> None:
    if json_output:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return
    human(payload)
    for warning in payload.get("warnings") or []:
        typer.echo("warning: %s" % warning, err=True)


def _show(value: Any) -> str:
    if value is None:
        return "-"
    # Booleans as the files spell them (true, not Python's True).
    if isinstance(value, (dict, list, bool)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _project(ctx: typer.Context, project: Optional[Path]):
    from nerd.project import ProjectContext

    obj = ctx.obj if isinstance(getattr(ctx, "obj", None), dict) else {}
    context = obj.get("project_context") or ProjectContext()
    return context.with_overrides(project=project).resolve_project()


def _wants_prompts(no_input: bool, json_output: bool) -> bool:
    from nerd.prompts import interactive

    return not json_output and interactive(no_input)


_JSON = typer.Option(False, "--json", help="Write only JSON to stdout.")
_LAB = typer.Option(None, "--lab", help="Lab folder (default: the lab in your user config).")
_NO_INPUT = typer.Option(False, "--no-input",
                         help="Never prompt; take every answer from flags (also NERD_NO_INPUT=1).")
_YES = typer.Option(False, "--yes", "-y", help="Confirm changes to the shared lab file without asking.")
_PROJECT_OPT = typer.Option(None, "--experiment", help="Experiment root or experiment.toml.")


# ------------------------------------------------------------------ setup

def setup(
    ctx: typer.Context,
    name: Optional[str] = typer.Option(None, "--name", help="Your full name, as labmates know you."),
    netid: Optional[str] = typer.Option(None, "--netid",
                                        help="Your NetID (lower case); fills {user} in paths."),
    lab: Optional[Path] = typer.Option(None, "--lab", help="Lab folder to join (same as `nerd lab join`)."),
    no_input: bool = _NO_INPUT,
    yes: bool = _YES,
    json_output: bool = _JSON,
):
    """Record who you are (and optionally your lab) in the user config.

    In a terminal, run without --name or --netid, it asks for them, then
    for your lab folder and whether you run jobs on Quest (SSH alias,
    connection test, allocation, Singularity module, ShapeMapper image,
    scratch folders), and ends with a short check and the next step. With --name and --netid, or
    without a terminal, it asks nothing.
    """
    from nerd.prompts import missing
    from nerd.settings.user import load_user_config

    try:
        if (name is None or netid is None) and _wants_prompts(no_input, json_output):
            from nerd.settings.wizard import setup_wizard

            try:
                project = _project(ctx, None)
            except _ERRORS:
                project = None
            payload = setup_wizard(name=name, netid=netid, lab=lab, project=project, yes=yes)
        else:
            config = load_user_config()
            name = name or config.name
            netid = netid or config.netid
            if not name:
                raise missing("Your name", "--name NAME")
            if not netid:
                raise missing("Your NetID", "--netid NETID")
            payload = services.setup_user(name=name, netid=netid, lab=lab)
    except _ERRORS as exc:
        _fail("Setup failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        if "summary" in data:
            from nerd import prompts

            prompts.section("Done")
            prompts.info("Saved to %s." % prompts.tilde(data["user_config"]))
            for line in data["summary"]:
                prompts.info(line)
            for note in ((data.get("quest") or {}).get("notes") or []):
                prompts.info("note: %s" % note)
            typer.echo("")
            typer.echo("next: %s" % data["next_command"])
            return
        typer.echo("user_config: %s" % data["user_config"])
        typer.echo("name: %s" % data["name"])
        typer.echo("netid: %s" % data["netid"])
        lab_info = data.get("lab")
        typer.echo("lab: %s" % ("%s (%s)" % (lab_info["name"], lab_info["path"]) if lab_info else "-"))
        if data.get("next_command"):
            typer.echo("next: %s" % data["next_command"])

    _emit(payload, json_output, human)


# ------------------------------------------------------------------ lab

@lab_app.command("init")
def lab_init(
    path: Path = typer.Argument(..., metavar="PATH", help="Folder for the lab (e.g. in Dropbox)."),
    name: str = typer.Option(..., "--name", help="The lab's name."),
    json_output: bool = _JSON,
):
    """Create a lab: lab.toml, registry/{constructs,buffers,additives,probes,people}/ and saved/.

    The registry starts with nerd's built-in probes (dms, and etoh, the
    solvent-only control).
    """
    try:
        payload = services.lab_init(path, name=name)
    except _ERRORS as exc:
        _fail("Lab init failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        typer.echo("lab: %s" % data["name"])
        typer.echo("lab_file: %s" % data["lab_file"])
        typer.echo("registry: %s" % data["registry"])
        typer.echo("built-in entries: %s" % (", ".join(data.get("builtin_entries") or []) or "-"))
        typer.echo("saved: %s" % data["saved"])
        typer.echo("next: %s" % data["next_command"])

    _emit(payload, json_output, human)


@lab_app.command("join")
def lab_join(
    path: Optional[Path] = typer.Argument(
        None, metavar="[PATH]",
        help="An existing lab folder (with lab.toml); default: LucksLab/DataDrop/nerd_main in your Dropbox."),
    json_output: bool = _JSON,
):
    """Check a lab folder and record it in your user config."""
    try:
        if path is None:
            from nerd.settings.errors import SettingsError
            from nerd.settings.lab import LUCKSLAB_IN_DROPBOX, find_lab_folder

            path = find_lab_folder()
            if path is None:
                raise SettingsError(
                    "no lab folder given, and none found at <Dropbox>/%s on this computer"
                    % LUCKSLAB_IN_DROPBOX.as_posix(),
                    hint="Pass the folder: nerd lab join PATH (it holds lab.toml), or check that Dropbox "
                         "syncs LucksLab/DataDrop.")
        payload = services.lab_join(path)
    except _ERRORS as exc:
        _fail("Lab join failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        typer.echo("joined: %s (%s)" % (data["name"], data["path"]))
        if data.get("previous_lab"):
            typer.echo("replaces: %s" % data["previous_lab"])
        typer.echo("user_config: %s" % data["user_config"])
        if data.get("next_command"):
            typer.echo("next: %s" % data["next_command"])

    _emit(payload, json_output, human)


@lab_app.command("import")
def lab_import(
    paths: List[Path] = typer.Argument(..., metavar="FILE_OR_FOLDER...",
                                       help=".construct, .buffer and .seqrun files, or folders of them."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Check every file; write nothing."),
    lab: Optional[Path] = _LAB,
    json_output: bool = _JSON,
):
    """Add constructs, buffers and sequencing runs from entry files to the lab registry, all or nothing.

    Write entry files with `nerd export entries`. An entry already in the lab
    with the same content is unchanged; one with the same ID and other content
    stops the import.
    """
    try:
        payload = services.lab_import(paths, lab=lab, dry_run=dry_run)
    except _ERRORS as exc:
        _fail("Lab import failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        for item in data["entries"]:
            label = "%s %s (%s)" % (item["type"], item.get("id", ""), item.get("name", "")) if item.get("id") \
                else item["type"]
            note = " - %s" % item["note"] if item.get("note") else ""
            verb = item["status"]
            if verb == "added" and not data["written"]:
                verb = "would add"
            typer.echo("%s: %s  [%s]%s" % (verb, label, item["file"], note))
        for error in data["errors"]:
            typer.echo("error: %s: %s" % (error["file"], error["error"]), err=True)
            if error.get("hint"):
                typer.echo("  hint: %s" % error["hint"], err=True)
        if data["errors"]:
            typer.echo("Nothing was added to the lab.", err=True)
        elif data["dry_run"]:
            typer.echo("dry run: nothing written")

    _emit(payload, json_output, human)
    if not payload["ok"]:
        raise typer.Exit(code=1)


def _report_entry(result, json_output: bool) -> None:
    def human(data: Dict[str, Any]) -> None:
        entry = data["entry"]
        label = entry.get("name") or entry.get("run_name") or data["id"]
        if data["status"] == "added":
            typer.echo("added %s %s (%s)" % (data["type"], data["id"], label))
        else:
            typer.echo("unchanged: %s %s (%s) is already in the registry" % (
                data["type"], data["id"], label))
        typer.echo("path: %s" % data["path"])

    _emit(result.to_dict(), json_output, human)


@lab_add_app.command("construct")
def lab_add_construct(
    name: str = typer.Option(..., "--name", help="Construct name."),
    disp_name: Optional[str] = typer.Option(None, "--disp-name", help="Display name (default: --name)."),
    sequence: Optional[str] = typer.Option(None, "--sequence", help="The sequence (DNA or RNA letters)."),
    fasta: Optional[Path] = typer.Option(None, "--fasta", help="A FASTA file with one sequence."),
    lab: Optional[Path] = _LAB,
    json_output: bool = _JSON,
):
    """Add a construct; its ID is a hash of the sequence."""
    try:
        fields = services.construct_fields(name=name, disp_name=disp_name,
                                           sequence=sequence, fasta=fasta)
        result = services.lab_add("construct", lab=lab, **fields)
    except _ERRORS as exc:
        _fail("Lab add failed", exc, json_output)
    _report_entry(result, json_output)


@lab_add_app.command("buffer")
def lab_add_buffer(
    name: str = typer.Option(..., "--name", help="Buffer name; its ID is a slug of it."),
    ph: float = typer.Option(..., "--ph", help="pH."),
    component: List[str] = typer.Option(
        [], "--component", help="NAME=CONC with a unit of M, mM or uM, e.g. MgCl2=10mM. Repeatable."),
    lab: Optional[Path] = _LAB,
    json_output: bool = _JSON,
):
    """Add a buffer with its pH and components."""
    try:
        result = services.lab_add("buffer", lab=lab, name=name, ph=ph, components=component)
    except _ERRORS as exc:
        _fail("Lab add failed", exc, json_output)
    _report_entry(result, json_output)


@lab_add_app.command("seqrun")
def lab_add_seqrun(
    run_name: str = typer.Option(..., "--run-name", help="The run's name, e.g. 260904_VH01990; its ID is a slug of it."),
    date: str = typer.Option(..., "--date", help="The run date, YYMMDD."),
    sequencer: str = typer.Option(..., "--sequencer", help="The sequencer, e.g. NextSeq."),
    run_manager: str = typer.Option(..., "--run-manager", help="Who ran it."),
    lab: Optional[Path] = _LAB,
    json_output: bool = _JSON,
):
    """Add a sequencing run, so every experiment's samples can name it."""
    try:
        result = services.lab_add("sequencing_run", lab=lab, run_name=run_name, date=date,
                                  sequencer=sequencer, run_manager=run_manager)
    except _ERRORS as exc:
        _fail("Lab add failed", exc, json_output)
    _report_entry(result, json_output)


@lab_add_app.command("additive")
def lab_add_additive(
    name: str = typer.Option(..., "--name", help="Additive name (a ligand, a metal, ...)."),
    kind: AdditiveKind = typer.Option(..., "--kind", help="ligand, metal or other."),
    lab: Optional[Path] = _LAB,
    json_output: bool = _JSON,
):
    """Add an additive (a ligand, metal or other component a reaction adds)."""
    try:
        result = services.lab_add("additive", lab=lab, name=name, kind=kind.value)
    except _ERRORS as exc:
        _fail("Lab add failed", exc, json_output)
    _report_entry(result, json_output)


@lab_add_app.command("probe")
def lab_add_probe(
    name: str = typer.Option(..., "--name", help="Probe name, e.g. DMS."),
    lab: Optional[Path] = _LAB,
    json_output: bool = _JSON,
):
    """Add a chemical probe."""
    try:
        result = services.lab_add("probe", lab=lab, name=name)
    except _ERRORS as exc:
        _fail("Lab add failed", exc, json_output)
    _report_entry(result, json_output)


@lab_registry_app.command("list")
def lab_registry_list(
    kind: Optional[str] = typer.Argument(
        None, metavar="[TYPE]", help="construct, buffer, additive, probe or person (default: all)."),
    lab: Optional[Path] = _LAB,
    json_output: bool = _JSON,
):
    """List registry entries."""
    try:
        payload = services.registry_list(kind, lab=lab)
    except _ERRORS as exc:
        _fail("Registry list failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        from nerd.settings.registry import describe

        typer.echo("lab: %s (%s)" % (data["lab"]["name"], data["lab"]["path"]))
        for entry in data["entries"]:
            typer.echo("%-9s %-24s %-24s %s  [%s]" % (
                entry.get("type"), entry["id"], entry.get("name") or entry.get("run_name") or "-", describe(entry),
                entry.get("added_by", "-")))
        typer.echo("%d entr%s" % (data["count"], "y" if data["count"] == 1 else "ies"))

    _emit(payload, json_output, human)


# ------------------------------------------------------------------ experiments

@project_app.command("open")
def project_open(
    path: Path = typer.Argument(Path("."), metavar="PATH",
                                help="Experiment folder (or its .nerd/experiment.toml)."),
    json_output: bool = _JSON,
):
    """Check an experiment, list it first in your recent experiments, and summarize it."""
    try:
        payload = services.project_open(path)
    except _ERRORS as exc:
        _fail("Experiment open failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        for key in ("name", "owner", "experiment_id", "root", "inputs_store", "output_directory",
                    "default_executor"):
            typer.echo("%s: %s" % (key, _show(data.get(key))))
        if not data["inputs_store_exists"]:
            typer.echo("inputs_store_exists: no")
        typer.echo("results_files: %d" % len(data["results_files"]))
        typer.echo("executors: %s" % (", ".join(data["executors"]) or "-"))
        lab_info = data.get("lab")
        typer.echo("lab: %s" % ("%s (%s)" % (lab_info["name"], lab_info["path"]) if lab_info else "-"))

    _emit(payload, json_output, human)


@project_app.command("list")
def project_list(json_output: bool = _JSON):
    """List recent experiments, newest first; folders that no longer exist are flagged."""
    try:
        payload = services.project_list()
    except _ERRORS as exc:
        _fail("Experiment list failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        if not data["experiments"]:
            typer.echo("No recent experiments. Create one with `nerd experiment new PATH`.")
            return
        for item in data["experiments"]:
            flag = "" if item["exists"] else "  (missing)"
            typer.echo("%-24s %s  %s%s" % (item.get("name") or "-", item.get("opened_at") or "-",
                                           item["path"], flag))

    _emit(payload, json_output, human)


# ------------------------------------------------------------------ where / executors

def config_where(
    ctx: typer.Context,
    key: str = typer.Argument(..., metavar="KEY",
                              help="Dotted key, e.g. executors.quest.remote_base_dir or user.netid."),
    project: Optional[Path] = _PROJECT_OPT,
    lab: Optional[Path] = _LAB,
    json_output: bool = _JSON,
):
    """Show a setting's resolved value and which layer it came from.

    Layers, most specific first: flag, env, experiment, user, lab, preset.
    """
    try:
        payload = services.config_where(
            key, project=_project(ctx, project),
            flags={"lab.path": str(lab)} if lab else None)
    except _ERRORS as exc:
        _fail("Config where failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        typer.echo("%s = %s" % (data["key"], _show(data["value"])))
        typer.echo("source: %s (%s)" % (data["source"], data["origin"]))
        if "written" in data:
            typer.echo("written: %s" % _show(data["written"]))
            user = data.get("user")
            if user:
                typer.echo("{user}: %s from %s (%s)" % (user["value"], user["source"], user["origin"]))
            elif data.get("user_error"):
                typer.echo("{user}: unknown: %s" % data["user_error"])
        for item in data["overridden"]:
            typer.echo("overrides: %s (%s) = %s" % (item["source"], item["origin"], _show(item["value"])))

    _emit(payload, json_output, human)


@executor_app.command("show")
def executor_show(
    ctx: typer.Context,
    name: str = typer.Argument(..., metavar="NAME", help="Executor name, e.g. quest."),
    project: Optional[Path] = _PROJECT_OPT,
    json_output: bool = _JSON,
):
    """Show every resolved field of an executor and the layer it came from."""
    try:
        payload = services.executor_show(name, project=_project(ctx, project))
    except _ERRORS as exc:
        _fail("Executor show failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        _print_executor(data)
        _print_user_only(data.get("user_only_executors"))

    _emit(payload, json_output, human)


def _print_executor(data: Dict[str, Any]) -> None:
    typer.echo("executor: %s (defined by %s)" % (data["name"], ", ".join(data["defined_by"])))
    for field_name, item in data["fields"].items():
        value = _show(item["value"])
        if "written" in item:
            value += "  (written %s)" % _show(item["written"])
        typer.echo("  %-22s %s  [%s: %s]" % (field_name, value, item["source"], item["origin"]))
    if data.get("user"):
        user = data["user"]
        typer.echo("{user}: %s from %s (%s)" % (user["value"], user["source"], user["origin"]))
    elif data.get("user_error"):
        typer.echo("{user}: unknown: %s" % data["user_error"])


def _print_user_only(names: Optional[List[str]]) -> None:
    for ignored in names or []:
        typer.echo("note: your user config sets [executors.%s], which no experiment or lab defines."
                   % ignored)


@executor_app.command("add")
def executor_add(
    ctx: typer.Context,
    name: str = typer.Argument(..., metavar="NAME", help="Executor name, e.g. quest."),
    preset: Optional[str] = typer.Option(None, "--preset", help="Packaged preset: quest."),
    type_: Optional[str] = typer.Option(None, "--type", help="local, slurm or ssh_slurm (when no preset)."),
    ssh_host: Optional[str] = typer.Option(None, "--ssh-host",
                                           help="Your OpenSSH Host alias (personal; in your user config)."),
    netid: Optional[str] = typer.Option(None, "--netid",
                                        help="Your login on the cluster, when it differs from your NetID."),
    account: Optional[str] = typer.Option(None, "--account", help="Slurm account (allocation)."),
    partition: Optional[str] = typer.Option(None, "--partition", help="Slurm partition (shared)."),
    module: Optional[str] = typer.Option(None, "--module",
                                         help="Singularity module loaded before each job (shared)."),
    cpus: Optional[int] = typer.Option(None, "--cpus", min=1, help="CPUs per job."),
    memory: Optional[str] = typer.Option(None, "--memory", help="Memory per job, e.g. 32G."),
    time_limit: Optional[str] = typer.Option(None, "--time", help="Time limit per job, HH:MM:SS."),
    remote_base_dir: Optional[str] = typer.Option(None, "--remote-base-dir",
                                                  help="Your folder for task work on the cluster."),
    container_cache_dir: Optional[str] = typer.Option(None, "--container-cache-dir",
                                                      help="Your folder for container images."),
    container_sif: Optional[str] = typer.Option(
        None, "--container-sif",
        help="A ShapeMapper image (.sif) on the cluster to use instead of pulling one (shared)."),
    scope: Optional[Scope] = typer.Option(None, "--scope",
                                          help="Where shared fields go: experiment (default in "
                                               "an experiment) or lab."),
    make_default: Optional[bool] = typer.Option(None, "--default/--no-default",
                                                help="Make it the experiment's default executor."),
    project: Optional[Path] = _PROJECT_OPT,
    no_input: bool = _NO_INPUT,
    yes: bool = _YES,
    json_output: bool = _JSON,
):
    """Add an executor, or your own settings for one the experiment or lab defines.

    Shared fields (preset, type, partition, module, ShapeMapper image) go to the experiment or the
    lab (--scope); personal ones (SSH alias, NetID, /scratch folders) go to
    your user config. In a terminal it asks for what is missing and, for
    Quest, finds or adds your SSH alias, tests the connection, offers the
    newest Singularity module, asks for the ShapeMapper image and creates your
    scratch folders. Without a
    terminal it writes only what the flags say and connects to nothing:

        nerd executor add quest --preset quest --netid abc123 --ssh-host quest --no-input
    """
    from nerd.settings.executors import ExecutorAnswers, plan_executor, save_executor

    answers = ExecutorAnswers(
        preset=preset, type=type_, ssh_host=ssh_host, netid=netid, account=account,
        partition=partition, module=module, cpus=cpus, memory=memory, time=time_limit,
        remote_base_dir=remote_base_dir, container_cache_dir=container_cache_dir,
        container_sif=container_sif)
    scope_value = scope.value if scope else None
    try:
        selected = _project(ctx, project)
        settings = services.settings_for(selected)
        if _wants_prompts(no_input, json_output):
            from nerd.settings.wizard import executor_add_wizard

            payload = executor_add_wizard(name, answers, settings=settings, project=selected,
                                          scope=scope_value, make_default=make_default, yes=yes)
        else:
            plan = plan_executor(name, answers, settings=settings, project=selected,
                                 scope=scope_value, make_default=bool(make_default))
            payload = save_executor(plan, project=selected, settings=settings, confirmed=yes)
    except _ERRORS as exc:
        _fail("Executor add failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        if data["status"] == "unchanged":
            typer.echo("executor %s: nothing to change" % data["name"])
        else:
            typer.echo("executor %s: %s" % (data["name"], "added" if data.get("new") else "updated"))
        if data.get("shared_file"):
            typer.echo("shared (%s): %s  %s" % (data["scope"], data["shared_file"], _show(data["shared"])))
        if data.get("user_config"):
            typer.echo("personal: %s  %s" % (data["user_config"], _show(data["personal"])))
        if data.get("default_executor"):
            typer.echo("default executor: %s" % data["default_executor"]["default_executor"])
        for note in data.get("notes") or []:
            typer.echo("note: %s" % note)
        typer.echo("next: %s" % data["next_command"])

    _emit(payload, json_output, human)


@executor_app.command("list")
def executor_list(
    ctx: typer.Context,
    project: Optional[Path] = _PROJECT_OPT,
    json_output: bool = _JSON,
):
    """List every executor the experiment or the lab defines, each field with its source."""
    from nerd.settings.executors import executor_list as list_executors

    try:
        selected = _project(ctx, project)
        payload = list_executors(services.settings_for(selected), project=selected)
    except _ERRORS as exc:
        _fail("Executor list failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        if not data["executors"]:
            typer.echo("No executors. Add one with `nerd executor add NAME`.")
        for index, item in enumerate(data["executors"]):
            if index:
                typer.echo("")
            if "error" in item:
                typer.echo("executor: %s: %s" % (item["name"], item["error"]))
                continue
            _print_executor(item)
        if data.get("default_executor"):
            typer.echo("")
            typer.echo("default executor: %s" % data["default_executor"])
        _print_user_only(data.get("user_only_executors"))

    _emit(payload, json_output, human)


@executor_app.command("test")
def executor_test(
    ctx: typer.Context,
    name: str = typer.Argument(..., metavar="NAME", help="Executor name, e.g. quest."),
    offline: bool = typer.Option(False, "--offline", help="Skip every check that connects over SSH."),
    project: Optional[Path] = _PROJECT_OPT,
    json_output: bool = _JSON,
):
    """Check an executor: SSH, Slurm commands, remote folders, container runtime and image (exit 0/3/1).

    Nothing is created on the cluster.
    """
    from nerd.doctor import render
    from nerd.settings.executors import executor_test as test_executor

    try:
        selected = _project(ctx, project)
        report = test_executor(name, settings=services.settings_for(selected), offline=offline)
    except _ERRORS as exc:
        _fail("Executor test failed", exc, json_output)
    if json_output:
        typer.echo(json.dumps(dict(report.to_dict(), executor=name), indent=2, ensure_ascii=False))
    else:
        typer.echo(render(report), nl=False)
    raise typer.Exit(code=report.exit_code)


@executor_app.command("remove")
def executor_remove(
    ctx: typer.Context,
    name: str = typer.Argument(..., metavar="NAME", help="Executor name."),
    scope: Optional[RemoveScope] = typer.Option(
        None, "--scope", help="experiment (default in an experiment), lab, or user (your own fields)."),
    project: Optional[Path] = _PROJECT_OPT,
    no_input: bool = _NO_INPUT,
    yes: bool = _YES,
    json_output: bool = _JSON,
):
    """Remove an executor from the experiment or the lab, or your own fields for it (--scope user)."""
    from nerd.prompts import approve
    from nerd.settings.errors import SettingsError
    from nerd.settings.executors import executor_remove as remove_executor

    try:
        selected = _project(ctx, project)
        settings = services.settings_for(selected)
        if scope is None:
            if selected is None:
                raise SettingsError("No experiment here, so say where to remove the executor from.",
                                    hint="Pass --scope lab or --scope user.")
            scope_value = "experiment"
        else:
            scope_value = scope.value
        confirmed = scope_value == "lab" and approve(
            "Remove [executors.%s] from the shared lab file?" % name, yes=yes,
            no_input=no_input or json_output, what="Removing an executor from the shared lab file")
        if scope_value == "lab" and not confirmed:
            typer.echo("Not removed.")
            raise typer.Exit(code=1)
        payload = remove_executor(name, scope=scope_value, project=selected, settings=settings,
                                  confirmed=confirmed)
    except _ERRORS as exc:
        _fail("Executor remove failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        typer.echo("removed [executors.%s] from %s" % (data["name"], data["file"]))
        for note in data.get("notes") or []:
            typer.echo("note: %s" % note)

    _emit(payload, json_output, human)


# ------------------------------------------------------------------ defaults

def _defaults_scope(scope: Optional[Scope], project: Any) -> str:
    from nerd.settings.errors import SettingsError

    if scope is not None:
        return scope.value
    if project is None:
        raise SettingsError("No experiment here, so say where the defaults go.",
                            hint="Run inside an experiment, pass --experiment PATH, or use --scope lab.")
    return "experiment"


@defaults_app.command("show")
def defaults_show(
    ctx: typer.Context,
    step: Optional[str] = typer.Argument(
        None, metavar="[STEP]", help="mut_count, timecourse, tempgrad or nmr_kinetic_fit (default: all)."),
    project: Optional[Path] = _PROJECT_OPT,
    json_output: bool = _JSON,
):
    """Show each default with its value, meaning and source (default, lab or experiment)."""
    from nerd.settings.step_defaults import defaults_show as show_defaults

    try:
        selected = _project(ctx, project)
        payload = show_defaults(step, settings=services.settings_for(selected))
    except _ERRORS as exc:
        _fail("Defaults show failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        for index, (name, block) in enumerate(data["steps"].items()):
            if index:
                typer.echo("")
            engine = (" (engine %s; its options are %s.*)" % (block["engine"], block["options_key"])
                      if block["engine"] else "")
            typer.echo("%s%s" % (name, engine))
            width = max([len(item["key"]) for item in block["fields"]] + [10])
            for item in block["fields"]:
                source = item["source"] if item["source"] != "spec" else "default"
                typer.echo("  %-*s  %-14s [%s] %s" % (
                    width, item["key"], _show(item["effective"]), source, item["meaning"]))
        typer.echo("")
        typer.echo("lab: %s" % (data.get("lab") or "-"))
        typer.echo("experiment: %s" % (data.get("experiment") or "-"))

    _emit(payload, json_output, human)


@defaults_app.command("set")
def defaults_set(
    ctx: typer.Context,
    step: str = typer.Argument(..., metavar="STEP", help="mut_count, timecourse, tempgrad or nmr_kinetic_fit."),
    assignments: Optional[List[str]] = typer.Argument(
        None, metavar="[KEY=VALUE]...", help="Dotted keys, e.g. params.dms_mode=true min_points=4."),
    unset: List[str] = typer.Option([], "--unset", help="Remove KEY from this scope. Repeatable."),
    scope: Optional[Scope] = typer.Option(None, "--scope",
                                          help="experiment (default in an experiment) or lab."),
    project: Optional[Path] = _PROJECT_OPT,
    no_input: bool = _NO_INPUT,
    yes: bool = _YES,
    json_output: bool = _JSON,
):
    """Set step defaults from the command line; each key is checked against the step spec.

    Values use TOML syntax: true, 4, 1e-3, [1, 2], "text" (bare text is a
    string). The file keeps its comments outside the table.
    """
    from nerd.prompts import approve
    from nerd.settings.step_defaults import defaults_set as set_defaults

    try:
        selected = _project(ctx, project)
        scope_value = _defaults_scope(scope, selected)
        confirmed = scope_value == "lab" and approve(
            "Change [defaults.%s] in the shared lab file?" % step, yes=yes,
            no_input=no_input or json_output, what="Changing the shared lab file")
        if scope_value == "lab" and not confirmed:
            typer.echo("Not changed.")
            raise typer.Exit(code=1)
        payload = set_defaults(step, assignments or [], unset=unset, scope=scope_value,
                               project=selected, settings=services.settings_for(selected),
                               confirmed=confirmed)
    except _ERRORS as exc:
        _fail("Defaults set failed", exc, json_output)
    _emit(payload, json_output, _print_saved_defaults)


def _print_saved_defaults(data: Dict[str, Any]) -> None:
    if data["status"] in ("unchanged", "cancelled"):
        typer.echo("%s defaults: %s" % (data["step"], "nothing changed" if data["status"] == "unchanged"
                                        else "cancelled, nothing saved"))
        return
    typer.echo("%s defaults saved to %s" % (data["step"], data["file"]))
    for key, change in data["changes"].items():
        typer.echo("  %s: %s -> %s" % (key, _show(change["old"]), _show(change["new"])))
    if not data.get("comments_kept", True):
        typer.echo("warning: the file's comments were not kept", err=True)


@defaults_app.command("edit")
def defaults_edit(
    ctx: typer.Context,
    step: str = typer.Argument(..., metavar="STEP", help="mut_count, timecourse, tempgrad or nmr_kinetic_fit."),
    scope: Optional[Scope] = typer.Option(None, "--scope",
                                          help="experiment (default in an experiment) or lab."),
    project: Optional[Path] = _PROJECT_OPT,
    no_input: bool = _NO_INPUT,
    yes: bool = _YES,
):
    """Edit step defaults in a form built from the step spec (needs a terminal).

    Each option shows its value, where it comes from and what it means:
    yes/no for switches, a list for choices, typed input for numbers. Only
    the options you change are saved.
    """
    from nerd.prompts import NoInputError, interactive

    try:
        selected = _project(ctx, project)
        scope_value = _defaults_scope(scope, selected)
        if not interactive(no_input):
            raise NoInputError("`nerd defaults edit` is a form and needs a terminal.",
                               hint="Use `nerd defaults set %s KEY=VALUE...` instead "
                                    "(`nerd defaults show %s` lists the keys)." % (step, step))
        from nerd.settings.wizard import defaults_form

        payload = defaults_form(step, scope=scope_value, settings=services.settings_for(selected),
                                project=selected, yes=yes)
    except _ERRORS as exc:
        _fail("Defaults edit failed", exc, False)
    _print_saved_defaults(payload)


# ------------------------------------------------------------------ wiring

def register(app: typer.Typer, config_app: typer.Typer, *, init_command: Callable) -> None:
    """Attach the settings commands to the main app.

    ``nerd experiment new`` is the ``nerd init`` command itself, so both
    keep the same options and output. ``nerd project`` (its name before the
    rename) is refused by :class:`nerd.cli.RootGroup`.
    """
    app.command("setup")(setup)
    lab_app.add_typer(lab_add_app, name="add")
    lab_app.add_typer(lab_registry_app, name="registry")
    app.add_typer(lab_app, name="lab")
    project_app.command(
        "new", help="Create an experiment (the same command as `nerd init`): .nerd/experiment.toml "
                    "with owner and experiment_id, the output folder and the inputs store. It is "
                    "listed first in your recent experiments.")(init_command)
    app.add_typer(project_app, name="experiment")
    config_app.command("where")(config_where)
    app.add_typer(executor_app, name="executor")
    app.add_typer(defaults_app, name="defaults")
