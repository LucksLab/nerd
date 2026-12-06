"""CLI commands: ``setup``, ``lab``, ``project``, ``config where``, ``executor show``.

These are thin: each parses flags, calls :mod:`nerd.settings.services`, and
prints the result (``--json`` prints only JSON). None of them prompts.
:func:`register` attaches them to the main app from ``nerd.cli``.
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
                          help="Add a construct, buffer, additive or probe to the lab registry.")
lab_registry_app = typer.Typer(no_args_is_help=True, help="Read the lab registry.")
project_app = typer.Typer(no_args_is_help=True, help="Create, open and list projects.")
executor_app = typer.Typer(no_args_is_help=True,
                           help="Show executors resolved from the project, user and lab settings.")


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
    raise typer.Exit(code=1)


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


_JSON = typer.Option(False, "--json", help="Write only JSON to stdout.")
_LAB = typer.Option(None, "--lab", help="Lab folder (default: the lab in your user config).")


# ------------------------------------------------------------------ setup

def setup(
    name: str = typer.Option(..., "--name", help="Your full name, as labmates know you."),
    netid: str = typer.Option(..., "--netid", help="Your NetID (lower case); fills {user} in paths."),
    lab: Optional[Path] = typer.Option(None, "--lab", help="Lab folder to join (same as `nerd lab join`)."),
    json_output: bool = _JSON,
):
    """Record who you are (and optionally your lab) in the user config."""
    try:
        payload = services.setup_user(name=name, netid=netid, lab=lab)
    except _ERRORS as exc:
        _fail("Setup failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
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
    path: Path = typer.Argument(..., metavar="PATH", help="An existing lab folder (with lab.toml)."),
    json_output: bool = _JSON,
):
    """Check a lab folder and record it in your user config."""
    try:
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


def _report_entry(result, json_output: bool) -> None:
    def human(data: Dict[str, Any]) -> None:
        entry = data["entry"]
        label = entry.get("name", data["id"])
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
                entry.get("type"), entry["id"], entry.get("name", "-"), describe(entry),
                entry.get("added_by", "-")))
        typer.echo("%d entr%s" % (data["count"], "y" if data["count"] == 1 else "ies"))

    _emit(payload, json_output, human)


# ------------------------------------------------------------------ projects

@project_app.command("open")
def project_open(
    path: Path = typer.Argument(Path("."), metavar="PATH", help="Project folder (or its .nerd/project.toml)."),
    json_output: bool = _JSON,
):
    """Check a project, list it first in your recent projects, and summarize it."""
    try:
        payload = services.project_open(path)
    except _ERRORS as exc:
        _fail("Project open failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        for key in ("name", "owner", "project_uuid", "root", "inputs_store", "output_directory",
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
    """List recent projects, newest first; folders that no longer exist are flagged."""
    try:
        payload = services.project_list()
    except _ERRORS as exc:
        _fail("Project list failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
        if not data["projects"]:
            typer.echo("No recent projects. Create one with `nerd project new PATH`.")
            return
        for item in data["projects"]:
            flag = "" if item["exists"] else "  (missing)"
            typer.echo("%-24s %s  %s%s" % (item.get("name") or "-", item.get("opened_at") or "-",
                                           item["path"], flag))

    _emit(payload, json_output, human)


# ------------------------------------------------------------------ where / executors

def config_where(
    ctx: typer.Context,
    key: str = typer.Argument(..., metavar="KEY",
                              help="Dotted key, e.g. executors.quest.remote_base_dir or user.netid."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project root or project.toml."),
    lab: Optional[Path] = _LAB,
    json_output: bool = _JSON,
):
    """Show a setting's resolved value and which layer it came from.

    Layers, most specific first: flag, env, project, user, lab, preset.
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
    project: Optional[Path] = typer.Option(None, "--project", help="Project root or project.toml."),
    json_output: bool = _JSON,
):
    """Show every resolved field of an executor and the layer it came from."""
    try:
        payload = services.executor_show(name, project=_project(ctx, project))
    except _ERRORS as exc:
        _fail("Executor show failed", exc, json_output)

    def human(data: Dict[str, Any]) -> None:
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
        for ignored in data.get("user_only_executors") or []:
            typer.echo("note: your user config sets [executors.%s], which no project or lab defines."
                       % ignored)

    _emit(payload, json_output, human)


# ------------------------------------------------------------------ wiring

def register(app: typer.Typer, config_app: typer.Typer, *, init_command: Callable) -> None:
    """Attach the settings commands to the main app.

    ``nerd project new`` is the ``nerd init`` command itself, so both keep
    the same options and output.
    """
    app.command("setup")(setup)
    lab_app.add_typer(lab_add_app, name="add")
    lab_app.add_typer(lab_registry_app, name="registry")
    app.add_typer(lab_app, name="lab")
    project_app.command(
        "new", help="Create a project (the same command as `nerd init`): .nerd/project.toml "
                    "with owner and project_uuid, the output folder and the inputs store. It is "
                    "listed first in your recent projects.")(init_command)
    app.add_typer(project_app, name="project")
    config_app.command("where")(config_where)
    app.add_typer(executor_app, name="executor")
