"""``nerd init`` and ``nerd demo``: make an experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from nerd.commands.common import JSON_OPTION, set_json_logging
from nerd.errors import NerdUserError
from nerd.project import ContextResolutionError, ProjectConfigError


# ---------------------------------------------------------------------------
# Experiments and the demo
# ---------------------------------------------------------------------------
def demo(
    path: Path = typer.Argument(Path("nerd-demo"), metavar="PATH", help="New directory for the demo experiment."),
):
    """Copy the demo experiment (inputs only) from the nerd source checkout to PATH."""
    from nerd.demo import STEPS, DemoError, copy_demo

    try:
        destination = copy_demo(path)
    except (DemoError, NerdUserError, OSError) as exc:
        typer.echo("Demo failed: %s" % exc, err=True)
        hint = getattr(exc, "hint", None)
        if hint:
            typer.echo("hint: %s" % hint, err=True)
        raise typer.Exit(code=1)
    typer.echo("Copied the demo experiment to %s; you own its inputs store." % destination)
    typer.echo("Run the steps from inside it, in order (see the README quick start):")
    typer.echo("  cd %s" % destination)
    for step in STEPS:
        typer.echo("  %s" % step)
    typer.echo("mut_count needs ShapeMapper on PATH; the timecourse and its tempgrad fit use its counts.")


def project_init(
    ctx: typer.Context,
    path: Path = typer.Argument(Path("."), metavar="PATH", help="Directory to initialize."),
    name: Optional[str] = typer.Option(
        None, "--name",
        help="Experiment name (defaults to the directory name; Lucks Lab convention: EKC.07.00.000).",
    ),
    existing: bool = typer.Option(False, "--existing", help="Allow initialization inside an existing non-empty directory."),
    output_dir: str = typer.Option("outputs", "--output-dir", help="Output directory, relative to the experiment root."),
    json_output: bool = JSON_OPTION,
):
    """Initialize a NERD experiment (with an empty inputs store) without overwriting an existing one."""
    # `nerd experiment new` is this same command (registered in nerd.settings).
    from nerd.settings.errors import SettingsError
    from nerd.settings.services import project_new

    if json_output:
        set_json_logging(ctx)
    try:
        payload = project_new(path, name=name, existing=existing, output_dir=output_dir)
    except (ContextResolutionError, ProjectConfigError, SettingsError, NerdUserError, OSError) as exc:
        typer.echo("Initialization failed: %s" % exc, err=True)
        if getattr(exc, "hint", None):
            typer.echo("hint: %s" % exc.hint, err=True)
        raise typer.Exit(code=1)
    if json_output:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    typer.echo("experiment: %s" % payload["name"])
    typer.echo("experiment_root: %s" % payload["experiment_root"])
    typer.echo("inputs_store: %s" % payload["inputs_store"])
    typer.echo("output_directory: %s" % payload["output_directory"])
    typer.echo("owner: %s%s" % (payload["owner"], "" if payload["owner_source"] == "user" else
                                " (your OS login; run `nerd setup` to use your NetID)"))
    typer.echo("experiment_id: %s" % payload["experiment_id"])
    typer.echo("next: %s" % payload["next_command"])
    for warning in payload.get("warnings") or []:
        typer.echo("warning: %s" % warning, err=True)

