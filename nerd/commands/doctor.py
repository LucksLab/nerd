"""``nerd doctor``: check the experiment, its stores, executors, ShapeMapper, R and FASTQs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer

from nerd.commands.common import JSON_OPTION, PROJECT_OPTION, command_context, set_json_logging


def doctor(
    ctx: typer.Context,
    configs: Optional[List[Path]] = typer.Argument(
        None, metavar="[CONFIG]...", exists=True, file_okay=True, dir_okay=False,
        readable=True, resolve_path=True, help="Configs to validate and include in the checks."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Check only this executor profile."),
    offline: bool = typer.Option(False, "--offline", help="Skip every check that connects over SSH."),
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Check the experiment, its store files, executors, ShapeMapper, R and FASTQs (exit 0/3/1)."""
    from nerd.doctor import render, run_doctor

    if json_output:
        set_json_logging(ctx)
    report = run_doctor(command_context(ctx, project), configs or [], profile=profile, offline=offline)
    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        typer.echo(render(report), nl=False)
    raise typer.Exit(code=report.exit_code)
