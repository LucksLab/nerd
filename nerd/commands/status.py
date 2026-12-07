"""``nerd status``: the experiment's QC matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console

from nerd.commands.common import JSON_OPTION, PROJECT_OPTION, fail, invocation, project_option, set_json_logging


def status(
    ctx: typer.Context,
    group: Optional[List[str]] = typer.Option(None, "--group", "-g", help="Only these reaction groups (labels)."),
    owner: Optional[str] = typer.Option(None, "--owner", help="Only this person's results."),
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Show QC status: reaction groups by step, and NMR reactions."""
    from nerd.read import render_status
    from nerd.services.status import project_status

    if json_output:
        set_json_logging(ctx)
    try:
        report = project_status(project_option(ctx, project), groups=group or None, owner=owner)
    except (Exception, SystemExit) as exc:
        fail(ctx, "Status failed", exc)
    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False, default=str))
    else:
        render_status(report.matrix, Console(no_color=invocation(ctx).get("no_color", False)))
