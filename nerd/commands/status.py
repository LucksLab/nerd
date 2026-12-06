"""``nerd status``: the project's QC matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console

from nerd.commands.common import JSON_OPTION, PROJECT_OPTION, fail, invocation, open_reader, set_json_logging


def status(
    ctx: typer.Context,
    group: Optional[List[str]] = typer.Option(None, "--group", "-g", help="Only these reaction groups (labels)."),
    owner: Optional[str] = typer.Option(None, "--owner", help="Only this person's results."),
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Show QC status: reaction groups by step, and NMR reactions."""
    from nerd.read import Selection, render_status, status_matrix

    if json_output:
        set_json_logging(ctx)
    root, conn = open_reader(ctx, project, "Status")
    try:
        selection = Selection.of(owner=owner) if owner else None
        matrix = status_matrix(conn, selection, groups=group or None)
        data = dict(matrix.to_dict(), project_root=str(root))
    except Exception as exc:
        fail(ctx, "Status failed", exc)
    finally:
        conn.close()
    if json_output:
        typer.echo(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    else:
        render_status(matrix, Console(no_color=invocation(ctx).get("no_color", False)))
