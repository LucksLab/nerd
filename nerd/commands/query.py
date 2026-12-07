"""``nerd query``: one read-only SQL query across the experiment's store files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from nerd.commands.common import PROJECT_OPTION, open_reader, set_json_logging


def query(
    ctx: typer.Context,
    sql: str = typer.Argument(..., help="One SELECT or WITH statement."),
    limit: int = typer.Option(1000, "--limit", min=1, help="Maximum rows to return."),
    json_output: bool = typer.Option(False, "--json", help="Write rows as JSON to stdout."),
    csv_output: bool = typer.Option(False, "--csv", help="Write rows as CSV to stdout."),
    project: Optional[Path] = PROJECT_OPTION,
):
    """Run one read-only SQL query across the experiment's store files.

    Only a single SELECT or WITH statement is accepted. Every file is opened
    read-only and an authorizer refuses writes, ATTACH and PRAGMA. Start with
    the v_* views; `nerd db schema` lists them with units.
    """
    from nerd.query.sql import UnsafeQueryError, run_query
    from nerd.read.export import write_csv

    if json_output and csv_output:
        typer.echo("Choose at most one of --json and --csv.", err=True)
        raise typer.Exit(code=2)
    if json_output or csv_output:
        set_json_logging(ctx)
    _, conn = open_reader(ctx, project, "Query")
    try:
        result = run_query(conn, sql, limit=limit)
    except UnsafeQueryError as exc:
        typer.echo("Query refused: %s" % exc, err=True)
        raise typer.Exit(code=2)
    except Exception as exc:
        typer.echo("Query failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    finally:
        conn.close()
    if result.truncated:
        typer.echo("Showing the first %d rows; raise --limit to see more." % result.limit, err=True)
    if json_output:
        typer.echo(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str))
        return
    if csv_output:
        write_csv([dict(row) for row in result.rows], result.columns, None)
        return
    if not result.columns:
        typer.echo("No columns returned.")
        return
    table = Table(*result.columns)
    for row in result.rows:
        table.add_row(*["" if row[name] is None else str(row[name]) for name in result.columns])
    Console().print(table)
    typer.echo("%d row(s)" % len(result.rows))
