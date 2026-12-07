"""``nerd db``: describe and check the experiment's store files (read-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from nerd.commands.common import JSON_OPTION, PROJECT_OPTION, fail, project_option, set_json_logging

db_app = typer.Typer(no_args_is_help=True, help="Describe and check the experiment's store files (read-only).")


@db_app.command("info")
def database_info(
    ctx: typer.Context,
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Describe the experiment's store files: the inputs store and each person's results file."""
    from nerd.services.status import store_files

    if json_output:
        set_json_logging(ctx)
    try:
        payload = store_files(project_option(ctx, project))
    except (Exception, SystemExit) as exc:
        fail(ctx, "Store inspection failed", exc)
    if json_output:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return
    typer.echo("experiment_root: %s" % payload["experiment_root"])
    table = Table("role", "owner", "schema", "nerd", "rows", "path")
    for item in payload["files"]:
        table.add_row(str(item["role"]), str(item["owner"]), str(item["schema_version"]),
                      str(item["nerd_version"] or "-"), str(sum(item["rows"].values())), item["path"])
    Console().print(table)
    for item in payload["skipped"]:
        typer.echo("skipped: %s (%s)" % (item["path"], item["reason"]))


@db_app.command("schema")
def database_schema(
    ctx: typer.Context,
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """List store tables and the v_* views with column types, meaning and units."""
    from nerd.services import status as status_service

    if json_output:
        set_json_logging(ctx)
    try:
        # The views' columns do not depend on the experiment, so this works anywhere.
        schema = status_service.schema()
    except Exception as exc:
        fail(ctx, "Schema failed", exc)
    if json_output:
        typer.echo(json.dumps(schema, indent=2, ensure_ascii=False, default=str))
        return
    console = Console()
    typer.echo("schema_version: %s" % schema["schema_version"])
    for kind in ("tables", "views"):
        for item in schema[kind]:
            title = "%s (%s)" % (item["name"], kind[:-1])
            table = Table("column", "type", "units", "meaning", title=title, title_justify="left")
            for column in item["columns"]:
                table.add_row(column["name"], column.get("type") or "", column.get("units") or "",
                              column.get("meaning") or "")
            console.print(table)
    typer.echo("Fit parameter names, meaning and units: nerd db schema --json (fit_params).")


@db_app.command("summary")
def database_summary(
    ctx: typer.Context,
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Count inputs, results by step, status and owner, fits and tasks across every store file."""
    from nerd.services import status as status_service

    if json_output:
        set_json_logging(ctx)
    try:
        summary = status_service.summary(project_option(ctx, project))
    except (Exception, SystemExit) as exc:
        fail(ctx, "Summary failed", exc)
    if json_output:
        typer.echo(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        return
    typer.echo("experiment_root: %s" % summary["experiment_root"])
    typer.echo("schema_version: %s" % summary["schema_version"])
    typer.echo("files: %d (%d skipped)" % (len(summary.get("files") or []), len(summary.get("skipped_files") or [])))
    for domain in ("inputs", "results", "mut_count", "timecourse", "tempgrad", "nmr", "tasks"):
        typer.echo("%s:" % domain)
        for key, value in (summary.get(domain) or {}).items():
            if isinstance(value, dict):
                rendered = ", ".join("%s=%s" % item for item in value.items()) or "-"
            else:
                rendered = "-" if value is None else str(value)
            typer.echo("  %s: %s" % (key, rendered))


@db_app.command("check")
def database_check(
    ctx: typer.Context,
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Check that every reference between the store files resolves (exit 1 when one does not)."""
    from nerd.services import status as status_service

    if json_output:
        set_json_logging(ctx)
    try:
        report = status_service.check(project_option(ctx, project))
    except (Exception, SystemExit) as exc:
        fail(ctx, "Check failed", exc)
    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False, default=str))
    else:
        typer.echo("experiment_root: %s" % report.project_root)
        typer.echo("files: %d" % len(report.files))
        for issue in report.issues:
            typer.echo("%-7s %s: %s" % (issue.severity.upper(), issue.code, issue.message))
            if issue.hint and issue.severity == "error":
                typer.echo("        hint: %s" % issue.hint)
        typer.echo("%s: %d error(s), %d warning(s)" % ("ok" if report.ok else "not ok", len(report.errors),
                                                     len(report.warnings)))
    if not report.ok:
        raise typer.Exit(code=1)


@db_app.command("migrate", hidden=True,
                context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def database_migrate(ctx: typer.Context):
    """Removed in 0.3: nerd does not migrate 0.2 databases."""
    from nerd.store.errors import LegacyDatabaseError

    typer.echo("Error: `nerd db migrate` was removed: nerd 0.3 does not read or migrate 0.2 databases.", err=True)
    typer.echo("hint: %s" % LegacyDatabaseError.hint, err=True)
    raise typer.Exit(code=1)
