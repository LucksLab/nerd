"""``nerd db``: describe and check the project's store files (read-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import typer
from rich.console import Console
from rich.table import Table

from nerd.commands.common import (
    JSON_OPTION, PROJECT_OPTION, fail, open_reader, resolve_project, set_json_logging,
)

db_app = typer.Typer(no_args_is_help=True, help="Describe and check the project's store files (read-only).")


def _store_info(path: Path, role: str) -> Dict[str, Any]:
    """What one store file is: its role, owner, project, schema and row counts (read-only)."""
    from nerd.store.connect import open_store, read_meta

    conn = open_store(path, role, read_only=True)
    try:
        meta = read_meta(conn)
        tables = [str(row[0]) for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        counts = {name: conn.execute('SELECT COUNT(*) FROM "%s"' % name.replace('"', '""')).fetchone()[0]
                  for name in tables}
    finally:
        conn.close()
    return {
        "path": str(path), "role": meta.get("role"), "owner": meta.get("owner"),
        "project_uuid": meta.get("project_uuid"), "schema_version": meta.get("schema_version"),
        "nerd_version": meta.get("nerd_version"), "created_at": meta.get("created_at"),
        "size_bytes": path.stat().st_size, "rows": {name: count for name, count in counts.items() if count},
    }


@db_app.command("info")
def database_info(
    ctx: typer.Context,
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Describe the project's store files: the inputs store and each person's results file."""
    from nerd.read.files import project_files

    if json_output:
        set_json_logging(ctx)
    try:
        root = resolve_project(ctx, project).root
        found = project_files(root)
        files = [_store_info(found.inputs.path, "inputs")]
        files += [_store_info(item.path, "results") for item in found.results]
    except (Exception, SystemExit) as exc:
        fail(ctx, "Store inspection failed", exc)
    payload = {"schema_version": "2.0", "project_root": str(root), "files": files,
               "skipped": [item.to_dict() for item in found.skipped]}
    if json_output:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return
    typer.echo("project_root: %s" % root)
    table = Table("role", "owner", "schema", "nerd", "rows", "path")
    for item in files:
        table.add_row(str(item["role"]), str(item["owner"]), str(item["schema_version"]),
                      str(item["nerd_version"] or "-"), str(sum(item["rows"].values())), item["path"])
    Console().print(table)
    for item in found.skipped:
        typer.echo("skipped: %s (%s)" % (item.path, item.reason))


@db_app.command("schema")
def database_schema(
    ctx: typer.Context,
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """List store tables and the v_* views with column types, meaning and units."""
    from nerd.read import describe_schema

    if json_output:
        set_json_logging(ctx)
    try:
        # The views' columns do not depend on the project, so this works anywhere.
        schema = describe_schema()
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
    from nerd.read import summarize

    if json_output:
        set_json_logging(ctx)
    root, conn = open_reader(ctx, project, "Summary")
    try:
        summary = summarize(conn)
    except Exception as exc:
        fail(ctx, "Summary failed", exc)
    finally:
        conn.close()
    summary = dict(summary, project_root=str(root))
    if json_output:
        typer.echo(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        return
    typer.echo("project_root: %s" % root)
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
    from nerd.read import check_references

    if json_output:
        set_json_logging(ctx)
    try:
        report = check_references(resolve_project(ctx, project).root)
    except (Exception, SystemExit) as exc:
        fail(ctx, "Check failed", exc)
    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False, default=str))
    else:
        typer.echo("project_root: %s" % report.project_root)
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
