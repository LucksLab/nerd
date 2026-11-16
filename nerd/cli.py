"""Command-line interface for NERD, powered by Typer."""

from __future__ import annotations

from datetime import datetime, timedelta
import enum
import json
from pathlib import Path
import re
import socket
import time
from typing import Callable, List, Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table
from rich.text import Text

from nerd.db import api as db_api
from nerd.specs import WORKFLOW_SPECS
from nerd.pipeline.tasks import TASK_REGISTRY
from nerd.project import (
    ContextResolutionError, ProjectConfigError, ProjectContext,
    load_project, render_project_toml, validate_project_name,
)
from nerd.configuration import (
    ConfigValidationError, redact, resolve_config, resolved_view, validate_config,
    write_template,
)
from nerd.errors import NerdUserError
from nerd.utils.config import ConfigPathError, output_dir_for
from nerd.utils.hashing import config_hash
from nerd.utils.logging import get_logger, setup_logger
from nerd.reporting.summary import (
    ArtifactReference, QCCheck, TaskIssue, TaskSummary, render_human, render_json,
    status_exit_code, summary_exit_code,
)
from nerd.exporting import (
    MUT_COUNT_COLUMNS,
    PROBE_TIMECOURSE_COLUMNS,
    mut_count_rows,
    probe_timecourse_rows,
    write_csv,
)


#: Errors shown as one line plus a hint, never with a traceback.
_USER_ERRORS = (NerdUserError, FileNotFoundError, yaml.YAMLError, SystemExit)


app = typer.Typer(
    no_args_is_help=True,
    help="NERD: A toolkit for quantitative analysis of RNA reactivity, energetics, and kinetics.",
    context_settings={"help_option_names": ["-h", "--help"]},
)
task_app = typer.Typer(no_args_is_help=True, help="Inspect and manage durable tasks.")
plugin_app = typer.Typer(no_args_is_help=True, help="Advanced scientific plugin maintenance.")
plugin_doctor_app = typer.Typer(no_args_is_help=True, help="Check plugin readiness.")
image_app = typer.Typer(no_args_is_help=True, help="Inspect and prepare immutable tool images.")
db_app = typer.Typer(no_args_is_help=True, help="Inspect and migrate the selected project database.")
config_app = typer.Typer(no_args_is_help=True, help="Create, validate, and inspect analysis configs.")
webui_app = typer.Typer(no_args_is_help=True, help="Create, edit, view, or analyze project data in the Web UI.")
export_app = typer.Typer(no_args_is_help=True, help="Export persisted scientific results as CSV.")

WEBUI_DEFAULT_PORTS = {
    "analyze": 8420,
    "create": 8421,
    "edit": 8422,
    "view": 8423,
}


#: Public scientific workflows, derived from the workflow specs.
RunStep = enum.Enum("RunStep", {name: name for name in WORKFLOW_SPECS}, type=str)
RunStep.__doc__ = "Public scientific workflows."


class ContainerPlugin(str, enum.Enum):
    shapemapper = "shapemapper"


WORKFLOW_SUMMARIES: dict[str, str] = {name: spec.summary for name, spec in WORKFLOW_SPECS.items()}


def _workflow_epilog() -> str:
    """Render the workflow list shown in 'nerd run' help.

    Rich collapses single newlines in an epilog, so each line is its own
    paragraph and no column padding is used: the text stays readable at any
    terminal width.
    """
    lines = ["Workflows:"]
    lines.extend(
        "%s - %s" % (step.value, WORKFLOW_SUMMARIES.get(step.value, ""))
        for step in RunStep
    )
    lines.append("Run 'nerd run WORKFLOW CONFIG_PATH' to execute a workflow, or add "
                 "--detach to submit it as a durable task and return immediately.")
    return "\n\n".join(lines)


def _print_version(value: bool) -> None:
    if value:
        from nerd import __version__

        typer.echo("nerd %s" % __version__)
        raise typer.Exit()


@app.callback()
def main_callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", callback=_print_version, is_eager=True,
        help="Show the nerd version and exit.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable DEBUG logging."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress informational progress."),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colored logging output."),
    db: Optional[Path] = typer.Option(None, "--db", help="SQLite database path."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project root or direct .nerd/project.toml path."),
    log_file: Optional[Path] = typer.Option(None, "--log-file", help="Write NERD logs to this file."),
):
    """Initialize invocation-scoped project and logging context."""
    ctx.obj = {
        "project_context": ProjectContext(db=db, project=project),
        "verbose": verbose,
        "log_file": log_file, "quiet": quiet, "no_color": no_color,
    }
    setup_logger(logfile=log_file, verbose=verbose, quiet=quiet, no_color=no_color)


def _invocation_context(ctx: Optional[typer.Context]) -> dict:
    if ctx is not None and isinstance(ctx.obj, dict):
        return ctx.obj
    return {"project_context": ProjectContext(), "verbose": False, "log_file": None,
            "quiet": False, "no_color": False}


def _emit_summary(summary: TaskSummary, json_output: bool = False) -> None:
    typer.echo(render_json(summary) if json_output else render_human(summary), nl=False)


def _set_json_logging(ctx: typer.Context) -> None:
    invocation = _invocation_context(ctx)
    setup_logger(logfile=invocation.get("log_file"), verbose=invocation.get("verbose", False),
                 quiet=invocation.get("quiet", False), no_color=invocation.get("no_color", False),
                 json_mode=True)


def _failure_summary(workflow: str, exc: BaseException, *, started: float,
                     database_path: Optional[str] = None) -> TaskSummary:
    duration = round(time.monotonic() - started, 6)
    ended_at = datetime.now()
    return TaskSummary(
        status="failed", workflow=workflow,
        started_at=(ended_at - timedelta(seconds=duration)).isoformat(),
        ended_at=ended_at.isoformat(), duration_seconds=duration,
        counts={"attempted": 1, "succeeded": 0, "failed": 1, "skipped": 0},
        failures=[TaskIssue("execution_failed", str(exc), details=(
            {"exit_code": exc.code, "log_path": exc.log_path, "log_tail": exc.log_tail}
            if hasattr(exc, "log_tail") else {}
        ))],
        database_path=database_path,
    )


def _command_context(ctx: typer.Context, db: Optional[Path], project: Optional[Path]) -> ProjectContext:
    return _invocation_context(ctx)["project_context"].with_overrides(db=db, project=project)


def _scheduler_connection(
    config_path: Optional[Path] = None,
    *,
    context: Optional[ProjectContext] = None,
    read_only: bool = False,
):
    """Open the controller database selected by Phase 1 context resolution."""
    db_path = (context or ProjectContext()).resolve_database(
        config_path=config_path, must_exist=read_only
    )
    conn = db_api.connect(db_path)
    # Existing task commands reconcile scheduler state and therefore require a
    # writable, migrated schema even though they never create a missing DB.
    db_api.init_schema(conn)
    return conn


def _row_value(row, key: str, default=None):
    try:
        return row[key]
    except (KeyError, IndexError):
        return default


def _next_actions(row) -> list[str]:
    task_id = row["task_id"]
    task_state = row["task_state"]
    attempt_state = row["scheduler_state"]
    actions = ["nerd task logs %s" % task_id]
    if task_state in {"pending", "submitted", "running", "cancel_requested"}:
        actions.extend(["nerd task watch %s" % task_id, "nerd task cancel %s" % task_id])
    elif task_state == "awaiting_collection" or attempt_state == "scheduler_completed":
        actions.extend(["nerd task collect %s" % task_id, "nerd task wait %s --collect" % task_id])
    elif task_state in {"partial_success", "failed_qc"} or attempt_state in {
        "scheduler_failed", "submission_failed", "cancelled", "validation_failed"
    }:
        actions.append("nerd task retry %s" % task_id)
    return actions


def _seconds_between(start, end) -> Optional[float]:
    if not start or not end:
        return None
    try:
        return round((datetime.fromisoformat(str(end)) - datetime.fromisoformat(str(start))).total_seconds(), 6)
    except (TypeError, ValueError):
        return None


def _row_checks(conn, row) -> List[QCCheck]:
    """QC checks recorded in qc.json for a task (or each unit of a batch)."""
    from nerd.qc import checks_from_payload, load_task_qc

    if conn is None:
        return []
    children = _row_value(row, "children") or []
    if not children:
        return checks_from_payload(load_task_qc(conn, int(row["task_id"])))
    checks: List[QCCheck] = []
    for child in children:
        unit = str(child.get("unit_label") or child.get("unit_key") or child["task_id"])
        for check in checks_from_payload(load_task_qc(conn, int(child["task_id"]))):
            check.item = "%s: %s" % (unit, check.item) if check.item else unit
            checks.append(check)
    return checks


def _scheduler_summary(row, database_path: Optional[str] = None, conn=None) -> TaskSummary:
    attempt_state = str(row["scheduler_state"])
    task_state = str(row["task_state"])
    statuses = {
        "completed": "completed", "cached": "cached", "failed": "failed",
        "cancelled": "cancelled", "submitted": "submitted", "running": "running",
        "awaiting_collection": "awaiting_collection", "pending": "queued",
        "completed_with_warnings": "completed_with_warnings", "failed_qc": "failed_qc",
        "partial_success": "partial_success",
    }
    status = statuses.get(task_state, task_state)
    task_message = _row_value(row, "task_message")
    error = row["error"] or task_message
    source_task_id = None
    if status == "cached" and error:
        match = re.search(r"task_id=(\d+)", str(error))
        source_task_id = int(match.group(1)) if match else None
    submitted = _row_value(row, "submitted_at") or _row_value(row, "task_started_at")
    started = _row_value(row, "scheduler_started_at")
    finished = _row_value(row, "scheduler_finished_at")
    collected = _row_value(row, "collected_at") or _row_value(row, "task_ended_at")
    attempt = row["try_index"]
    metrics = {
        "attempt": int(attempt) if attempt is not None else None,
        "attempt_state": attempt_state,
        "executor": row["executor_profile"],
        "executor_type": _row_value(row, "executor_type"),
        "scheduler_id": row["scheduler_id"],
        "exit_code": row["exit_code"],
        "message": task_message,
    }
    timings = {
        "queue_seconds": _seconds_between(submitted, started),
        "execution_seconds": _seconds_between(started, finished),
        "collection_seconds": _seconds_between(finished, collected),
    }
    artifacts = []
    output_dir = _row_value(row, "output_dir")
    if output_dir:
        from nerd.reporting.summary import ArtifactReference
        artifacts.append(ArtifactReference("output_directory", str(output_dir)))
    parent_counts = _row_value(row, "counts") or {}
    attempted = int(_row_value(row, "total_units", 1) or 1)
    return TaskSummary(
        status=status, workflow=str(row["task_name"]), task_id=int(row["task_id"]),
        source_task_id=source_task_id,
        label=_row_value(row, "label"), plugin=_row_value(row, "tool"),
        version=_row_value(row, "tool_version"), started_at=started or submitted,
        ended_at=collected or finished, duration_seconds=_seconds_between(submitted, collected or finished),
        timings=timings,
        counts={"attempted": attempted,
                "succeeded": (
                    int(parent_counts.get("completed", 0))
                    + int(parent_counts.get("completed_with_warnings", 0))
                    if parent_counts else
                    (1 if status in {"completed", "completed_with_warnings"} else 0)
                ),
                "failed": (
                    sum(int(parent_counts.get(key, 0)) for key in ("failed", "failed_qc", "cancelled"))
                    if parent_counts else
                    (1 if status in {"failed", "cancelled", "failed_qc"} else 0)
                ),
                "skipped": 0},
        metrics=metrics,
        failures=([TaskIssue("scheduler_error", str(error))]
                  if error and status in {"failed", "cancelled", "failed_qc"} else []),
        checks=_row_checks(conn, row),
        artifacts=artifacts, log_path=_row_value(row, "log_path"),
        database_path=database_path, next_actions=_next_actions(row),
    )


_TASK_STATE_STYLES = {
    "completed": "green",
    "completed_with_warnings": "yellow",
    "failed_qc": "red",
    "cached": "green",
    "running": "cyan",
    "collecting": "cyan",
    "submitted": "blue",
    "pending": "blue",
    "awaiting_collection": "yellow",
    "partial_success": "yellow",
    "cancel_requested": "yellow",
    "failed": "red",
    "cancelled": "red",
}


def _task_console(no_color: bool = False) -> Console:
    """Return the stdout console used for human task lifecycle output."""
    return Console(no_color=no_color)


def _state_text(state: object) -> Text:
    value = str(state or "unknown")
    label = value.replace("_", " ")
    return Text(label, style=_TASK_STATE_STYLES.get(value, ""))


def _details_table() -> Table:
    return Table.grid(padding=(0, 2))


def _render_next_actions(console: Console, row) -> None:
    actions = _next_actions(row)
    if not actions:
        return
    console.print()
    console.print("[bold]Next[/bold]")
    for action in actions:
        console.print("  [cyan]%s[/cyan]" % action)


def _render_checks(console: Console, checks: List[QCCheck]) -> None:
    if not checks:
        return
    tally: dict = {}
    for check in checks:
        tally[check.status] = tally.get(check.status, 0) + 1
    console.print()
    console.print("[bold]QC[/bold] " + " · ".join(
        "%s %s" % (tally[key], key.replace("_", " "))
        for key in ("fail", "warn", "pass", "not_configured") if key in tally
    ))
    for check in checks:
        if check.status in {"warn", "fail"}:
            console.print("  %s [%s] %s: observed %s, threshold %s" % (
                check.status, check.name, check.item or "run", check.observed,
                (check.threshold or {}).get(check.status),
            ), markup=False)


def _show_scheduler_row(row, *, detailed: bool = False, no_color: bool = False,
                        checks: Optional[List[QCCheck]] = None) -> None:
    """Render concise, terminal-width-aware task lifecycle output."""
    console = _task_console(no_color=no_color)
    console.print("[bold]Task %s[/bold] · %s" % (row["task_id"], row["task_name"]))
    console.print()

    if _row_value(row, "is_parent", False):
        counts = _row_value(row, "counts", {}) or {}
        total = int(_row_value(row, "total_units", 0) or 0)
        completed = int(counts.get("completed", 0)) + int(counts.get("completed_with_warnings", 0))
        failed = sum(int(counts.get(key, 0)) for key in ("failed", "failed_qc", "cancelled"))

        summary = _details_table()
        summary.add_row("[bold]Status[/bold]", _state_text(row["task_state"]))
        summary.add_row("[bold]Progress[/bold]", "%s/%s complete · %s failed" % (completed, total, failed))
        console.print(summary)
        console.print()

        children = Table(box=None, pad_edge=False, header_style="bold", show_lines=False)
        children.add_column("UNIT", max_width=38, overflow="ellipsis", no_wrap=True)
        children.add_column("STATE", no_wrap=True)
        children.add_column("TASK", justify="right", no_wrap=True)
        children.add_column("SCHEDULER JOB", justify="right", no_wrap=True)
        for child in row["children"]:
            children.add_row(
                str(child.get("unit_label") or child.get("unit_key") or "-"),
                _state_text(child["task_state"]),
                str(child["task_id"]),
                str(child.get("scheduler_id") or "-"),
            )
        console.print(children)
        _render_checks(console, checks or [])
        if detailed:
            paths = _details_table()
            output_dir = _row_value(row, "output_dir")
            if output_dir:
                paths.add_row("[bold]Output[/bold]", str(output_dir))
            if paths.row_count:
                console.print()
                console.print("[bold]Paths[/bold]")
                console.print(paths)
        _render_next_actions(console, row)
        return

    summary = _details_table()
    summary.add_row("[bold]Status[/bold]", _state_text(row["task_state"]))
    scheduler_id = row["scheduler_id"] or "-"
    executor = str(row["executor_profile"] or "-")
    executor_type = _row_value(row, "executor_type")
    if scheduler_id != "-":
        scheduler_label = "Slurm job %s" % scheduler_id if executor_type == "ssh_slurm" else "job %s" % scheduler_id
        executor = "%s · %s" % (executor, scheduler_label)
    summary.add_row("[bold]Executor[/bold]", executor)
    summary.add_row("[bold]Attempt[/bold]", str(row["try_index"] or "-"))
    unit = _row_value(row, "unit_label") or _row_value(row, "unit_key")
    if unit:
        summary.add_row("[bold]Work unit[/bold]", str(unit))
    if row["exit_code"] is not None:
        summary.add_row("[bold]Exit code[/bold]", str(row["exit_code"]))
    error = row["error"] or _row_value(row, "task_message")
    if error and str(error).lower().replace("_", " ") != str(row["task_state"]).lower().replace("_", " "):
        summary.add_row("[bold]Message[/bold]", str(error))
    console.print(summary)
    _render_checks(console, checks or [])

    if detailed:
        internals = _details_table()
        attempt_id = _row_value(row, "scheduler_attempt_id")
        if attempt_id is not None:
            internals.add_row("[bold]Attempt ID[/bold]", str(attempt_id))
        if executor_type:
            internals.add_row("[bold]Executor type[/bold]", str(executor_type))
        attempt_state = _row_value(row, "scheduler_state")
        if attempt_state:
            internals.add_row("[bold]Attempt state[/bold]", str(attempt_state).replace("_", " "))
        if internals.row_count:
            console.print()
            console.print("[bold]Details[/bold]")
            console.print(internals)

        paths = _details_table()
        output_dir = _row_value(row, "output_dir")
        if output_dir:
            paths.add_row("[bold]Output[/bold]", str(output_dir))
        try:
            from nerd.scheduler import store
            spec = store.job_spec(row)
            paths.add_row("[bold]Local work[/bold]", str(spec.workdir))
        except (KeyError, TypeError, ValueError):
            pass
        remote_workdir = _row_value(row, "remote_workdir")
        if remote_workdir:
            paths.add_row("[bold]Remote work[/bold]", str(remote_workdir))
        log_path = _row_value(row, "log_path")
        if log_path:
            paths.add_row("[bold]Log[/bold]", str(log_path))
        if paths.row_count:
            console.print()
            console.print("[bold]Paths[/bold]")
            console.print(paths)
    _render_next_actions(console, row)


def _failure_lines(prefix: str, exc: BaseException) -> List[str]:
    """One line for the error plus its hint (user errors) or the --verbose pointer."""
    if isinstance(exc, _USER_ERRORS):
        lines = ["%s: %s" % (prefix, exc)]
        hint = getattr(exc, "hint", None)
        if hint:
            lines.append("hint: %s" % hint)
        return lines
    return ["%s: %s: %s" % (prefix, type(exc).__name__, exc),
            "Re-run with --verbose for the traceback."]


def _report_failure(ctx: typer.Context, prefix: str, exc: BaseException, *,
                    json_output: bool = False) -> None:
    """Print a failure without a traceback unless --verbose was given.

    The traceback still goes to the run log file, when there is one.
    """
    import logging

    log = logging.getLogger("nerd")
    record = log.makeRecord(log.name, logging.ERROR, __file__, 0, "%s: %s", (prefix, exc), (
        type(exc), exc, exc.__traceback__))
    verbose = _invocation_context(ctx).get("verbose", False)
    for handler in log.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.handle(record)
        elif verbose and not json_output:
            handler.handle(record)
    if not json_output and not verbose:
        for line in _failure_lines(prefix, exc):
            typer.echo(line, err=True)
    elif not json_output and isinstance(exc, _USER_ERRORS) and getattr(exc, "hint", None):
        typer.echo("hint: %s" % exc.hint, err=True)


def _validated_config(ctx: typer.Context, workflow: RunStep, config_path, db, project,
                      executor: Optional[str] = None):
    """Resolve and fully validate a config before anything is created."""
    cfg, project_cfg = resolve_config(
        config_path, context=_command_context(ctx, db, project), executor=executor)
    validate_config(cfg, workflow=workflow.value)
    return cfg, project_cfg


def _submit_handler(
    ctx: typer.Context, workflow: RunStep, config_path: Path,
    profile: Optional[str], db: Optional[Path], project: Optional[Path],
    json_output: bool = False,
) -> None:
    from nerd.scheduler.service import submit_task

    conn = None
    try:
        if json_output:
            _set_json_logging(ctx)
        command_context = _command_context(ctx, db, project)
        cfg, project_cfg = _validated_config(ctx, workflow, config_path, db, project, executor=profile)
        conn = _scheduler_connection(config_path, context=command_context)
        if project_cfg is not None:
            row = submit_task(
                conn, workflow.value, config_path, profile, resolved_config=cfg
            )
        else:
            # Retain the historical call shape for third-party integrations.
            row = submit_task(conn, workflow.value, config_path, profile)
        db_path = str(Path(conn.execute("PRAGMA database_list").fetchone()[2]).resolve())
        if json_output:
            _emit_summary(_scheduler_summary(row, db_path), True)
        else:
            _show_scheduler_row(
                row, no_color=_invocation_context(ctx).get("no_color", False)
            )
    except Exception as exc:
        _report_failure(ctx, "Submission failed", exc, json_output=json_output)
        if json_output:
            _emit_summary(_failure_summary(workflow.value, exc, started=time.monotonic()), True)
        raise typer.Exit(code=1)
    finally:
        if conn is not None:
            conn.close()


def _dry_run_connection(db_path: Path):
    """The project database opened read-only, or an empty in-memory one."""
    if Path(db_path).exists():
        return db_api.connect(db_path, read_only=True)
    conn = db_api.connect(":memory:")
    db_api.init_schema(conn)
    return conn


def _run_sync(
    ctx: typer.Context, workflow: RunStep, config_path: Path,
    db: Optional[Path], project: Optional[Path], json_output: bool = False,
    dry_run: bool = False,
) -> None:
    started = time.monotonic()
    conn = None
    selected_log = _invocation_context(ctx).get("log_file")
    try:
        cfg, _ = _validated_config(ctx, workflow, config_path, db, project)
        output_dir = output_dir_for(cfg)
        invocation = _invocation_context(ctx)
        db_path = _command_context(ctx, db, project).resolve_database(config_path=config_path)
        task_class = TASK_REGISTRY.get(workflow.value)
        if task_class is None:
            raise ValueError("Task '%s' is not available in this build." % workflow.value)
        if dry_run:
            conn = _dry_run_connection(db_path)
            selection = task_class().exec(conn, cfg, verbose=invocation["verbose"], dry_run=True)
            if json_output:
                typer.echo(json.dumps(selection.to_dict(), indent=2, ensure_ascii=False, default=str))
            else:
                typer.echo(selection.render_human(), nl=False)
            return
        if invocation.get("log_file") is None:
            dt_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
            log_dir = output_dir / "run_logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            selected_log = log_dir / ("%s__cfg-%s.log" % (dt_str, config_hash(cfg)))
            setup_logger(
                logfile=selected_log,
                verbose=invocation.get("verbose", False),
                quiet=invocation.get("quiet", False), no_color=invocation.get("no_color", False),
                json_mode=json_output,
            )
        conn = db_api.connect(db_path)
        db_api.init_schema(conn)
        summary = task_class().exec(conn, cfg, verbose=invocation["verbose"])
        # Third-party/legacy Task implementations may still return None.
        if summary is not None:
            if selected_log is not None:
                summary.log_path = str(selected_log)
            _emit_summary(summary, json_output)
            code = summary_exit_code(summary)
            if code:
                raise typer.Exit(code=code)
    except typer.Exit:
        raise
    except (Exception, SystemExit) as exc:
        _report_failure(ctx, "Run failed", exc, json_output=json_output)
        if json_output:
            db_path_value = None
            if conn is not None:
                db_path_value = str(Path(conn.execute("PRAGMA database_list").fetchone()[2]).resolve())
            _emit_summary(_failure_summary(workflow.value, exc, started=started,
                                           database_path=db_path_value), True)
        raise typer.Exit(code=1)
    finally:
        if conn is not None:
            conn.close()


def _sheet_config_source(workflow: "RunStep", config_path: Path, label: Optional[str], detach: bool):
    """T6: 'nerd run create SHEET.csv' runs a config built in memory from the sheet.

    Returns the config path unchanged for a YAML config, or a path-like
    ``SheetConfig`` (``{run: {label}, create: {samples: SHEET}}``) whose
    source is the sheet. Exits 2 for a sheet given to another workflow, a
    sheet with --detach, or --label with a YAML config.
    """
    from nerd.samples import is_sheet_path, sheet_run_config

    if not is_sheet_path(config_path):
        if label is not None:
            typer.echo("--label is only used when CONFIG_PATH is a sample sheet (CSV/TSV).", err=True)
            raise typer.Exit(code=2)
        return config_path
    if workflow.value != "create":
        typer.echo("Only 'nerd run create' accepts a sample sheet; %s needs a YAML config."
                   % workflow.value, err=True)
        raise typer.Exit(code=2)
    if detach:
        typer.echo("--detach needs a YAML config; write one with "
                   "'run: {label: ...}' and 'create: {samples: %s}'." % config_path.name, err=True)
        raise typer.Exit(code=2)
    return sheet_run_config(config_path, label)


@app.command(epilog=_workflow_epilog())
def run(
    ctx: typer.Context,
    workflow: Optional[RunStep] = typer.Argument(
        None, metavar="WORKFLOW", show_default=False,
        help="Scientific workflow to execute; see the list below."
    ),
    config_path: Optional[Path] = typer.Argument(
        None, metavar="CONFIG_PATH", exists=True, file_okay=True, dir_okay=False,
        readable=True, resolve_path=True, show_default=False, help="Run configuration file."
    ),
    detach: bool = typer.Option(False, "--detach", help="Submit a durable task and return without waiting."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile used with --detach."),
    db: Optional[Path] = typer.Option(None, "--db", help="SQLite database for this run."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only the JSON result to stdout."),
    label: Optional[str] = typer.Option(
        None, "--label", help="run.label for 'nerd run create SHEET.csv' (default: the sheet's file stem)."),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Validate the config and show what would be selected; write nothing.",
    ),
):
    """Run a scientific workflow synchronously or submit it with --detach."""
    if workflow is None or config_path is None:
        # Guide instead of erroring, like the command groups do. A bare 'nerd run'
        # is a request for help (exit 0); a half-typed invocation is incomplete.
        typer.echo(ctx.get_help())
        raise typer.Exit(code=0 if workflow is None and config_path is None else 2)
    config_path = _sheet_config_source(workflow, config_path, label, detach)
    if profile and not detach:
        typer.echo("--profile is only supported with --detach.", err=True)
        raise typer.Exit(code=2)
    if dry_run and detach:
        typer.echo("--dry-run cannot be combined with --detach.", err=True)
        raise typer.Exit(code=2)
    if detach:
        _submit_handler(ctx, workflow, config_path, profile, db, project, json_output)
    else:
        _run_sync(ctx, workflow, config_path, db, project, json_output, dry_run=dry_run)


def _open_existing(ctx, db: Optional[Path], project: Optional[Path], failure: str):
    try:
        return _scheduler_connection(context=_command_context(ctx, db, project), read_only=True)
    except ContextResolutionError as exc:
        typer.echo("%s failed: %s" % (failure, exc), err=True)
        raise typer.Exit(code=1)


def _action_handler(
    ctx: typer.Context, task_id: int, db: Optional[Path], project: Optional[Path],
    action: Callable, failure: str, *, detailed: bool = False, json_output: bool = False,
    status_exit: bool = False,
) -> None:
    """Run a lifecycle action and render the task.

    With ``status_exit`` the process exit code reports the task's status the
    same way 'nerd run' does (0 ok, 1 failed, 2 partial, 3 QC warnings).
    """
    if json_output:
        _set_json_logging(ctx)
    conn = _open_existing(ctx, db, project, failure)
    code = 0
    try:
        row = action(conn, task_id)
        db_path = str(Path(conn.execute("PRAGMA database_list").fetchone()[2]).resolve())
        summary = _scheduler_summary(row, db_path, conn=conn)
        if json_output:
            _emit_summary(summary, True)
        else:
            _show_scheduler_row(
                row, detailed=detailed,
                no_color=_invocation_context(ctx).get("no_color", False),
                checks=summary.checks,
            )
        if status_exit:
            code = summary_exit_code(summary)
    except Exception as exc:
        if json_output:
            _emit_summary(_failure_summary("task_%s" % failure.lower(), exc,
                                           started=time.monotonic()), True)
        else:
            typer.echo("%s failed: %s" % (failure, exc), err=True)
        raise typer.Exit(code=1)
    finally:
        conn.close()
    if code:
        raise typer.Exit(code=code)


def _logs_handler(
    ctx: typer.Context, task_id: int, tail: int,
    db: Optional[Path], project: Optional[Path], unit: Optional[str] = None,
    failed_only: bool = False,
) -> None:
    from nerd.scheduler.service import task_logs

    conn = _open_existing(ctx, db, project, "Logs")
    try:
        typer.echo(task_logs(conn, task_id, tail, unit=unit, failed_only=failed_only))
    except Exception as exc:
        typer.echo("Logs failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    finally:
        conn.close()


def _list_handler(
    ctx: typer.Context, label: Optional[str], state: Optional[str], workflow: Optional[RunStep],
    limit: int, db: Optional[Path], project: Optional[Path], json_output: bool = False,
    refresh: bool = True,
) -> None:
    from nerd.scheduler.service import list_tasks

    if json_output:
        _set_json_logging(ctx)
    conn = _open_existing(ctx, db, project, "List")
    try:
        rows = list_tasks(
            conn, label=label, state=state,
            task_name=workflow.value if workflow else None, limit=limit, refresh=refresh,
        )
        if json_output:
            payload = {
                "schema_version": "1.0",
                "tasks": [{
                    "task_id": row["id"], "workflow": row["task_name"], "label": row["label"],
                    "status": row["state"], "attempt": row["try_index"],
                    "executor": row["executor_profile"], "scheduler_id": row["scheduler_id"],
                    "started_at": row["started_at"], "ended_at": row["ended_at"],
                    "completed_units": row["completed_units"], "total_units": row["total_units"],
                } for row in rows],
            }
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
            return
        if not rows:
            typer.echo("No tasks found.")
            return
        typer.echo("ID\tTASK\tLABEL\tSTATE\tPROGRESS\tATTEMPT\tEXECUTOR\tSCHEDULER ID")
        for row in rows:
            total = int(row["total_units"] or 0)
            progress = "%s/%s" % (row["completed_units"], total) if total else "-"
            typer.echo("%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s" % (
                row["id"], row["task_name"], row["label"], row["state"],
                progress, row["try_index"] or "-", row["executor_profile"] or "-", row["scheduler_id"] or "-",
            ))
    finally:
        conn.close()


@task_app.command("list")
def task_list(
    ctx: typer.Context,
    label: Optional[str] = typer.Option(None, "--label", "-l", help="Filter by label."),
    state: Optional[str] = typer.Option(None, "--state", "-s", help="Filter by task state."),
    workflow: Optional[RunStep] = typer.Option(None, "--workflow", "--task", "-w", help="Filter by scientific workflow."),
    limit: int = typer.Option(50, "--limit", min=1, help="Maximum tasks to show."),
    db: Optional[Path] = typer.Option(None, "--db", help="Existing controller database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
    no_refresh: bool = typer.Option(False, "--no-refresh", help="Show stored state without contacting executors."),
):
    """List durable tasks, newest first."""
    _list_handler(ctx, label, state, workflow, limit, db, project, json_output,
                  refresh=not no_refresh)


@task_app.command("show")
def task_show(
    ctx: typer.Context,
    task_id: int = typer.Argument(..., min=1, help="Durable task ID."),
    db: Optional[Path] = typer.Option(None, "--db", help="Existing controller database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    details: bool = typer.Option(False, "--details", help="Show internal identifiers and filesystem paths."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Reconcile and show task status and next actions."""
    from nerd.scheduler.service import reconcile
    _action_handler(ctx, task_id, db, project, reconcile, "Show", detailed=details,
                    json_output=json_output, status_exit=True)


@task_app.command("logs")
def task_logs_command(
    ctx: typer.Context,
    task_id: int = typer.Argument(..., min=1, help="Durable task ID."),
    tail: int = typer.Option(100, "--tail", "-n", min=0, help="Number of lines to show."),
    db: Optional[Path] = typer.Option(None, "--db", help="Existing controller database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    unit: Optional[str] = typer.Option(None, "--unit", help="Work-unit key or label for a batch task."),
    failed_only: bool = typer.Option(False, "--failed", help="Show logs only for failed work units."),
):
    """Read logs for the latest task attempt."""
    _logs_handler(ctx, task_id, tail, db, project, unit=unit, failed_only=failed_only)


@task_app.command("wait")
def task_wait(
    ctx: typer.Context,
    task_id: int = typer.Argument(..., min=1, help="Durable task ID."),
    collect: bool = typer.Option(False, "--collect", help="Collect successful output before returning."),
    poll_interval: float = typer.Option(1.0, "--poll-interval", min=0.05, help="Seconds between checks."),
    db: Optional[Path] = typer.Option(None, "--db", help="Existing controller database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Wait for scheduling to finish; optionally collect successful output."""
    from nerd.scheduler.service import wait_for_task
    action = lambda conn, task_id: wait_for_task(
        conn, task_id, collect=collect, poll_interval=poll_interval
    )
    _action_handler(ctx, task_id, db, project, action, "Wait", detailed=False,
                    json_output=json_output, status_exit=True)


@task_app.command("watch")
def task_watch(
    ctx: typer.Context,
    task_id: int = typer.Argument(..., min=1, help="Durable task ID."),
    collect: bool = typer.Option(False, "--collect", help="Collect successful work units as they finish."),
    poll_interval: float = typer.Option(2.0, "--poll-interval", min=0.05, help="Seconds between checks."),
    db: Optional[Path] = typer.Option(None, "--db", help="Existing controller database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
):
    """Watch scheduler progress in the foreground without owning the remote jobs."""
    from nerd.scheduler.service import watch_task

    from nerd.scheduler.service import TERMINAL_TASK_STATES as TERMINAL

    conn = _open_existing(ctx, db, project, "Watch")
    last_signature = None

    def display(row) -> None:
        nonlocal last_signature
        children = _row_value(row, "children", []) or []
        signature = (
            row["task_state"],
            tuple((child["task_id"], child["task_state"], child["scheduler_state"])
                  for child in children),
        )
        if signature == last_signature:
            return
        if last_signature is not None:
            typer.echo("")
        checks = _row_checks(conn, row) if row["task_state"] in TERMINAL else None
        _show_scheduler_row(
            row, detailed=False,
            no_color=_invocation_context(ctx).get("no_color", False), checks=checks,
        )
        last_signature = signature

    try:
        row = watch_task(
            conn, task_id, collect=collect, poll_interval=poll_interval,
            on_update=display,
        )
    except KeyboardInterrupt:
        typer.echo("\nStopped watching; remote jobs continue running.", err=True)
        raise typer.Exit(code=130)
    except Exception as exc:
        typer.echo("Watch failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    finally:
        conn.close()
    counts = _row_value(row, "counts", {}) or {}
    code = status_exit_code(str(row["task_state"]))
    if code == 0 and int(counts.get("failed", 0)) > 0:
        code = 2
    if code:
        raise typer.Exit(code=code)


def _lifecycle_command(name: str, action_name: str, help_text: str):
    def command(
        ctx: typer.Context,
        task_id: int = typer.Argument(..., min=1, help="Durable task ID."),
        db: Optional[Path] = typer.Option(None, "--db", help="Existing controller database."),
        project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
        json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
    ):
        from nerd.scheduler import service
        _action_handler(ctx, task_id, db, project, getattr(service, action_name), name.title(),
                        json_output=json_output, status_exit=(name == "collect"))

    command.__name__ = "task_%s" % name
    command.__doc__ = help_text
    task_app.command(name)(command)
    return command


task_cancel = _lifecycle_command("cancel", "cancel_task", "Request cancellation of a task.")
task_collect = _lifecycle_command("collect", "collect_task", "Collect and validate completed output.")
task_retry = _lifecycle_command("retry", "retry_task", "Retry a failed or cancelled task.")


def _container_cli_context(
    config_path: Path,
    profile_name: Optional[str],
    context: Optional[ProjectContext] = None,
    allow_native: bool = False,
):
    """Resolve (spec, profile, tool_cfg); spec is None for native configs when allowed."""
    from nerd.containers import container_requested, shapemapper_container_spec
    from nerd.scheduler.profiles import load_executor_profile

    cfg, _ = resolve_config(config_path, context=context, executor=profile_name)
    block = cfg.get("mut_count") or {}
    if str(block.get("plugin", "")).lower() != "shapemapper":
        raise ValueError("This command requires the ShapeMapper mut_count plugin.")
    tool_cfg = block.get("tool") or {}
    if not container_requested(tool_cfg):
        if allow_native:
            return None, load_executor_profile(cfg, profile_name), tool_cfg
        raise ValueError("ShapeMapper is configured for native/custom execution; no image is required.")
    return shapemapper_container_spec(tool_cfg), load_executor_profile(cfg, profile_name), tool_cfg


_NATIVE_SHAPEMAPPER_HINT = (
    "Install ShapeMapper on the execution host or set mut_count.tool.bin to its full path; "
    "to use the published container instead, remove tool.bin or set tool.execution: container."
)


def _show_readiness(result) -> None:
    typer.echo("execution_host: %s" % result.execution_host)
    typer.echo("executor: %s (%s)" % (result.profile, result.executor_type))
    for check in result.checks:
        typer.echo("%s  %s: %s" % (
            "OK" if check["ok"] else "NOT READY", check["name"], check["message"]
        ))
    typer.echo("ready: %s" % ("yes" if result.ready else "no"))


def _readiness_summary(result, spec, workflow: str) -> TaskSummary:
    passed = sum(1 for check in result.checks if check["ok"])
    failures = [TaskIssue("container_" + str(check["name"]), str(check["message"]))
                for check in result.checks if not check["ok"]]
    runtime = result.runtime
    if spec is None:  # native ShapeMapper binary; no image involved
        return TaskSummary(
            status="success" if result.ready else "failed", workflow=workflow,
            counts={"attempted": len(result.checks), "succeeded": passed,
                    "failed": len(result.checks) - passed, "skipped": 0,
                    "checks_total": len(result.checks), "checks_passed": passed},
            metrics={"execution_host": result.execution_host, "executor": result.profile,
                     "executor_type": result.executor_type, "execution": "native"},
            failures=[TaskIssue("native_" + str(check["name"]), str(check["message"]))
                      for check in result.checks if not check["ok"]],
            next_actions=([_NATIVE_SHAPEMAPPER_HINT] if not result.ready else []),
        )
    return TaskSummary(
        status="success" if result.ready else "failed", workflow=workflow,
        engine=runtime.command if runtime else None,
        version=runtime.version if runtime else None,
        counts={"attempted": len(result.checks), "succeeded": passed,
                "failed": len(result.checks) - passed, "skipped": 0,
                "checks_total": len(result.checks), "checks_passed": passed},
        metrics={"execution_host": result.execution_host, "architecture": result.architecture,
                 "executor": result.profile, "executor_type": result.executor_type,
                 "oci_reference": spec.oci_reference, "image_digest": spec.digest,
                 "sif_checksum": result.sif_checksum},
        failures=failures,
        artifacts=([ArtifactReference("sif", str(result.sif_path), exists=True)]
                   if result.sif_path else []),
        next_actions=(["nerd image prepare shapemapper CONFIG"] if not result.ready else []),
    )


def _inspect_shapemapper(
    config_path: Path,
    profile: Optional[str],
    json_output: bool = False,
    context: Optional[ProjectContext] = None,
    allow_native: bool = False,
) -> None:
    from nerd.containers import inspect_container, inspect_native
    from nerd.pipeline.plugins.mutcount.shapemapper import ShapeMapperPlugin
    try:
        spec, executor_profile, tool_cfg = _container_cli_context(
            config_path, profile, context, allow_native=allow_native
        )
        if spec is None:
            binary = str(tool_cfg.get("bin") or ShapeMapperPlugin.default_binary())
            result = inspect_native(binary, executor_profile)
        else:
            result = inspect_container(spec, executor_profile, tool_cfg)
        if json_output:
            _emit_summary(_readiness_summary(result, spec, "container_inspect"), True)
        else:
            if spec is None:
                typer.echo("execution: native (%s)" % binary)
            _show_readiness(result)
            if spec is None and not result.ready:
                typer.echo("hint: %s" % _NATIVE_SHAPEMAPPER_HINT, err=True)
        if not result.ready:
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as exc:
        if json_output:
            _emit_summary(_failure_summary("container_inspect", exc, started=time.monotonic()), True)
        else:
            typer.echo("Inspection failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


def _prepare_shapemapper(
    config_path: Path,
    profile: Optional[str],
    json_output: bool = False,
    context: Optional[ProjectContext] = None,
) -> None:
    from nerd.containers import prepare_container
    try:
        spec, executor_profile, tool_cfg = _container_cli_context(config_path, profile, context)
        result = prepare_container(spec, executor_profile, tool_cfg)
        if json_output:
            _emit_summary(_readiness_summary(result, spec, "container_prepare"), True)
        else:
            _show_readiness(result)
            typer.echo("sif: %s" % result.sif_path)
            typer.echo("sif_sha256: %s" % result.sif_checksum)
    except Exception as exc:
        if json_output:
            _emit_summary(_failure_summary("container_prepare", exc, started=time.monotonic()), True)
        else:
            typer.echo("Preparation failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


@plugin_doctor_app.command("shapemapper")
def plugin_doctor_shapemapper(
    ctx: typer.Context,
    config_path: Path = typer.Argument(
        ..., exists=True, file_okay=True, dir_okay=False, readable=True,
        resolve_path=True, help="ShapeMapper run configuration file."
    ),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Check ShapeMapper runtime and immutable-image (or native binary) readiness."""
    _inspect_shapemapper(
        config_path, profile, json_output, _command_context(ctx, None, None),
        allow_native=True,
    )


@image_app.command("inspect")
def image_inspect(
    ctx: typer.Context,
    plugin: ContainerPlugin = typer.Argument(..., help="Containerized plugin."),
    config_path: Path = typer.Argument(
        ..., exists=True, file_okay=True, dir_okay=False, readable=True,
        resolve_path=True, help="Plugin run configuration file."
    ),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Inspect an immutable plugin image without preparing it."""
    _inspect_shapemapper(
        config_path, profile, json_output, _command_context(ctx, None, None)
    )


@image_app.command("prepare")
def image_prepare(
    ctx: typer.Context,
    plugin: ContainerPlugin = typer.Argument(..., help="Containerized plugin."),
    config_path: Path = typer.Argument(
        ..., exists=True, file_okay=True, dir_okay=False, readable=True,
        resolve_path=True, help="Plugin run configuration file."
    ),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Prepare and smoke-test an immutable plugin image."""
    _prepare_shapemapper(
        config_path, profile, json_output, _command_context(ctx, None, None)
    )


def _resolved_existing_database(ctx: typer.Context, db: Optional[Path], project: Optional[Path]) -> Path:
    try:
        return _command_context(ctx, db, project).resolve_database(must_exist=True)
    except ContextResolutionError as exc:
        typer.echo("Database inspection failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


@db_app.command("path")
def database_path(
    ctx: typer.Context,
    db: Optional[Path] = typer.Option(None, "--db", help="Existing database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
):
    """Print the resolved existing database path without modifying it."""
    typer.echo(_resolved_existing_database(ctx, db, project))


@db_app.command("reaction-groups")
def database_reaction_groups(
    ctx: typer.Context,
    db: Optional[Path] = typer.Option(None, "--db", help="Existing database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
):
    """List IDs and labels accepted by mut_count.reaction_group."""
    path = _resolved_existing_database(ctx, db, project)
    conn = db_api.connect(path, read_only=True)
    try:
        rows = conn.execute("""
            SELECT rg.rg_id, rg.rg_label, COUNT(DISTINCT pr.s_id) AS samples,
                   COUNT(DISTINCT CASE WHEN ss.to_drop = 0 AND NOT EXISTS (
                       SELECT 1 FROM probe_fmod_runs fr WHERE fr.s_id = ss.id
                   ) THEN ss.id END) AS missing
            FROM probe_reaction_groups rg
            LEFT JOIN probe_reactions pr ON pr.rg_id = rg.rg_id
            LEFT JOIN sequencing_samples ss ON ss.id = pr.s_id
            GROUP BY rg.rg_id, rg.rg_label ORDER BY rg.rg_id
        """).fetchall()
        if not rows:
            typer.echo("No reaction groups found.")
            return
        table = Table("rg_id", "reaction_group", "samples", "without mut_count")
        for row in rows:
            table.add_row(str(row["rg_id"]), row["rg_label"] or "", str(row["samples"]), str(row["missing"]))
        Console().print(table)
    finally:
        conn.close()


def _database_info(conn, path: Path) -> dict:
    from nerd.db import metadata as db_metadata
    from nerd.db.migrations import LATEST_VERSION, schema_version

    version = schema_version(conn)
    meta = db_metadata.read_meta(conn)
    tables = [
        row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    counts = {
        name: conn.execute('SELECT COUNT(*) FROM "%s"' % name.replace('"', '""')).fetchone()[0]
        for name in tables
    }
    return {
        "path": str(path),
        "schema_version": version,
        "latest_schema_version": LATEST_VERSION,
        "needs_migration": version < LATEST_VERSION,
        "nerd_version": meta.get("nerd_version"),
        "db_uuid": meta.get("db_uuid"),
        "created_at": meta.get("created_at"),
        "project_id": meta.get("project_id"),
        "project_name": meta.get("project_name"),
        "owner": meta.get("owner"),
        "tables": counts,
    }


@db_app.command("info")
def database_info(
    ctx: typer.Context,
    db: Optional[Path] = typer.Option(None, "--db", help="Existing database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Show read-only information about the selected database."""
    if json_output:
        _set_json_logging(ctx)
    path = _resolved_existing_database(ctx, db, project)
    try:
        conn = db_api.connect(path, read_only=True)
        try:
            info = _database_info(conn, path)
        finally:
            conn.close()
    except Exception as exc:
        typer.echo("Database inspection failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    if json_output:
        typer.echo(json.dumps(info, indent=2, ensure_ascii=False))
        return
    version_note = " (run `nerd db migrate` to upgrade to %s)" % info["latest_schema_version"] \
        if info["needs_migration"] else ""
    typer.echo("path: %s" % info["path"])
    typer.echo("schema_version: %s%s" % (info["schema_version"], version_note))
    for key in ("db_uuid", "created_at", "nerd_version", "project_id", "owner"):
        typer.echo("%s: %s" % (key, info[key] if info[key] is not None else "-"))
    table = Table("table", "rows")
    for name, count in info["tables"].items():
        table.add_row(name, str(count))
    Console().print(table)


@db_app.command("migrate")
def database_migrate(
    ctx: typer.Context,
    db: Optional[Path] = typer.Option(None, "--db", help="Existing database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show pending migrations without writing."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Upgrade the database schema, backing up the file first."""
    if json_output:
        _set_json_logging(ctx)
    path = _resolved_existing_database(ctx, db, project)
    conn = db_api.connect(path, read_only=dry_run)
    try:
        report = db_api.migrate(conn, dry_run=dry_run)
    except Exception as exc:  # includes SchemaVersionError for a newer database
        typer.echo("Database migration failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    finally:
        conn.close()
    if json_output:
        typer.echo(json.dumps({"path": str(path), **report.to_dict()}, indent=2))
        return
    typer.echo("path: %s" % path)
    if not report.pending:
        typer.echo("schema_version: %s (up to date)" % report.from_version)
        return
    verb = "would apply" if dry_run else "applied"
    typer.echo("schema_version: %s -> %s" % (report.from_version, report.to_version))
    for item in report.pending:
        typer.echo("  %s v%s: %s" % (verb, item["version"], item["description"]))
    if report.backup_path is not None:
        typer.echo("%s: %s" % ("backup would be written to" if dry_run else "backup", report.backup_path))


def _read_only_database(ctx: typer.Context, db: Optional[Path], project: Optional[Path], failure: str):
    path = _resolved_existing_database(ctx, db, project)
    try:
        return path, db_api.connect(path, read_only=True)
    except Exception as exc:
        typer.echo("%s: %s" % (failure, exc), err=True)
        raise typer.Exit(code=1)


@db_app.command("schema")
def database_schema(
    ctx: typer.Context,
    db: Optional[Path] = typer.Option(None, "--db", help="Existing database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """List tables and views with column types, meaning and units."""
    from nerd.query.catalog import describe_schema

    if json_output:
        _set_json_logging(ctx)
    path, conn = _read_only_database(ctx, db, project, "Database inspection failed")
    try:
        schema = describe_schema(conn)
    except Exception as exc:
        typer.echo("Database inspection failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    finally:
        conn.close()
    if json_output:
        typer.echo(json.dumps({"path": str(path), **schema}, indent=2, ensure_ascii=False))
        return
    console = Console()
    typer.echo("path: %s" % path)
    typer.echo("schema_version: %s" % schema["schema_version"])
    for kind in ("tables", "views"):
        for item in schema[kind]:
            table = Table("column", "type", "units", "meaning", title="%s (%s)" % (item["name"], kind[:-1]),
                          title_justify="left")
            for column in item["columns"]:
                table.add_row(column["name"], column["type"], column["units"] or "", column["meaning"] or "")
            console.print(table)
    typer.echo("Fit parameter names, meaning and units: nerd db schema --json (fit_params).")


@db_app.command("summary")
def database_summary(
    ctx: typer.Context,
    db: Optional[Path] = typer.Option(None, "--db", help="Existing database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Count results per domain, fits per kind, best fits per round and the latest task."""
    from nerd.query.catalog import summarize

    if json_output:
        _set_json_logging(ctx)
    path, conn = _read_only_database(ctx, db, project, "Database inspection failed")
    try:
        summary = summarize(conn)
    except Exception as exc:
        typer.echo("Database inspection failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    finally:
        conn.close()
    if json_output:
        typer.echo(json.dumps({"path": str(path), **summary}, indent=2, ensure_ascii=False))
        return
    typer.echo("path: %s" % path)
    typer.echo("schema_version: %s" % summary["schema_version"])
    for domain in ("probe", "probe_timecourse", "nmr", "tempgrad", "tasks"):
        typer.echo("%s:" % domain)
        for key, value in summary[domain].items():
            if isinstance(value, dict):
                rendered = ", ".join("%s=%s" % item for item in value.items()) or "-"
            else:
                rendered = "-" if value is None else str(value)
            typer.echo("  %s: %s" % (key, rendered))


@app.command("query")
def query(
    ctx: typer.Context,
    sql: str = typer.Argument(..., help="One SELECT or WITH statement."),
    limit: int = typer.Option(1000, "--limit", min=1, help="Maximum rows to return."),
    json_output: bool = typer.Option(False, "--json", help="Write rows as JSON to stdout."),
    csv_output: bool = typer.Option(False, "--csv", help="Write rows as CSV to stdout."),
    db: Optional[Path] = typer.Option(None, "--db", help="Existing database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
):
    """Run one read-only SQL query against the project database.

    Only a single SELECT or WITH statement is accepted. The database is opened
    read-only and an authorizer refuses writes, ATTACH and PRAGMA. Start with
    the v_* views; `nerd db schema` lists them with units.
    """
    from nerd.query.sql import UnsafeQueryError, run_query

    if json_output and csv_output:
        typer.echo("Choose at most one of --json and --csv.", err=True)
        raise typer.Exit(code=2)
    if json_output or csv_output:
        _set_json_logging(ctx)
    _, conn = _read_only_database(ctx, db, project, "Query failed")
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
        write_csv(result.rows, result.columns, None)
        return
    if not result.columns:
        typer.echo("No columns returned.")
        return
    table = Table(*result.columns)
    for row in result.rows:
        table.add_row(*["" if row[name] is None else str(row[name]) for name in result.columns])
    Console().print(table)
    typer.echo("%d row(s)" % len(result.rows))


@app.command("demo")
def demo(
    path: Path = typer.Argument(Path("nerd-demo"), metavar="PATH", help="New directory for the demo project."),
):
    """Copy the demo project (inputs only) from the nerd source checkout to PATH."""
    from nerd.demo import STEPS, DemoError, copy_demo

    try:
        destination = copy_demo(path)
    except (DemoError, OSError) as exc:
        typer.echo("Demo failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    typer.echo("Copied the demo project to %s" % destination)
    typer.echo("Run the steps from inside it, in order (see the README quick start):")
    typer.echo("  cd %s" % destination)
    for step in STEPS:
        typer.echo("  %s" % step)
    typer.echo("mut_count needs ShapeMapper on PATH; step 06 needs its real output.")


@app.command("init")
def project_init(
    ctx: typer.Context,
    path: Path = typer.Argument(Path("."), metavar="PATH", help="Directory to initialize."),
    name: Optional[str] = typer.Option(
        None, "--name",
        help="Project name (defaults to the directory name; Lucks Lab convention: EKC.07.00.000).",
    ),
    existing: bool = typer.Option(False, "--existing", help="Allow initialization inside an existing non-empty directory."),
    output_dir: str = typer.Option("outputs", "--output-dir", help="Project-root-relative output directory."),
    database: str = typer.Option(".nerd/nerd.sqlite", "--database", help="Project-root-relative database path."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Initialize a NERD project without overwriting an existing project."""
    if json_output:
        _set_json_logging(ctx)
    target = path.expanduser().resolve()
    try:
        inferred = target.name or None
        if name is None and inferred is None:
            raise ProjectConfigError(
                "Cannot infer a project name from directory %r. Pass --name NAME."
                % target.name
            )
        project_name = validate_project_name(name if name is not None else inferred or "")
        if target.exists() and not target.is_dir():
            raise ProjectConfigError("Initialization target is not a directory: %s" % target)
        if target.exists() and any(target.iterdir()) and not existing:
            raise ProjectConfigError(
                "%s is not empty. Re-run with --existing to add only NERD project assets safely." % target
            )
        project_file = target / ".nerd" / "project.toml"
        if project_file.exists():
            raise ProjectConfigError(
                "A NERD project already exists at %s; refusing to overwrite it." % project_file
            )
        target.mkdir(parents=True, exist_ok=True)
        project_file.parent.mkdir(parents=True, exist_ok=True)
        project_file.write_text(
            render_project_toml(project_name, database=database, output=output_dir),
            encoding="utf-8",
        )
        project_cfg = load_project(project_file)
        project_cfg.output_dir.mkdir(parents=True, exist_ok=True)
        agents_file = target / "AGENTS.md"
        if not agents_file.exists():
            from nerd.specs.agents import render_agents_md

            agents_file.write_text(render_agents_md(project=True), encoding="utf-8")
        conn = db_api.connect(project_cfg.database)
        try:
            db_api.init_schema(conn)
        finally:
            conn.close()
        payload = {
            "schema_version": "1.0", "status": "initialized",
            "project_id": project_cfg.name, "project_root": str(project_cfg.root),
            "database": str(project_cfg.database), "output_directory": str(project_cfg.output_dir),
            "next_command": "nerd config init create --output configs/create.yaml",
        }
        if json_output:
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            typer.echo("project_id: %s" % payload["project_id"])
            typer.echo("project_root: %s" % payload["project_root"])
            typer.echo("database: %s" % payload["database"])
            typer.echo("output_directory: %s" % payload["output_directory"])
            typer.echo("next: %s" % payload["next_command"])
    except (ContextResolutionError, ProjectConfigError, OSError) as exc:
        typer.echo("Initialization failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


def _config_context(ctx: typer.Context, project: Optional[Path]) -> ProjectContext:
    return _command_context(ctx, None, project)


@app.command("describe")
def describe(
    workflow: Optional[RunStep] = typer.Argument(
        None, metavar="[WORKFLOW]", show_default=False,
        help="Workflow to describe; omit to list workflows and engines.",
    ),
    engine: Optional[str] = typer.Option(None, "--engine", help="Describe one engine or plugin's options."),
    json_output: bool = typer.Option(False, "--json", help="Write JSON Schema to stdout."),
):
    """Describe a workflow's config keys or an engine's options (JSON Schema with --json)."""
    from nerd import specs

    try:
        if workflow is not None and engine is not None:
            raise ConfigValidationError("Pass a WORKFLOW or --engine, not both.")
        if engine is not None:
            known = specs.engine_specs()
            if engine not in known:
                raise ConfigValidationError("Unknown engine %r.%s Available: %s." % (
                    engine, specs.suggest(engine, known), ", ".join(sorted(known))))
            schema = specs.engine_schema(engine)
        elif workflow is not None:
            schema = specs.workflow_schema(workflow.value)
        else:
            schema = None
    except ConfigValidationError as exc:
        typer.echo("Describe failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    if json_output:
        if schema is None:
            payload = {
                "schema_version": "1.0",
                "workflows": {name: spec.summary for name, spec in specs.WORKFLOW_SPECS.items()},
                "engines": {name: family for name, (family, _) in specs.engine_specs().items()},
            }
        else:
            payload = schema
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return
    from nerd.specs import render

    if schema is None:
        typer.echo("Workflows:")
        for name, spec in specs.WORKFLOW_SPECS.items():
            typer.echo("  %s - %s" % (name, spec.summary))
        typer.echo("Engines and plugins:")
        for name, (family, cls) in specs.engine_specs().items():
            typer.echo("  %s (%s) - %s" % (name, family, specs.engine_summary(cls)))
        typer.echo("Run 'nerd describe WORKFLOW' or 'nerd describe --engine NAME'; add --json for JSON Schema.")
    elif engine is not None:
        family, cls = specs.engine_specs()[engine]
        typer.echo("\n".join(render._options_section(engine, cls, "#")).rstrip())
    else:
        typer.echo(render.render_workflow_doc(workflow.value).split("\n", 2)[2].rstrip())


@config_app.command("validate")
def config_validate(
    ctx: typer.Context,
    file: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True),
    workflow: Optional[RunStep] = typer.Option(None, "--workflow", help="Expected workflow."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project root or project.toml."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Validate an analysis config without creating a database or output files."""
    try:
        cfg, project_cfg = resolve_config(file, context=_config_context(ctx, project))
        chosen = validate_config(cfg, workflow=workflow.value if workflow else None)
        payload = {
            "schema_version": "1.0", "status": "valid", "workflow": chosen,
            "config_file": str(cfg.source_path),
            "project_id": project_cfg.name if project_cfg else None,
        }
        if json_output:
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            typer.echo("Valid configuration: %s (%s)" % (cfg.source_path, chosen))
    except (ContextResolutionError, ConfigValidationError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
        if json_output:
            typer.echo(json.dumps({
                "schema_version": "1.0", "status": "invalid", "errors": [str(exc)]
            }, indent=2, ensure_ascii=False))
        else:
            typer.echo("Configuration invalid: %s" % exc, err=True)
        raise typer.Exit(code=1)


@config_app.command("show")
def config_show(
    ctx: typer.Context,
    file: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True),
    resolved: bool = typer.Option(False, "--resolved", help="Show project defaults and resolved paths."),
    workflow: Optional[RunStep] = typer.Option(None, "--workflow", help="Expected workflow."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project root or project.toml."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Show authored or fully resolved config without mutating project state."""
    try:
        command_context = _config_context(ctx, project)
        cfg, project_cfg = resolve_config(file, context=command_context)
        chosen = validate_config(cfg, workflow=workflow.value if workflow else None)
        if not resolved:
            payload = redact(cfg.hash_data)
        else:
            payload = resolved_view(cfg, project_cfg, chosen)
            try:
                payload["database"] = str(command_context.resolve_database(
                    config_path=file, must_exist=False
                ))
            except ContextResolutionError:
                pass
        if json_output:
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        elif not resolved:
            typer.echo(yaml.safe_dump(payload, sort_keys=False), nl=False)
        else:
            typer.echo("project_id: %s" % (payload["project"]["id"] or "-"))
            typer.echo("project_root: %s" % (payload["project"]["root"] or "-"))
            typer.echo("database: %s" % (payload.get("database") or "-"))
            typer.echo("output_directory: %s" % payload["output_directory"])
            typer.echo("config_base: %s" % payload["config_base"])
            typer.echo("workflow: %s" % payload["workflow"])
            typer.echo("task_label: %s" % payload["task_label"])
            typer.echo("executor: %s (%s)" % (
                payload["executor"]["name"], payload["executor"]["type"]
            ))
            typer.echo("plugin: %s" % (payload["plugin"] or "-"))
            typer.echo("engine: %s" % (payload["engine"] or "-"))
            typer.echo("resolved_input_paths:")
            typer.echo(yaml.safe_dump(payload["resolved_input_paths"], sort_keys=False), nl=False)
            typer.echo("configured_values:")
            typer.echo(yaml.safe_dump(payload["configured"], sort_keys=False), nl=False)
            typer.echo("inherited_defaults:")
            typer.echo(yaml.safe_dump(payload["inherited_defaults"], sort_keys=False), nl=False)
    except (ContextResolutionError, ConfigValidationError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
        if json_output:
            typer.echo(json.dumps({
                "schema_version": "1.0", "status": "invalid", "errors": [str(exc)]
            }, indent=2, ensure_ascii=False))
        else:
            typer.echo("Configuration show failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


@config_app.command("init")
def config_init(
    workflow: RunStep = typer.Argument(..., help="Workflow starter to generate."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="YAML output path."),
):
    """Generate a safe starter YAML and, for create, a companion sample CSV."""
    destination = output or Path("%s.yaml" % workflow.value)
    try:
        written, companion = write_template(workflow.value, destination)
        cfg, _ = resolve_config(written)
        validate_config(cfg, workflow=workflow.value)
        typer.echo("config: %s" % written)
        if companion:
            typer.echo("sample_sheet: %s" % companion)
        typer.echo("next: nerd config validate %s" % written)
    except (ConfigValidationError, ContextResolutionError, OSError, ValueError) as exc:
        typer.echo("Config initialization failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


@export_app.command("mut_count")
def export_mut_count(
    ctx: typer.Context,
    samples: Optional[List[str]] = typer.Argument(
        None, help="One or more sample names. Use --all instead to export every sample."
    ),
    all_samples: bool = typer.Option(False, "--all", help="Export all samples with mut_count results."),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="CSV path; writes CSV to standard output when omitted."
    ),
    db: Optional[Path] = typer.Option(None, "--db", help="SQLite database path."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project root or .nerd/project.toml."),
) -> None:
    """Export per-sample mutation rates and read depths."""
    conn = None
    try:
        conn = _scheduler_connection(
            context=_command_context(ctx, db, project), read_only=True
        )
        rows = mut_count_rows(conn, samples=samples, all_samples=all_samples)
        written = write_csv(rows, MUT_COUNT_COLUMNS, output)
        if written is not None:
            typer.echo("Exported %d rows to %s" % (len(rows), written))
    except (ContextResolutionError, OSError, ValueError) as exc:
        typer.echo("Export failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    finally:
        if conn is not None:
            conn.close()


@export_app.command("probe_timecourse")
def export_probe_timecourse(
    ctx: typer.Context,
    task_id: Optional[int] = typer.Option(
        None, "--task-id", min=1, help="Export fits generated by this probe_timecourse task."
    ),
    rg_ids: Optional[List[int]] = typer.Option(
        None, "--rg-id", min=1, help="Reaction group ID; repeat for multiple groups."
    ),
    all_results: bool = typer.Option(False, "--all", help="Export all persisted reaction-group fits."),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="CSV path; writes CSV to standard output when omitted."
    ),
    db: Optional[Path] = typer.Option(None, "--db", help="SQLite database path."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project root or .nerd/project.toml."),
) -> None:
    """Export final probe-timecourse fit parameters."""
    conn = None
    try:
        conn = _scheduler_connection(
            context=_command_context(ctx, db, project), read_only=True
        )
        rows = probe_timecourse_rows(
            conn, task_id=task_id, rg_ids=rg_ids, all_results=all_results
        )
        written = write_csv(rows, PROBE_TIMECOURSE_COLUMNS, output)
        if written is not None:
            typer.echo("Exported %d rows to %s" % (len(rows), written))
    except (ContextResolutionError, OSError, ValueError) as exc:
        typer.echo("Export failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    finally:
        if conn is not None:
            conn.close()


samples_app = typer.Typer(no_args_is_help=True, help="Build and check sample sheets for create.")


def _samples_project(ctx: typer.Context, project: Optional[Path]):
    """The project for a samples command, or None outside one (never an error)."""
    try:
        return _command_context(ctx, None, project).resolve_project()
    except ContextResolutionError:
        return None


@samples_app.command("infer")
def samples_infer(
    ctx: typer.Context,
    fastq_dir: str = typer.Argument(
        ..., metavar="FASTQ_DIR",
        help="Directory holding the FASTQs (a path on the remote host for remote_hpc)."),
    output: Path = typer.Option(..., "--output", "-o", help="Sample sheet (CSV) to write."),
    pattern: List[str] = typer.Option(
        [], "--pattern", "-P",
        help="Naming pattern, e.g. '[id]_[construct]_[temp]_[replicate]_[tp_num]_[treated]'. "
             "Repeatable; the first pattern that matches a name wins. See 'nerd samples tokens'.",
    ),
    source: str = typer.Option("local", "--source", help="FASTQ source: local or remote_hpc:<alias>."),
    set_values: List[str] = typer.Option([], "--set", help="COLUMN=VALUE for every row (repeatable)."),
    ladder: Optional[str] = typer.Option(
        None, "--ladder",
        help="Reaction times in seconds by timepoint index, e.g. 0,30,60,120 "
             "([tp_num] 1 -> 0 s). Units such as 30s, 5min and 1h also work."),
    tokens: Optional[Path] = typer.Option(None, "--tokens", help="Token vocabulary YAML (default: built-in)."),
    force: bool = typer.Option(False, "--force", help="Replace OUTPUT if it exists."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory (for remote_hpc aliases)."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Write a sample sheet from a FASTQ directory and naming patterns."""
    from nerd.fastq_sources import FastqSourceError
    from nerd.samples import InferError, infer_sheet, parse_sets

    if json_output:
        _set_json_logging(ctx)
    if not pattern:
        typer.echo("Give at least one --pattern (see 'nerd samples tokens').", err=True)
        raise typer.Exit(code=2)
    project_cfg = _samples_project(ctx, project)
    try:
        report = infer_sheet(
            fastq_dir, output, pattern, source=source, sets=parse_sets(set_values),
            ladder=ladder, executors=project_cfg.executors if project_cfg else {},
            tokens_path=tokens, overwrite=force,
        )
    except InferError as exc:
        typer.echo("samples infer: %s" % exc, err=True)
        raise typer.Exit(code=2)
    except (FileNotFoundError, FastqSourceError, OSError, ValueError) as exc:
        typer.echo("samples infer failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    code = 3 if report["unmatched"] or report["unpaired_files"] or not report["rows"] else 0
    report["status"] = "warnings" if code else "ok"
    if json_output:
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
        raise typer.Exit(code=code)
    typer.echo("sheet: %s" % report["output"])
    typer.echo("fq_dir: %s (%s)" % (report["fq_dir"], report["fq_source"]))
    typer.echo("rows: %d from %d file(s)" % (report["rows"], report["files"]))
    typer.echo("matched: %d   unmatched: %d" % (report["matched"], report["unmatched"]))
    for entry in report["patterns"]:
        typer.echo("  %4d  %s" % (entry["matched"], entry["pattern"]))
    for name in report["unmatched_names"]:
        typer.echo("  unmatched: %s" % name)
    if report["unmatched"] > len(report["unmatched_names"]):
        typer.echo("  ... and %d more" % (report["unmatched"] - len(report["unmatched_names"])))
    for text, count in list(report["trailing"].items())[:10]:
        typer.echo("  trailing text %r after the pattern on %d row(s)" % (text, count))
    for name in report["unpaired_files"][:20]:
        typer.echo("  unpaired file: %s" % name)
    for warning in report["pattern_warnings"]:
        typer.echo("  warning: %s" % warning)
    typer.echo("columns filled: %s" % (", ".join(report["columns_written"]) or "-"))
    typer.echo("reaction groups: %d" % report["reaction_groups"])
    if report["ladder"]:
        typer.echo("reaction times from ladder: %d row(s); %d without a timepoint, %d past the ladder"
                   % (report["reaction_times_written"], report["rows_without_timepoint"],
                      report["timepoints_out_of_range"]))
    typer.echo("next: nerd samples check %s" % report["output"])
    raise typer.Exit(code=code)


@samples_app.command("check")
def samples_check(
    ctx: typer.Context,
    sheet: Path = typer.Argument(..., metavar="SHEET", exists=True, file_okay=True, dir_okay=False,
                                 readable=True, resolve_path=True, help="Samples CSV or TSV."),
    constructs: List[Path] = typer.Option([], "--constructs", help="Constructs sheet whose names count as defined."),
    buffers: List[Path] = typer.Option([], "--buffers", help="Buffers sheet whose names count as defined."),
    runs: List[Path] = typer.Option([], "--runs", help="Sequencing-runs sheet whose names count as defined."),
    no_files: bool = typer.Option(False, "--no-files", help="Do not check that FASTQ files exist."),
    db: Optional[Path] = typer.Option(None, "--db", help="Database whose entities count as defined."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Report every problem create would hit in a sample sheet (exit 0/3/1)."""
    from nerd.samples import build_catalog, check_sheet, report_exit_code
    from nerd.samples.check import format_issue

    if json_output:
        _set_json_logging(ctx)
    database = None
    try:
        database = _command_context(ctx, db, project).resolve_database(
            config_path=sheet, must_exist=True)
    except ContextResolutionError as exc:
        if db is not None or project is not None:
            typer.echo("samples check failed: %s" % exc, err=True)
            raise typer.Exit(code=1)
    project_cfg = _samples_project(ctx, project)
    try:
        catalog = build_catalog(database, constructs, buffers, runs)
        report = check_sheet(
            sheet, catalog=catalog, check_files=not no_files,
            executors=project_cfg.executors if project_cfg else {},
        )
    except (OSError, ValueError) as exc:
        typer.echo("samples check failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    report["database"] = str(database) if database else None
    code = report_exit_code(report)
    report["status"] = {0: "ok", 3: "warnings", 1: "errors"}[code]
    if json_output:
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
        raise typer.Exit(code=code)
    sources = ([str(database)] if database else []) + [
        str(p) for p in (*constructs, *buffers, *runs)]
    typer.echo("sheet: %s (%d row(s))" % (report["sheet"], report["rows"]))
    typer.echo("references: %s" % ("checked against %s" % ", ".join(sources)
                                    if report["references_checked"] else "not checked"))
    for issue in report["issues"]:
        typer.echo("%s  %s" % ("ERROR" if issue["severity"] == "error" else "WARN ",
                               format_issue(issue)))
    if report["truncated"]:
        typer.echo("... (first 300 issues shown; the counts below are complete)")
    if report["by_code"]:
        typer.echo("by code: %s" % ", ".join("%s=%d" % kv for kv in sorted(report["by_code"].items())))
    typer.echo("%d error(s), %d warning(s)" % (report["error_count"], report["warning_count"]))
    raise typer.Exit(code=code)


@samples_app.command("tokens")
def samples_tokens(
    tokens: Optional[Path] = typer.Option(None, "--tokens", help="Token vocabulary YAML (default: built-in)."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """List the [tokens] a naming pattern can use."""
    from nerd.samples import list_tokens

    entries = list_tokens(tokens)
    if json_output:
        typer.echo(json.dumps(entries, indent=2, ensure_ascii=False))
        return
    table = Table("token", "column", "meaning")
    for entry in entries:
        table.add_row(entry["token"], entry["column"] or "-", entry["description"])
    Console().print(table)
    typer.echo("Text between tokens must match literally; a token takes everything up to "
               "the next literal. [*] ignores a segment.")


@app.command("doctor")
def doctor(
    ctx: typer.Context,
    configs: Optional[List[Path]] = typer.Argument(
        None, metavar="[CONFIG]...", exists=True, file_okay=True, dir_okay=False,
        readable=True, resolve_path=True, help="Configs to validate and include in the checks."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Check only this executor profile."),
    offline: bool = typer.Option(False, "--offline", help="Skip every check that connects over SSH."),
    db: Optional[Path] = typer.Option(None, "--db", help="Database to check."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Check the project, database, executors, ShapeMapper, R and FASTQs (exit 0/3/1)."""
    from nerd.doctor import render, run_doctor

    if json_output:
        _set_json_logging(ctx)
    report = run_doctor(_command_context(ctx, db, project), configs or [],
                        profile=profile, offline=offline)
    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        typer.echo(render(report), nl=False)
    raise typer.Exit(code=report.exit_code)


app.add_typer(task_app, name="task")
app.add_typer(samples_app, name="samples")
plugin_app.add_typer(plugin_doctor_app, name="doctor")
app.add_typer(plugin_app, name="plugin")
app.add_typer(image_app, name="image")
app.add_typer(db_app, name="db")
app.add_typer(config_app, name="config")
app.add_typer(export_app, name="export")
app.add_typer(webui_app, name="webui")



def _ensure_webui_port_available(host: str, port: int, mode: str) -> None:
    """Fail before opening a browser when another Web UI owns the address."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    probe = socket.socket(family, socket.SOCK_STREAM)
    try:
        probe.bind((host, port))
    except OSError as exc:
        raise ContextResolutionError(
            "Port %s is already in use, so the %s Web UI was not started. "
            "Close the existing server or choose another port with --port."
            % (port, mode)
        ) from exc
    finally:
        probe.close()


def _launch_webui(
    ctx: typer.Context,
    mode: str,
    project: Optional[Path],
    db: Optional[Path],
    host: str,
    port: int,
    open_browser: bool,
) -> None:
    """Shared startup for the create, edit, and view workspaces."""
    try:
        import uvicorn
    except ImportError:
        typer.echo(
            "The webui extra isn't installed. Run: pip install -e \".[webui]\"",
            err=True,
        )
        raise typer.Exit(code=1)

    invocation_context = _command_context(ctx, db, project)
    selected_project = invocation_context.project
    try:
        _ensure_webui_port_available(host, port, mode)
        if selected_project is None:
            discovered = invocation_context.resolve_project()
            if discovered is None:
                raise ContextResolutionError(
                    "No NERD project found. Pass --project PATH or run this command inside a Phase 4 project."
                )
            selected_project = discovered.root
        selected_db = invocation_context.db
        if selected_db is not None:
            selected_db = selected_db.expanduser().resolve()

        import nerd.webui.app as webui_module
        webui_module.set_mode(mode)
        info = webui_module.session.connect(
            str(selected_project), str(selected_db) if selected_db else None,
            webui_module.session.label,
            read_only=mode in {"view", "analyze"},
        )
    except (ContextResolutionError, ProjectConfigError, OSError, ValueError) as exc:
        typer.echo("Web UI startup failed: %s" % exc, err=True)
        raise typer.Exit(code=1)

    typer.echo("Serving nerd Web UI (%s) at http://%s:%s" % (mode, host, port))
    typer.echo("project: %s" % info["project_dir"])
    typer.echo("database: %s" % info["db_path"])
    typer.echo("output_directory: %s" % info["output_dir"])

    if open_browser:
        import threading
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}/")).start()

    server = uvicorn.Server(uvicorn.Config(
        webui_module.app, host=host, port=port, log_level="info",
    ))
    webui_module.set_server(server)
    try:
        server.run()
    finally:
        webui_module.set_server(None)


@webui_app.command("create")
def webui_create(
    ctx: typer.Context,
    project: Optional[Path] = typer.Option(
        None, "--project", "-p",
        help="Project root or direct .nerd/project.toml; defaults to project discovery.",
    ),
    db: Optional[Path] = typer.Option(
        None, "--db", help="Database override; otherwise use project.toml or legacy discovery."
    ),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(WEBUI_DEFAULT_PORTS["create"], "--port"),
    open_browser: bool = typer.Option(True, "--open-browser/--no-open-browser"),
) -> None:
    """Build sample sheets and create configurations in the Web UI."""
    _launch_webui(ctx, "create", project, db, host, port, open_browser)


@webui_app.command("edit")
def webui_edit(
    ctx: typer.Context,
    project: Optional[Path] = typer.Option(
        None, "--project", "-p",
        help="Project root or direct .nerd/project.toml; defaults to project discovery.",
    ),
    db: Optional[Path] = typer.Option(
        None, "--db", help="Database override; otherwise use project.toml or legacy discovery."
    ),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(WEBUI_DEFAULT_PORTS["edit"], "--port"),
    open_browser: bool = typer.Option(True, "--open-browser/--no-open-browser"),
) -> None:
    """Correct existing database entries in the maintenance Web UI."""
    _launch_webui(ctx, "edit", project, db, host, port, open_browser)


@webui_app.command("view")
def webui_view(
    ctx: typer.Context,
    project: Optional[Path] = typer.Option(
        None, "--project", "-p",
        help="Project root or direct .nerd/project.toml; defaults to project discovery.",
    ),
    db: Optional[Path] = typer.Option(
        None, "--db", help="Database override; otherwise use project.toml or legacy discovery."
    ),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(WEBUI_DEFAULT_PORTS["view"], "--port"),
    open_browser: bool = typer.Option(True, "--open-browser/--no-open-browser"),
) -> None:
    """Browse project database metadata in a read-only Web UI."""
    _launch_webui(ctx, "view", project, db, host, port, open_browser)


@webui_app.command("analyze")
def webui_analyze(
    ctx: typer.Context,
    project: Optional[Path] = typer.Option(
        None, "--project", "-p",
        help="Project root or direct .nerd/project.toml; defaults to project discovery.",
    ),
    db: Optional[Path] = typer.Option(
        None, "--db", help="Database override; otherwise use project.toml or legacy discovery."
    ),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(WEBUI_DEFAULT_PORTS["analyze"], "--port"),
    open_browser: bool = typer.Option(True, "--open-browser/--no-open-browser"),
) -> None:
    """Interactively compare probing modification rates and time courses."""
    _launch_webui(ctx, "analyze", project, db, host, port, open_browser)


def _deprecated(old: str, replacement: str) -> None:
    typer.echo("Deprecated: 'nerd %s' will be removed; use 'nerd %s'." % (old, replacement), err=True)


@app.command(hidden=True)
def submit(
    ctx: typer.Context,
    workflow: RunStep = typer.Argument(...),
    config_path: Path = typer.Argument(
        ..., exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True
    ),
    profile: Optional[str] = typer.Option(None, "--profile", "-p"),
    db: Optional[Path] = typer.Option(None, "--db"),
    project: Optional[Path] = typer.Option(None, "--project"),
):
    """Deprecated compatibility wrapper for run --detach."""
    _deprecated("submit", "run WORKFLOW CONFIG --detach")
    _submit_handler(ctx, workflow, config_path, profile, db, project)


@app.command("ls", hidden=True)
def legacy_ls(
    ctx: typer.Context,
    label: Optional[str] = typer.Option(None, "--label", "-l"),
    db: Optional[Path] = typer.Option(None, "--db"),
    project: Optional[Path] = typer.Option(None, "--project"),
):
    """Deprecated compatibility wrapper for task list."""
    _deprecated("ls", "task list")
    _list_handler(ctx, label, None, None, 50, db, project)


@app.command("status")
def status(
    ctx: typer.Context,
    db: Optional[Path] = typer.Option(None, "--db", help="Existing project database."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
):
    """Show QC status: reaction groups by step, and NMR fits."""
    from nerd.reporting.status import project_status, render_status

    if json_output:
        _set_json_logging(ctx)
    conn = _open_existing(ctx, db, project, "Status")
    try:
        data = project_status(conn)
        data["database"] = str(Path(conn.execute("PRAGMA database_list").fetchone()[2]).resolve())
    except Exception as exc:
        typer.echo("Status failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    finally:
        conn.close()
    if json_output:
        typer.echo(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        typer.echo(render_status(data), nl=False)


@app.command("logs", hidden=True)
def scheduler_logs(
    ctx: typer.Context,
    task_id: int = typer.Argument(..., min=1),
    tail: int = typer.Option(100, "--tail", "-n", min=0),
    db: Optional[Path] = typer.Option(None, "--db"),
    project: Optional[Path] = typer.Option(None, "--project"),
):
    """Deprecated compatibility wrapper for task logs."""
    _deprecated("logs", "task logs")
    _logs_handler(ctx, task_id, tail, db, project)


def _legacy_action(name: str, replacement: str, grouped_command: Callable):
    def command(
        ctx: typer.Context,
        task_id: int = typer.Argument(..., min=1),
        db: Optional[Path] = typer.Option(None, "--db"),
        project: Optional[Path] = typer.Option(None, "--project"),
    ):
        _deprecated(name, replacement)
        grouped_command(ctx, task_id, db, project)

    command.__name__ = name
    command.__doc__ = "Deprecated compatibility wrapper for %s." % replacement
    app.command(name, hidden=True)(command)


_legacy_action("cancel", "task cancel", task_cancel)
_legacy_action("collect", "task collect", task_collect)
_legacy_action("retry", "task retry", task_retry)


@app.command("prepare-image", hidden=True)
def legacy_prepare_image(
    ctx: typer.Context,
    config_path: Path = typer.Argument(
        ..., exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True
    ),
    profile: Optional[str] = typer.Option(None, "--profile", "-p"),
):
    """Deprecated compatibility wrapper for image prepare shapemapper."""
    _deprecated("prepare-image", "image prepare shapemapper")
    _prepare_shapemapper(
        config_path, profile, context=_command_context(ctx, None, None)
    )


if __name__ == "__main__":
    app()
