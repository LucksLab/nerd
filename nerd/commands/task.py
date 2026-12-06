"""``nerd task``: list, show, follow and manage your durable tasks."""

from __future__ import annotations

from datetime import datetime
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from nerd.commands.common import (
    JSON_OPTION, PROJECT_OPTION, emit_summary, fail, failure_summary, invocation, project_option,
    report_failure, set_json_logging, task_id_arg, workflow_arg,
)
from nerd.errors import NerdUserError
from nerd.reporting.summary import ArtifactReference, QCCheck, TaskIssue, TaskSummary, status_exit_code

#: JSON schema of `nerd task list --json`.
TASK_LIST_SCHEMA_VERSION = "2.0"

app = typer.Typer(no_args_is_help=True, help="Inspect and manage your durable tasks.")
task_app = app


# ---------------------------------------------------------------------------
# Task rows: what `nerd task` and `nerd run --detach` print
# ---------------------------------------------------------------------------
def _row_value(row: Mapping[str, Any], key: str, default: Any = None) -> Any:
    try:
        value = row[key]
    except (KeyError, IndexError):
        return default
    return default if value is None and default is not None else value


def _next_actions(row: Mapping[str, Any]) -> List[str]:
    task_id = row["task_id"]
    task_state = row["task_state"]
    attempt_state = _row_value(row, "scheduler_state")
    actions = ["nerd task logs %s" % task_id]
    if task_state in {"pending", "submitted", "running", "cancel_requested"}:
        actions.extend(["nerd task watch %s" % task_id, "nerd task cancel %s" % task_id])
    elif task_state == "awaiting_collection" or attempt_state == "scheduler_completed":
        actions.extend(["nerd task collect %s" % task_id, "nerd task wait %s --collect" % task_id])
    elif task_state in {"partial_success", "failed_qc", "failed", "cancelled"} or attempt_state in {
        "scheduler_failed", "submission_failed", "cancelled", "validation_failed"
    }:
        actions.append("nerd task retry %s" % task_id)
    return actions


def _seconds_between(start: Any, end: Any) -> Optional[float]:
    if not start or not end:
        return None
    try:
        return round((datetime.fromisoformat(str(end)) - datetime.fromisoformat(str(start))).total_seconds(), 6)
    except (TypeError, ValueError):
        return None


def _qc_checks(session: Any, task_id: str) -> List[QCCheck]:
    """The checks a task's ``qc.json`` records (none when it has no qc.json yet)."""
    from nerd.qc import checks_from_payload, load_qc_file
    from nerd.tasks.service import records_for

    try:
        path = records_for(session, task_id).artifacts(task_id).get("qc_json")
    except NerdUserError:
        return []
    return checks_from_payload(load_qc_file(path, task_id))


def _row_checks(session: Any, row: Mapping[str, Any]) -> List[QCCheck]:
    """QC checks recorded for a task (or each unit of a batch)."""
    children = _row_value(row, "children") or []
    if not children:
        return _qc_checks(session, str(row["task_id"]))
    checks: List[QCCheck] = []
    for child in children:
        unit = str(child.get("unit_label") or child.get("unit_key") or child["task_id"])
        for check in _qc_checks(session, str(child["task_id"])):
            check.item = "%s: %s" % (unit, check.item) if check.item else unit
            checks.append(check)
    return checks


def _task_summary(row: Mapping[str, Any], store: Optional[str] = None,
                  checks: Optional[List[QCCheck]] = None) -> TaskSummary:
    attempt_state = str(_row_value(row, "scheduler_state", ""))
    task_state = str(row["task_state"])
    status = {"pending": "queued"}.get(task_state, task_state)
    task_message = _row_value(row, "task_message")
    error = _row_value(row, "error") or task_message
    submitted = _row_value(row, "submitted_at") or _row_value(row, "task_started_at")
    started = _row_value(row, "scheduler_started_at")
    finished = _row_value(row, "scheduler_finished_at")
    collected = _row_value(row, "collected_at") or _row_value(row, "task_ended_at")
    attempt = _row_value(row, "try_index")
    metrics = {
        "attempt": int(attempt) if attempt is not None else None,
        "attempt_state": attempt_state,
        "executor": _row_value(row, "executor_profile"),
        "executor_type": _row_value(row, "executor_type"),
        "scheduler_id": _row_value(row, "scheduler_id"),
        "exit_code": _row_value(row, "exit_code"),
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
        artifacts.append(ArtifactReference("output_directory", str(output_dir)))
    for kind, path in sorted((_row_value(row, "artifacts") or {}).items()):
        artifacts.append(ArtifactReference(str(kind), str(path)))
    parent_counts = _row_value(row, "counts") or {}
    attempted = int(_row_value(row, "total_units", 1) or 1)
    ok = {"completed", "completed_with_warnings", "cached"}
    return TaskSummary(
        status=status, workflow=str(row["task_name"]), task_id=str(row["task_id"]),
        label=_row_value(row, "label"), plugin=_row_value(row, "tool"),
        version=_row_value(row, "tool_version"), started_at=started or submitted,
        ended_at=collected or finished, duration_seconds=_seconds_between(submitted, collected or finished),
        timings=timings,
        counts={"attempted": attempted,
                "succeeded": (sum(int(parent_counts.get(key, 0)) for key in ok)
                              if parent_counts else (1 if status in ok else 0)),
                "failed": (sum(int(parent_counts.get(key, 0)) for key in ("failed", "failed_qc", "cancelled"))
                           if parent_counts else (1 if status in {"failed", "cancelled", "failed_qc"} else 0)),
                "skipped": 0},
        metrics=metrics,
        failures=([TaskIssue("scheduler_error", str(error))]
                  if error and status in {"failed", "cancelled", "failed_qc"} else []),
        checks=list(checks or []),
        artifacts=artifacts, log_path=_row_value(row, "log_path"),
        store_path=store or _row_value(row, "store"), next_actions=_next_actions(row),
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
    return Text(value.replace("_", " "), style=_TASK_STATE_STYLES.get(value, ""))


def _details_table() -> Table:
    return Table.grid(padding=(0, 2))


def _render_next_actions(console: Console, row: Mapping[str, Any]) -> None:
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
    tally: Dict[str, int] = {}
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


def _render_paths(console: Console, row: Mapping[str, Any]) -> None:
    from nerd.tasks.records import StoreTaskRecords

    paths = _details_table()
    output_dir = _row_value(row, "output_dir")
    if output_dir:
        paths.add_row("[bold]Output[/bold]", str(output_dir))
    if not _row_value(row, "is_parent", False):
        try:
            paths.add_row("[bold]Local work[/bold]", str(StoreTaskRecords.job_spec(row).workdir))
        except (KeyError, TypeError, ValueError):
            pass
    remote_workdir = _row_value(row, "remote_workdir")
    if remote_workdir:
        paths.add_row("[bold]Remote work[/bold]", str(remote_workdir))
    log_path = _row_value(row, "log_path")
    if log_path:
        paths.add_row("[bold]Log[/bold]", str(log_path))
    for kind in ("qc_json", "report_html"):
        path = (_row_value(row, "artifacts") or {}).get(kind)
        if path:
            paths.add_row("[bold]%s[/bold]" % {"qc_json": "QC", "report_html": "Report"}[kind], str(path))
    store = _row_value(row, "store")
    if store:
        paths.add_row("[bold]Store[/bold]", str(store))
    if paths.row_count:
        console.print()
        console.print("[bold]Paths[/bold]")
        console.print(paths)


def _show_task_row(row: Mapping[str, Any], *, detailed: bool = False, no_color: bool = False,
                   checks: Optional[List[QCCheck]] = None) -> None:
    """Render concise, terminal-width-aware task lifecycle output."""
    console = _task_console(no_color=no_color)
    console.print("[bold]Task %s[/bold] · %s" % (row["task_id"], row["task_name"]), markup=True)
    console.print()

    if _row_value(row, "is_parent", False):
        counts = _row_value(row, "counts", {}) or {}
        total = int(_row_value(row, "total_units", 0) or 0)
        completed = sum(int(counts.get(key, 0)) for key in ("completed", "completed_with_warnings", "cached"))
        failed = sum(int(counts.get(key, 0)) for key in ("failed", "failed_qc", "cancelled"))
        summary = _details_table()
        summary.add_row("[bold]Status[/bold]", _state_text(row["task_state"]))
        summary.add_row("[bold]Progress[/bold]", "%s/%s complete · %s failed" % (completed, total, failed))
        console.print(summary)
        console.print()
        children = Table(box=None, pad_edge=False, header_style="bold", show_lines=False)
        children.add_column("UNIT", max_width=38, overflow="ellipsis", no_wrap=True)
        children.add_column("STATE", no_wrap=True)
        children.add_column("TASK", no_wrap=True)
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
            _render_paths(console, row)
        _render_next_actions(console, row)
        return

    summary = _details_table()
    summary.add_row("[bold]Status[/bold]", _state_text(row["task_state"]))
    scheduler_id = _row_value(row, "scheduler_id") or "-"
    executor = str(_row_value(row, "executor_profile") or "-")
    executor_type = _row_value(row, "executor_type")
    if scheduler_id != "-":
        if executor_type == "ssh_slurm":
            scheduler_label = "Slurm job %s" % scheduler_id
        elif executor_type == "controller":
            scheduler_label = "process %s" % scheduler_id
        else:
            scheduler_label = "job %s" % scheduler_id
        executor = "%s · %s" % (executor, scheduler_label)
    summary.add_row("[bold]Executor[/bold]", executor)
    summary.add_row("[bold]Attempt[/bold]", str(_row_value(row, "try_index") or "-"))
    unit = _row_value(row, "unit_label") or _row_value(row, "unit_key")
    if unit:
        summary.add_row("[bold]Work unit[/bold]", str(unit))
    if _row_value(row, "exit_code") is not None:
        summary.add_row("[bold]Exit code[/bold]", str(row["exit_code"]))
    error = _row_value(row, "error") or _row_value(row, "task_message")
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
        _render_paths(console, row)
    _render_next_actions(console, row)


# ---------------------------------------------------------------------------
# nerd task
# ---------------------------------------------------------------------------
def _open_session(ctx: typer.Context, project: Optional[Path], failure: str):
    from nerd.tasks.session import open_session

    try:
        return open_session(project_option(ctx, project))
    except (Exception, SystemExit) as exc:
        fail(ctx, "%s failed" % failure, exc)


def _action_handler(
    ctx: typer.Context, task_id: str, project: Optional[Path], action: Any, failure: str, *,
    detailed: bool = False, json_output: bool = False, status_exit: bool = False,
) -> None:
    """Run a lifecycle action and render the task.

    With ``status_exit`` the process exit code reports the task's status the
    same way 'nerd run' does (0 ok, 1 failed, 2 partial, 3 QC warnings).
    """
    from nerd.tasks import service

    if json_output:
        set_json_logging(ctx)
    session = _open_session(ctx, project, failure)
    code = 0
    try:
        action(session, task_id)
        row = service.show_task(session, task_id, refresh=False)
        checks = _row_checks(session, row)
        if json_output:
            emit_summary(_task_summary(row, checks=checks), True)
        else:
            _show_task_row(row, detailed=detailed, no_color=invocation(ctx).get("no_color", False),
                           checks=checks)
        if status_exit:
            code = status_exit_code(str(row["task_state"]))
    except Exception as exc:
        if json_output:
            emit_summary(failure_summary("task_%s" % failure.lower(), exc, started=time.monotonic()), True)
        else:
            report_failure(ctx, "%s failed" % failure, exc)
        raise typer.Exit(code=1)
    finally:
        session.close()
    if code:
        raise typer.Exit(code=code)


_TASK_ID = typer.Argument(..., metavar="TASK_ID", callback=task_id_arg, help="Task ID (tsk_...).")


@task_app.command("list")
def task_list(
    ctx: typer.Context,
    label: Optional[str] = typer.Option(None, "--label", "-l", help="Filter by label."),
    state: Optional[str] = typer.Option(None, "--state", "-s", help="Filter by task state."),
    workflow: Optional[str] = typer.Option(None, "--workflow", "--task", "-w", help="Filter by workflow."),
    limit: int = typer.Option(50, "--limit", min=1, help="Maximum tasks to show."),
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
    no_refresh: bool = typer.Option(False, "--no-refresh", help="Show stored state without contacting executors."),
):
    """List your durable tasks, newest first (the owner also sees create tasks)."""
    from nerd.tasks import service

    name = workflow_arg(workflow)
    if json_output:
        set_json_logging(ctx)
    session = _open_session(ctx, project, "List")
    try:
        rows = service.list_tasks(session, label=label, state=state, task_name=name, limit=limit,
                                  refresh=not no_refresh)
    except Exception as exc:
        fail(ctx, "List failed", exc)
    finally:
        session.close()
    if json_output:
        payload = {
            "schema_version": TASK_LIST_SCHEMA_VERSION,
            "tasks": [{
                "task_id": row["id"], "workflow": row["task_name"], "label": row["label"],
                "status": row["state"], "owner": row["owner"], "attempt": row["try_index"],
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


@task_app.command("show")
def task_show(
    ctx: typer.Context,
    task_id: str = _TASK_ID,
    project: Optional[Path] = PROJECT_OPTION,
    details: bool = typer.Option(False, "--details", help="Show internal identifiers and filesystem paths."),
    json_output: bool = JSON_OPTION,
):
    """Reconcile and show task status and next actions."""
    from nerd.tasks import service

    _action_handler(ctx, task_id, project, service.reconcile, "Show", detailed=details,
                    json_output=json_output, status_exit=True)


@task_app.command("logs")
def task_logs(
    ctx: typer.Context,
    task_id: str = _TASK_ID,
    tail: int = typer.Option(100, "--tail", "-n", min=0, help="Number of lines to show."),
    project: Optional[Path] = PROJECT_OPTION,
    unit: Optional[str] = typer.Option(None, "--unit", help="Work-unit key or label for a batch task."),
    failed_only: bool = typer.Option(False, "--failed", help="Show logs only for failed work units."),
):
    """Read logs for the latest task attempt."""
    from nerd.tasks import service

    session = _open_session(ctx, project, "Logs")
    try:
        typer.echo(service.logs(session, task_id, tail, unit, failed_only))
    except Exception as exc:
        fail(ctx, "Logs failed", exc)
    finally:
        session.close()


@task_app.command("wait")
def task_wait(
    ctx: typer.Context,
    task_id: str = _TASK_ID,
    collect: bool = typer.Option(False, "--collect", help="Collect successful output before returning."),
    poll_interval: float = typer.Option(1.0, "--poll-interval", min=0.05, help="Seconds between checks."),
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Wait for scheduling to finish; optionally collect successful output."""
    from nerd.tasks import service

    def action(session: Any, ident: str) -> Any:
        return service.wait(session, ident, collect_outputs=collect, poll_interval=poll_interval)

    _action_handler(ctx, task_id, project, action, "Wait", json_output=json_output, status_exit=True)


@task_app.command("watch")
def task_watch(
    ctx: typer.Context,
    task_id: str = _TASK_ID,
    collect: bool = typer.Option(False, "--collect", help="Collect successful work units as they finish."),
    poll_interval: float = typer.Option(2.0, "--poll-interval", min=0.05, help="Seconds between checks."),
    project: Optional[Path] = PROJECT_OPTION,
):
    """Watch scheduler progress in the foreground without owning the remote jobs."""
    from nerd.scheduler.lifecycle import TERMINAL_TASK_STATES
    from nerd.tasks import service

    session = _open_session(ctx, project, "Watch")
    last_signature = None

    def display(row: Mapping[str, Any]) -> None:
        nonlocal last_signature
        children = _row_value(row, "children", []) or []
        signature = (row["task_state"], tuple(
            (child["task_id"], child["task_state"], child.get("scheduler_state")) for child in children))
        if signature == last_signature:
            return
        if last_signature is not None:
            typer.echo("")
        checks = _row_checks(session, row) if row["task_state"] in TERMINAL_TASK_STATES else None
        _show_task_row(row, no_color=invocation(ctx).get("no_color", False), checks=checks)
        last_signature = signature

    try:
        row = service.watch(session, task_id, collect_outputs=collect, poll_interval=poll_interval,
                            on_update=display)
    except KeyboardInterrupt:
        typer.echo("\nStopped watching; remote jobs continue running.", err=True)
        raise typer.Exit(code=130)
    except Exception as exc:
        fail(ctx, "Watch failed", exc)
    finally:
        session.close()
    counts = _row_value(row, "counts", {}) or {}
    code = status_exit_code(str(row["task_state"]))
    if code == 0 and int(counts.get("failed", 0)) > 0:
        code = 2
    if code:
        raise typer.Exit(code=code)


def _lifecycle_command(name: str, help_text: str):
    def command(
        ctx: typer.Context,
        task_id: str = _TASK_ID,
        project: Optional[Path] = PROJECT_OPTION,
        json_output: bool = JSON_OPTION,
    ):
        from nerd.tasks import service

        _action_handler(ctx, task_id, project, getattr(service, name), name.title(),
                        json_output=json_output, status_exit=(name == "collect"))

    command.__name__ = "task_%s" % name
    command.__doc__ = help_text
    task_app.command(name)(command)
    return command


task_cancel = _lifecycle_command("cancel", "Request cancellation of a task.")
task_collect = _lifecycle_command("collect", "Collect a finished job's output and record its results.")
task_retry = _lifecycle_command("retry", "Retry a failed or cancelled task.")
