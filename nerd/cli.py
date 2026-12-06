"""Command-line interface for NERD, powered by Typer.

Every command reads or writes a project's 0.3 stores: the owner's inputs
store (``.nerd/inputs.sqlite``) and each person's results file
(``.nerd/results/<netid>.sqlite``). Tasks run through
:mod:`nerd.tasks.service`; reads go through :mod:`nerd.read`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import enum
import json
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Dict, List, Mapping, Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table
from rich.text import Text

from nerd import specs
from nerd.configuration import (
    ConfigValidationError, redact, resolve_config, resolved_view, validate_config, write_template,
)
from nerd.errors import ConfigError, NerdUserError
from nerd.project import ContextResolutionError, ProjectConfig, ProjectConfigError, ProjectContext
from nerd.reporting.summary import (
    ArtifactReference, QCCheck, TaskIssue, TaskSummary, render_human, render_json, status_exit_code,
    summary_exit_code,
)
from nerd.utils.config import output_dir_for
from nerd.utils.hashing import config_hash
from nerd.utils.logging import setup_logger


#: Errors shown as one line plus a hint, never with a traceback.
_USER_ERRORS = (NerdUserError, FileNotFoundError, yaml.YAMLError, SystemExit)
#: JSON schema of `nerd task list --json`.
TASK_LIST_SCHEMA_VERSION = "2.0"


app = typer.Typer(
    no_args_is_help=True,
    help="NERD: A toolkit for quantitative analysis of RNA reactivity, energetics, and kinetics.",
    context_settings={"help_option_names": ["-h", "--help"]},
)
task_app = typer.Typer(no_args_is_help=True, help="Inspect and manage your durable tasks.")
plugin_app = typer.Typer(no_args_is_help=True, help="Advanced scientific plugin maintenance.")
plugin_doctor_app = typer.Typer(no_args_is_help=True, help="Check plugin readiness.")
image_app = typer.Typer(no_args_is_help=True, help="Inspect and prepare immutable tool images.")
db_app = typer.Typer(no_args_is_help=True, help="Describe and check the project's store files (read-only).")
config_app = typer.Typer(no_args_is_help=True, help="Create, validate, and inspect analysis configs.")
webui_app = typer.Typer(no_args_is_help=True, help="Build sample sheets, browse inputs, or analyze results in the Web UI.")
export_app = typer.Typer(no_args_is_help=True, help="Export results as CSV (the most recent usable result of each subject).")

WEBUI_DEFAULT_PORTS = {
    "analyze": 8420,
    "create": 8421,
    "edit": 8422,
    "view": 8423,
}


class ContainerPlugin(str, enum.Enum):
    shapemapper = "shapemapper"


WORKFLOW_SUMMARIES: Dict[str, str] = {name: spec.summary for name, spec in specs.WORKFLOW_SPECS.items()}


def _workflow_epilog() -> str:
    """Render the workflow list shown in 'nerd run' help.

    Rich collapses single newlines in an epilog, so each line is its own
    paragraph and no column padding is used: the text stays readable at any
    terminal width.
    """
    lines = ["Workflows:"]
    lines.extend("%s - %s" % (name, summary) for name, summary in WORKFLOW_SUMMARIES.items())
    lines.append("Aliases: %s." % ", ".join("%s runs %s" % item for item in sorted(specs.ALIASES.items())))
    lines.append("Run 'nerd run WORKFLOW CONFIG_PATH' to execute a workflow, or add "
                 "--detach to submit it as a durable task and return immediately.")
    return "\n\n".join(lines)


def _workflow(value: Optional[str]) -> Optional[str]:
    """A workflow argument: aliases resolve; an unknown or 0.2 name exits 2 with one line and a hint."""
    if value is None:
        return None
    try:
        return specs.workflow_name(value)
    except ConfigError as exc:
        typer.echo("Error: %s" % exc, err=True)
        if exc.hint:
            typer.echo("hint: %s" % exc.hint, err=True)
        raise typer.Exit(code=2)


def _task_id(value: Optional[str]) -> Optional[str]:
    """A ``tsk_`` task ID; 0.2's integer IDs exit 2 with a hint."""
    if value is None:
        return None
    text = str(value).strip()
    if not text.startswith("tsk_"):
        typer.echo("Error: %r is not a task ID; task IDs look like tsk_0193... (0.2's numbers are gone)."
                   % text, err=True)
        typer.echo("hint: Run `nerd task list` to see your tasks and their IDs.", err=True)
        raise typer.Exit(code=2)
    return text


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
    project: Optional[Path] = typer.Option(None, "--project", help="Project root or direct .nerd/project.toml path."),
    log_file: Optional[Path] = typer.Option(None, "--log-file", help="Write NERD logs to this file."),
):
    """Initialize invocation-scoped project and logging context."""
    ctx.obj = {
        "project_context": ProjectContext(project=project),
        "verbose": verbose,
        "log_file": log_file, "quiet": quiet, "no_color": no_color,
    }
    setup_logger(logfile=log_file, verbose=verbose, quiet=quiet, no_color=no_color)


def _invocation_context(ctx: Optional[typer.Context]) -> dict:
    if ctx is not None and isinstance(ctx.obj, dict):
        return ctx.obj
    return {"project_context": ProjectContext(), "verbose": False, "log_file": None,
            "quiet": False, "no_color": False}


def _command_context(ctx: typer.Context, project: Optional[Path] = None) -> ProjectContext:
    return _invocation_context(ctx)["project_context"].with_overrides(project=project)


def _project_option(ctx: typer.Context, project: Optional[Path]) -> Optional[Path]:
    """The --project given to the command, else to nerd itself, else None (discover)."""
    return project or _invocation_context(ctx)["project_context"].project


def _resolve_project(ctx: typer.Context, project: Optional[Path]) -> ProjectConfig:
    return _command_context(ctx, project).resolve_project(required=True)


def _emit_summary(summary: TaskSummary, json_output: bool = False) -> None:
    typer.echo(render_json(summary) if json_output else render_human(summary), nl=False)


def _set_json_logging(ctx: typer.Context) -> None:
    invocation = _invocation_context(ctx)
    setup_logger(logfile=invocation.get("log_file"), verbose=invocation.get("verbose", False),
                 quiet=invocation.get("quiet", False), no_color=invocation.get("no_color", False),
                 json_mode=True)


def _utc_text(moment: datetime) -> str:
    """A UTC time as the stores write it: 2026-12-05T10:00:00.123Z."""
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (moment.microsecond // 1000)


def _failure_summary(workflow: str, exc: BaseException, *, started: float,
                     store_path: Optional[str] = None) -> TaskSummary:
    duration = round(time.monotonic() - started, 6)
    ended_at = datetime.now(timezone.utc)
    return TaskSummary(
        status="failed", workflow=workflow,
        started_at=_utc_text(ended_at - timedelta(seconds=duration)),
        ended_at=_utc_text(ended_at), duration_seconds=duration,
        counts={"attempted": 1, "succeeded": 0, "failed": 1, "skipped": 0},
        failures=[TaskIssue("execution_failed", str(exc))],
        store_path=store_path,
    )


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


def _fail(ctx: typer.Context, prefix: str, exc: BaseException, *, code: int = 1) -> None:
    _report_failure(ctx, prefix, exc)
    raise typer.Exit(code=code)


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
# nerd run
# ---------------------------------------------------------------------------

def _render_plan(plan: Mapping[str, Any]) -> str:
    """A dry run's plan as text: what would be selected, skipped, run or imported."""
    lines: List[str] = []
    if "inputs" in plan:  # create
        report = plan["inputs"]
        lines.append("create (dry run): nothing was written")
        lines.append("store: %s" % report.get("store"))
        lines.append("lab: %s" % (report.get("lab") or "none (built-in probes only)"))
        for table, counts in sorted((report.get("counts") or {}).items()):
            if isinstance(counts, Mapping) and any(counts.values()):
                lines.append("  %-22s %s" % (table, ", ".join("%s=%s" % kv for kv in sorted(counts.items()))))
        derived = plan.get("derived_samples")
        if derived:
            lines.append("  %-22s %s" % ("derived_samples", ", ".join(
                "%s=%s" % kv for kv in sorted((derived.get("counts") or {}).items()))))
        issues = list(report.get("issues") or []) + list((derived or {}).get("issues") or [])
        for issue in issues:
            where = issue.get("line") or issue.get("message")
            lines.append("%s  %s" % ("ERROR" if issue.get("severity") == "error" else "WARN ", where))
            if issue.get("hint") and issue.get("severity") == "error":
                lines.append("       hint: %s" % issue["hint"])
        errors = sum(1 for issue in issues if issue.get("severity") == "error")
        lines.append("%d error(s), %d warning(s)" % (errors, len(issues) - errors))
        return "\n".join(lines) + "\n"
    units = list(plan.get("units") or [])
    lines.append("%s (dry run, label %s, as %s): nothing was written" % (
        plan.get("workflow"), plan.get("label"), plan.get("person")))
    lines.append("results file: %s" % plan.get("results_file"))
    cached = [u for u in units if u.get("existing_result")]
    lines.append("units: %d selected, %d with an identical result (cache hits)" % (len(units), len(cached)))
    for unit in units:
        state = "cached %s" % unit["existing_result"] if unit.get("existing_result") else "would run"
        detail = unit.get("detail")
        extra = ""
        if isinstance(detail, Mapping):
            # The label is already on the line; repeating it as a value is noise.
            shown = ["%s=%s" % (key, value) for key, value in detail.items()
                     if not isinstance(value, (dict, list, tuple)) and str(value) != str(unit.get("label"))][:6]
            extra = "  (%s)" % ", ".join(shown) if shown else ""
        elif detail:
            extra = "  (%s)" % detail
        lines.append("  %s %s: %s%s" % (unit.get("subject_kind"), unit.get("label"), state, extra))
        for note in unit.get("notes") or []:
            lines.append("      note: %s" % note)
    for skipped in plan.get("skipped") or []:
        lines.append("  skipped %s: %s" % (skipped.get("label"), skipped.get("reason")))
    for note in plan.get("notes") or []:
        lines.append("note: %s" % note)
    for item in plan.get("work_units") or []:
        lines.append("work unit %s: %d sample(s)" % (item.get("label") or item.get("key"), item.get("units", 0)))
    commands = plan.get("commands") or []
    if commands:
        lines.append("commands:")
        lines.extend("  %s" % command for command in commands)
    for failure in plan.get("unprepared") or []:
        lines.append("not ready: %s" % (failure.get("message") if isinstance(failure, Mapping) else failure))
    return "\n".join(lines) + "\n"


def _sheet_source(workflow: str, config_path: Path, label: Optional[str], detach: bool):
    """(config, task_kwargs): a sheet becomes an in-memory create config; a YAML stays a path.

    Exits 2 for a sheet given to another workflow, a sheet with --detach,
    or --label with a YAML config.
    """
    from nerd.samples import is_sheet_path, sheet_run_config

    if not is_sheet_path(config_path):
        if label is not None:
            typer.echo("--label is only used when CONFIG_PATH is a sample sheet (CSV/TSV).", err=True)
            raise typer.Exit(code=2)
        return config_path, None
    if workflow != "create":
        typer.echo("Only 'nerd run create' accepts a sample sheet; %s needs a YAML config." % workflow, err=True)
        raise typer.Exit(code=2)
    if detach:
        typer.echo("--detach needs a YAML config; write one with "
                   "'run: {label: ...}' and 'create: {samples: %s}'." % config_path.name, err=True)
        raise typer.Exit(code=2)
    from nerd.inputs import load_sheet_inputs

    # The sheet's rows go to the create task as they are read for the
    # inputs import (inputs_from_sheet), so the CLI, the web UI and
    # `nerd samples check` agree on every column.
    return sheet_run_config(config_path, label), {"inputs": load_sheet_inputs(config_path), "origin": config_path}


def _run_log(ctx: typer.Context, cfg: Any, json_output: bool) -> Optional[Path]:
    """Start the run's log file (unless --log-file named one) and return its path."""
    invocation = _invocation_context(ctx)
    if invocation.get("log_file") is not None:
        return Path(invocation["log_file"])
    log_dir = output_dir_for(cfg) / "run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    selected = log_dir / ("%s__cfg-%s.log" % (datetime.now().strftime("%Y-%m-%dT%H-%M-%S"), config_hash(cfg)))
    setup_logger(logfile=selected, verbose=invocation.get("verbose", False),
                 quiet=invocation.get("quiet", False), no_color=invocation.get("no_color", False),
                 json_mode=json_output)
    return selected


@app.command(epilog=_workflow_epilog())
def run(
    ctx: typer.Context,
    workflow: Optional[str] = typer.Argument(
        None, metavar="WORKFLOW", show_default=False,
        help="Workflow to run; see the list below."
    ),
    config_path: Optional[Path] = typer.Argument(
        None, metavar="CONFIG_PATH", exists=True, file_okay=True, dir_okay=False,
        readable=True, resolve_path=True, show_default=False,
        help="Run configuration file (or, for create, a sample sheet CSV/TSV)."
    ),
    detach: bool = typer.Option(False, "--detach", help="Submit a durable task and return without waiting."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile used with --detach."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only the JSON result to stdout."),
    label: Optional[str] = typer.Option(
        None, "--label", help="run.label for 'nerd run create SHEET.csv' (default: the sheet's file stem)."),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Validate the config and show what would be selected; write nothing.",
    ),
):
    """Run a workflow synchronously or submit it with --detach."""
    if workflow is None or config_path is None:
        # Guide instead of erroring, like the command groups do. A bare 'nerd run'
        # is a request for help (exit 0); a half-typed invocation is incomplete.
        typer.echo(ctx.get_help())
        raise typer.Exit(code=0 if workflow is None and config_path is None else 2)
    name = _workflow(workflow)
    if profile and not detach:
        typer.echo("--profile is only supported with --detach.", err=True)
        raise typer.Exit(code=2)
    if dry_run and detach:
        typer.echo("--dry-run cannot be combined with --detach.", err=True)
        raise typer.Exit(code=2)
    config, task_kwargs = _sheet_source(name, config_path, label, detach)
    _run_command(ctx, name, config, task_kwargs, detach=detach, profile=profile,
                 project=_project_option(ctx, project), json_output=json_output, dry_run=dry_run)


def _run_command(ctx: typer.Context, name: str, config: Any, task_kwargs: Optional[Dict[str, Any]], *,
                 detach: bool, profile: Optional[str], project: Optional[Path], json_output: bool,
                 dry_run: bool) -> None:
    from nerd.tasks import service
    from nerd.tasks.session import open_session

    started = time.monotonic()
    if json_output:
        _set_json_logging(ctx)
    log_path = None
    try:
        # Check the whole config first (sections, run.label, executors, QC
        # thresholds), so nothing is claimed or written for a bad one.
        cfg, _ = resolve_config(config, context=ProjectContext(project=project), executor=profile)
        validate_config(cfg, workflow=name, check_inputs=False)
        if detach:
            outcome = service.submit_task(name, config, executor=profile, project=project,
                                          task_kwargs=task_kwargs)
        else:
            if not dry_run:
                # Find the project before the run log is created, so a run
                # outside any project fails without writing anything.
                ProjectContext(project=project).resolve_project(
                    config_path=getattr(cfg, "source_path", None), required=True)
                log_path = _run_log(ctx, cfg, json_output)
            outcome = service.run_task(name, config, dry_run=dry_run, project=project, task_kwargs=task_kwargs)
    except (Exception, SystemExit) as exc:
        _report_failure(ctx, "Submission failed" if detach else "Run failed", exc, json_output=json_output)
        if json_output:
            _emit_summary(_failure_summary(name, exc, started=started), True)
        raise typer.Exit(code=1)
    if outcome.status == "dry_run":
        if json_output:
            typer.echo(json.dumps(dict(outcome.to_dict(), schema_version="2.0"), indent=2, ensure_ascii=False,
                                  default=str))
        else:
            typer.echo(_render_plan(outcome.plan or {}), nl=False)
        return
    if detach:
        session = open_session(project, config_path=getattr(config, "source_path", None) or config)
        try:
            row = service.show_task(session, str(outcome.task_id), refresh=False)
            checks = _row_checks(session, row)
        finally:
            session.close()
        if json_output:
            _emit_summary(_task_summary(row, checks=checks), True)
        else:
            _show_task_row(row, no_color=_invocation_context(ctx).get("no_color", False), checks=checks)
        code = status_exit_code(str(row["task_state"]))
    else:
        summary = outcome.summary
        if summary is None:
            summary = TaskSummary(status=outcome.status, workflow=name, task_id=outcome.task_id,
                                  store_path=str(outcome.store) if outcome.store else None)
        if log_path is not None:
            summary.log_path = str(log_path)
        _emit_summary(summary, json_output)
        code = summary_exit_code(summary)
    if code:
        raise typer.Exit(code=code)


# ---------------------------------------------------------------------------
# nerd task
# ---------------------------------------------------------------------------

def _open_session(ctx: typer.Context, project: Optional[Path], failure: str):
    from nerd.tasks.session import open_session

    try:
        return open_session(_project_option(ctx, project))
    except (Exception, SystemExit) as exc:
        _fail(ctx, "%s failed" % failure, exc)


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
        _set_json_logging(ctx)
    session = _open_session(ctx, project, failure)
    code = 0
    try:
        action(session, task_id)
        row = service.show_task(session, task_id, refresh=False)
        checks = _row_checks(session, row)
        if json_output:
            _emit_summary(_task_summary(row, checks=checks), True)
        else:
            _show_task_row(row, detailed=detailed, no_color=_invocation_context(ctx).get("no_color", False),
                           checks=checks)
        if status_exit:
            code = status_exit_code(str(row["task_state"]))
    except Exception as exc:
        if json_output:
            _emit_summary(_failure_summary("task_%s" % failure.lower(), exc, started=time.monotonic()), True)
        else:
            _report_failure(ctx, "%s failed" % failure, exc)
        raise typer.Exit(code=1)
    finally:
        session.close()
    if code:
        raise typer.Exit(code=code)


_TASK_ID = typer.Argument(..., metavar="TASK_ID", callback=_task_id, help="Task ID (tsk_...).")
_PROJECT = typer.Option(None, "--project", help="Project directory.")
_JSON = typer.Option(False, "--json", help="Write only JSON to stdout.")


@task_app.command("list")
def task_list(
    ctx: typer.Context,
    label: Optional[str] = typer.Option(None, "--label", "-l", help="Filter by label."),
    state: Optional[str] = typer.Option(None, "--state", "-s", help="Filter by task state."),
    workflow: Optional[str] = typer.Option(None, "--workflow", "--task", "-w", help="Filter by workflow."),
    limit: int = typer.Option(50, "--limit", min=1, help="Maximum tasks to show."),
    project: Optional[Path] = _PROJECT,
    json_output: bool = _JSON,
    no_refresh: bool = typer.Option(False, "--no-refresh", help="Show stored state without contacting executors."),
):
    """List your durable tasks, newest first (the owner also sees create tasks)."""
    from nerd.tasks import service

    name = _workflow(workflow)
    if json_output:
        _set_json_logging(ctx)
    session = _open_session(ctx, project, "List")
    try:
        rows = service.list_tasks(session, label=label, state=state, task_name=name, limit=limit,
                                  refresh=not no_refresh)
    except Exception as exc:
        _fail(ctx, "List failed", exc)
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
    project: Optional[Path] = _PROJECT,
    details: bool = typer.Option(False, "--details", help="Show internal identifiers and filesystem paths."),
    json_output: bool = _JSON,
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
    project: Optional[Path] = _PROJECT,
    unit: Optional[str] = typer.Option(None, "--unit", help="Work-unit key or label for a batch task."),
    failed_only: bool = typer.Option(False, "--failed", help="Show logs only for failed work units."),
):
    """Read logs for the latest task attempt."""
    from nerd.tasks import service

    session = _open_session(ctx, project, "Logs")
    try:
        typer.echo(service.logs(session, task_id, tail, unit, failed_only))
    except Exception as exc:
        _fail(ctx, "Logs failed", exc)
    finally:
        session.close()


@task_app.command("wait")
def task_wait(
    ctx: typer.Context,
    task_id: str = _TASK_ID,
    collect: bool = typer.Option(False, "--collect", help="Collect successful output before returning."),
    poll_interval: float = typer.Option(1.0, "--poll-interval", min=0.05, help="Seconds between checks."),
    project: Optional[Path] = _PROJECT,
    json_output: bool = _JSON,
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
    project: Optional[Path] = _PROJECT,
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
        _show_task_row(row, no_color=_invocation_context(ctx).get("no_color", False), checks=checks)
        last_signature = signature

    try:
        row = service.watch(session, task_id, collect_outputs=collect, poll_interval=poll_interval,
                            on_update=display)
    except KeyboardInterrupt:
        typer.echo("\nStopped watching; remote jobs continue running.", err=True)
        raise typer.Exit(code=130)
    except Exception as exc:
        _fail(ctx, "Watch failed", exc)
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
        project: Optional[Path] = _PROJECT,
        json_output: bool = _JSON,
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


# ---------------------------------------------------------------------------
# Plugin and image readiness
# ---------------------------------------------------------------------------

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
    if str(block.get("plugin", "shapemapper")).lower() != "shapemapper":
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
        typer.echo("%s  %s: %s" % ("OK" if check["ok"] else "NOT READY", check["name"], check["message"]))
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
        artifacts=([ArtifactReference("sif", str(result.sif_path), exists=True)] if result.sif_path else []),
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
        spec, executor_profile, tool_cfg = _container_cli_context(config_path, profile, context,
                                                                  allow_native=allow_native)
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


_CONFIG_FILE = typer.Argument(..., exists=True, file_okay=True, dir_okay=False, readable=True,
                              resolve_path=True, help="ShapeMapper run configuration file.")


@plugin_doctor_app.command("shapemapper")
def plugin_doctor_shapemapper(
    ctx: typer.Context,
    config_path: Path = _CONFIG_FILE,
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile."),
    json_output: bool = _JSON,
):
    """Check ShapeMapper runtime and immutable-image (or native binary) readiness."""
    _inspect_shapemapper(config_path, profile, json_output, _command_context(ctx), allow_native=True)


@image_app.command("inspect")
def image_inspect(
    ctx: typer.Context,
    plugin: ContainerPlugin = typer.Argument(..., help="Containerized plugin."),
    config_path: Path = _CONFIG_FILE,
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile."),
    json_output: bool = _JSON,
):
    """Inspect an immutable plugin image without preparing it."""
    _inspect_shapemapper(config_path, profile, json_output, _command_context(ctx))


@image_app.command("prepare")
def image_prepare(
    ctx: typer.Context,
    plugin: ContainerPlugin = typer.Argument(..., help="Containerized plugin."),
    config_path: Path = _CONFIG_FILE,
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile."),
    json_output: bool = _JSON,
):
    """Prepare and smoke-test an immutable plugin image."""
    _prepare_shapemapper(config_path, profile, json_output, _command_context(ctx))


# ---------------------------------------------------------------------------
# Reading a project: status, query, db, export
# ---------------------------------------------------------------------------

def _open_reader(ctx: typer.Context, project: Optional[Path], failure: str):
    """(project root, a read-only reader over every store file), or exit 1 with one line and a hint."""
    from nerd.read import open_project_reader

    try:
        root = _resolve_project(ctx, project).root
        return root, open_project_reader(root)
    except (Exception, SystemExit) as exc:
        _fail(ctx, "%s failed" % failure, exc)


@app.command("status")
def status(
    ctx: typer.Context,
    group: Optional[List[str]] = typer.Option(None, "--group", "-g", help="Only these reaction groups (labels)."),
    owner: Optional[str] = typer.Option(None, "--owner", help="Only this person's results."),
    project: Optional[Path] = _PROJECT,
    json_output: bool = _JSON,
):
    """Show QC status: reaction groups by step, and NMR reactions."""
    from nerd.read import Selection, render_status, status_matrix

    if json_output:
        _set_json_logging(ctx)
    root, conn = _open_reader(ctx, project, "Status")
    try:
        selection = Selection.of(owner=owner) if owner else None
        matrix = status_matrix(conn, selection, groups=group or None)
        data = dict(matrix.to_dict(), project_root=str(root))
    except Exception as exc:
        _fail(ctx, "Status failed", exc)
    finally:
        conn.close()
    if json_output:
        typer.echo(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    else:
        render_status(matrix, Console(no_color=_invocation_context(ctx).get("no_color", False)))


@app.command("query")
def query(
    ctx: typer.Context,
    sql: str = typer.Argument(..., help="One SELECT or WITH statement."),
    limit: int = typer.Option(1000, "--limit", min=1, help="Maximum rows to return."),
    json_output: bool = typer.Option(False, "--json", help="Write rows as JSON to stdout."),
    csv_output: bool = typer.Option(False, "--csv", help="Write rows as CSV to stdout."),
    project: Optional[Path] = _PROJECT,
):
    """Run one read-only SQL query across the project's store files.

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
        _set_json_logging(ctx)
    _, conn = _open_reader(ctx, project, "Query")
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
    project: Optional[Path] = _PROJECT,
    json_output: bool = _JSON,
):
    """Describe the project's store files: the inputs store and each person's results file."""
    from nerd.read.files import project_files

    if json_output:
        _set_json_logging(ctx)
    try:
        root = _resolve_project(ctx, project).root
        found = project_files(root)
        files = [_store_info(found.inputs.path, "inputs")]
        files += [_store_info(item.path, "results") for item in found.results]
    except (Exception, SystemExit) as exc:
        _fail(ctx, "Store inspection failed", exc)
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
    project: Optional[Path] = _PROJECT,
    json_output: bool = _JSON,
):
    """List store tables and the v_* views with column types, meaning and units."""
    from nerd.read import describe_schema

    if json_output:
        _set_json_logging(ctx)
    try:
        # The views' columns do not depend on the project, so this works anywhere.
        schema = describe_schema()
    except Exception as exc:
        _fail(ctx, "Schema failed", exc)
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
    project: Optional[Path] = _PROJECT,
    json_output: bool = _JSON,
):
    """Count inputs, results by step, status and owner, fits and tasks across every store file."""
    from nerd.read import summarize

    if json_output:
        _set_json_logging(ctx)
    root, conn = _open_reader(ctx, project, "Summary")
    try:
        summary = summarize(conn)
    except Exception as exc:
        _fail(ctx, "Summary failed", exc)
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
    project: Optional[Path] = _PROJECT,
    json_output: bool = _JSON,
):
    """Check that every reference between the store files resolves (exit 1 when one does not)."""
    from nerd.read import check_references

    if json_output:
        _set_json_logging(ctx)
    try:
        report = check_references(_resolve_project(ctx, project).root)
    except (Exception, SystemExit) as exc:
        _fail(ctx, "Check failed", exc)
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


def _export(ctx: typer.Context, name: str, output: Optional[Path], project: Optional[Path],
            owner: Optional[str], *, names: str, **options: Any) -> None:
    """Write export ``name``; ``names`` says what the positional arguments name, for the usage error."""
    from nerd.read import Selection, export_csv

    chosen = sum(1 for key, value in options.items() if key != "task_id" and value)
    if chosen + (options.get("task_id") is not None) != 1:
        typer.echo("Error: Choose exactly one of %s, --all or --task-id." % names, err=True)
        raise typer.Exit(code=2)
    root, conn = _open_reader(ctx, project, "Export")
    try:
        if owner:
            options["selection"] = Selection.of(owner=owner)
        written, count = export_csv(conn, name, output, **options)
        if written is not None:
            typer.echo("Exported %d rows to %s" % (count, written))
        else:
            sys.stdout.flush()
    except BrokenPipeError:
        # The reader of standard output (such as `head`) stopped early: not an error.
        _silence_stdout()
    except Exception as exc:
        _fail(ctx, "Export failed", exc)
    finally:
        conn.close()


def _silence_stdout() -> None:
    """Point standard output at /dev/null, so the interpreter's final flush cannot fail again."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (OSError, ValueError, AttributeError):  # pragma: no cover - stdout is not a real file
        pass


_OUTPUT = typer.Option(None, "--output", "-o", help="CSV path; writes CSV to standard output when omitted.")
_EXPORT_TASK = typer.Option(None, "--task-id", callback=_task_id, help="Only results this task (tsk_...) recorded.")
_EXPORT_OWNER = typer.Option(None, "--owner", help="Only this person's results (their most recent of each).")


@export_app.command("mut_count")
def export_mut_count(
    ctx: typer.Context,
    samples: Optional[List[str]] = typer.Argument(None, help="Sample names; or use --group, --all or --task-id."),
    group: Optional[List[str]] = typer.Option(None, "--group", "-g", help="Every sample of these reaction groups."),
    all_samples: bool = typer.Option(False, "--all", help="Export every sample with a mut_count result."),
    task_id: Optional[str] = _EXPORT_TASK,
    owner: Optional[str] = _EXPORT_OWNER,
    output: Optional[Path] = _OUTPUT,
    project: Optional[Path] = _PROJECT,
) -> None:
    """Export per-site mutation rates and read depths."""
    _export(ctx, "mut_count", output, project, owner, names="sample names, --group",
            samples=samples or None, groups=group or None, all_samples=all_samples, task_id=task_id)


@export_app.command("timecourse")
def export_timecourse(
    ctx: typer.Context,
    groups: Optional[List[str]] = typer.Argument(None, help="Reaction group labels; or use --all or --task-id."),
    all_groups: bool = typer.Option(False, "--all", help="Export every group with a timecourse result."),
    task_id: Optional[str] = _EXPORT_TASK,
    owner: Optional[str] = _EXPORT_OWNER,
    output: Optional[Path] = _OUTPUT,
    project: Optional[Path] = _PROJECT,
) -> None:
    """Export each site's best timecourse fit."""
    _export(ctx, "timecourse", output, project, owner, names="reaction group labels",
            groups=groups or None, all_groups=all_groups, task_id=task_id)


@export_app.command("tempgrad")
def export_tempgrad(
    ctx: typer.Context,
    series: Optional[List[str]] = typer.Argument(None, help="Series keys; or use --all or --task-id."),
    all_series: bool = typer.Option(False, "--all", help="Export every series with a tempgrad result."),
    task_id: Optional[str] = _EXPORT_TASK,
    owner: Optional[str] = _EXPORT_OWNER,
    output: Optional[Path] = _OUTPUT,
    project: Optional[Path] = _PROJECT,
) -> None:
    """Export Arrhenius and two-state melt fits."""
    _export(ctx, "tempgrad", output, project, owner, names="series keys",
            series=series or None, all_series=all_series, task_id=task_id)


@export_app.command("nmr_kinetic_fit")
def export_nmr(
    ctx: typer.Context,
    reactions: Optional[List[str]] = typer.Argument(None, help="NMR reaction IDs; or use --all or --task-id."),
    all_reactions: bool = typer.Option(False, "--all", help="Export every reaction with an nmr_kinetic_fit result."),
    task_id: Optional[str] = _EXPORT_TASK,
    owner: Optional[str] = _EXPORT_OWNER,
    output: Optional[Path] = _OUTPUT,
    project: Optional[Path] = _PROJECT,
) -> None:
    """Export NMR kinetic fits (kdeg or kadd per reaction)."""
    _export(ctx, "nmr_kinetic_fit", output, project, owner, names="NMR reaction IDs",
            reactions=reactions or None, all_reactions=all_reactions, task_id=task_id)


@export_app.command("probe_timecourse", hidden=True,
                    context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def export_probe_timecourse(ctx: typer.Context) -> None:
    """Renamed in 0.3: nerd export timecourse."""
    typer.echo("Error: `nerd export probe_timecourse` was renamed `nerd export timecourse`.", err=True)
    typer.echo("hint: Name groups by label (nerd export timecourse 70_3) and tasks by tsk_ ID.", err=True)
    raise typer.Exit(code=2)


# ---------------------------------------------------------------------------
# Projects, demo, describe, config
# ---------------------------------------------------------------------------

@app.command("demo")
def demo(
    path: Path = typer.Argument(Path("nerd-demo"), metavar="PATH", help="New directory for the demo project."),
):
    """Copy the demo project (inputs only) from the nerd source checkout to PATH."""
    from nerd.demo import STEPS, DemoError, copy_demo

    try:
        destination = copy_demo(path)
    except (DemoError, NerdUserError, OSError) as exc:
        typer.echo("Demo failed: %s" % exc, err=True)
        hint = getattr(exc, "hint", None)
        if hint:
            typer.echo("hint: %s" % hint, err=True)
        raise typer.Exit(code=1)
    typer.echo("Copied the demo project to %s; you own its inputs store." % destination)
    typer.echo("Run the steps from inside it, in order (see the README quick start):")
    typer.echo("  cd %s" % destination)
    for step in STEPS:
        typer.echo("  %s" % step)
    typer.echo("mut_count needs ShapeMapper on PATH; the timecourse and its tempgrad fit use its counts.")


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
    json_output: bool = _JSON,
):
    """Initialize a NERD project (with an empty inputs store) without overwriting an existing one."""
    # `nerd project new` is this same command (registered in nerd.settings).
    from nerd.settings.errors import SettingsError
    from nerd.settings.services import project_new

    if json_output:
        _set_json_logging(ctx)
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
    typer.echo("project_id: %s" % payload["project_id"])
    typer.echo("project_root: %s" % payload["project_root"])
    typer.echo("inputs_store: %s" % payload["inputs_store"])
    typer.echo("output_directory: %s" % payload["output_directory"])
    typer.echo("owner: %s%s" % (payload["owner"], "" if payload["owner_source"] == "user" else
                                " (your OS login; run `nerd setup` to use your NetID)"))
    typer.echo("project_uuid: %s" % payload["project_uuid"])
    typer.echo("next: %s" % payload["next_command"])
    for warning in payload.get("warnings") or []:
        typer.echo("warning: %s" % warning, err=True)


@app.command("describe")
def describe(
    workflow: Optional[str] = typer.Argument(
        None, metavar="[WORKFLOW]", show_default=False,
        help="Workflow to describe; omit to list workflows and engines.",
    ),
    engine: Optional[str] = typer.Option(None, "--engine", help="Describe one engine or plugin's options."),
    json_output: bool = typer.Option(False, "--json", help="Write JSON Schema to stdout."),
):
    """Describe a workflow's config keys or an engine's options (JSON Schema with --json)."""
    name = _workflow(workflow)
    try:
        if name is not None and engine is not None:
            raise ConfigValidationError("Pass a WORKFLOW or --engine, not both.")
        if engine is not None:
            known = specs.engine_specs()
            if engine not in known:
                raise ConfigValidationError("Unknown engine %r.%s Available: %s." % (
                    engine, specs.suggest(engine, known), ", ".join(sorted(known))))
            schema = specs.engine_schema(engine)
        elif name is not None:
            schema = specs.workflow_schema(name)
        else:
            schema = None
    except ConfigValidationError as exc:
        typer.echo("Describe failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    if json_output:
        if schema is None:
            payload = {
                "schema_version": "1.0",
                "workflows": dict(WORKFLOW_SUMMARIES),
                "aliases": dict(specs.ALIASES),
                "engines": {item: family for item, (family, _) in specs.engine_specs().items()},
            }
        else:
            payload = schema
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return
    from nerd.specs import render

    if schema is None:
        typer.echo("Workflows:")
        for item, summary in WORKFLOW_SUMMARIES.items():
            typer.echo("  %s - %s" % (item, summary))
        typer.echo("Aliases: %s" % ", ".join("%s -> %s" % pair for pair in sorted(specs.ALIASES.items())))
        typer.echo("Engines and plugins:")
        for item, (family, cls) in specs.engine_specs().items():
            typer.echo("  %s (%s) - %s" % (item, family, specs.engine_summary(cls)))
        typer.echo("Run 'nerd describe WORKFLOW' or 'nerd describe --engine NAME'; add --json for JSON Schema.")
    elif engine is not None:
        family, cls = specs.engine_specs()[engine]
        typer.echo("\n".join(render._options_section(engine, cls, "#")).rstrip())
    else:
        typer.echo(render.render_workflow_doc(name).split("\n", 2)[2].rstrip())


_CONFIG_ERRORS = (ContextResolutionError, NerdUserError, TypeError, ValueError, OSError, yaml.YAMLError)


@config_app.command("validate")
def config_validate(
    ctx: typer.Context,
    file: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True),
    workflow: Optional[str] = typer.Option(None, "--workflow", help="Expected workflow."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project root or project.toml."),
    json_output: bool = _JSON,
):
    """Validate an analysis config, its input files and sheets, without writing anything."""
    name = _workflow(workflow)
    try:
        cfg, project_cfg = resolve_config(file, context=_command_context(ctx, project))
        warnings: List[str] = []
        chosen = validate_config(cfg, workflow=name, warnings=warnings)
        payload = {
            "schema_version": "1.0", "status": "valid", "workflow": chosen,
            "config_file": str(cfg.source_path),
            "project_id": project_cfg.name if project_cfg else None,
            "warnings": warnings,
        }
        if json_output:
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            for warning in warnings:
                typer.echo("warning: %s" % warning, err=True)
            typer.echo("Valid configuration: %s (%s)" % (cfg.source_path, chosen))
    except _CONFIG_ERRORS as exc:
        if json_output:
            typer.echo(json.dumps({
                "schema_version": "1.0", "status": "invalid", "errors": [str(exc)]
            }, indent=2, ensure_ascii=False))
        else:
            typer.echo("Configuration invalid: %s" % exc, err=True)
            if getattr(exc, "hint", None):
                typer.echo("hint: %s" % exc.hint, err=True)
        raise typer.Exit(code=1)


@config_app.command("show")
def config_show(
    ctx: typer.Context,
    file: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True),
    resolved: bool = typer.Option(False, "--resolved", help="Show project defaults and resolved paths."),
    workflow: Optional[str] = typer.Option(None, "--workflow", help="Expected workflow."),
    project: Optional[Path] = typer.Option(None, "--project", help="Project root or project.toml."),
    json_output: bool = _JSON,
):
    """Show authored or fully resolved config without mutating project state."""
    name = _workflow(workflow)
    try:
        cfg, project_cfg = resolve_config(file, context=_command_context(ctx, project))
        chosen = validate_config(cfg, workflow=name, check_inputs=False)
        payload = resolved_view(cfg, project_cfg, chosen) if resolved else redact(cfg.hash_data)
        if json_output:
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        elif not resolved:
            typer.echo(yaml.safe_dump(payload, sort_keys=False), nl=False)
        else:
            typer.echo("project_id: %s" % (payload["project"]["id"] or "-"))
            typer.echo("project_root: %s" % (payload["project"]["root"] or "-"))
            typer.echo("inputs_store: %s" % (payload.get("inputs_store") or "-"))
            typer.echo("results_file: %s" % (payload.get("results_file") or "-"))
            typer.echo("output_directory: %s" % payload["output_directory"])
            typer.echo("config_base: %s" % payload["config_base"])
            typer.echo("workflow: %s" % payload["workflow"])
            typer.echo("task_label: %s" % payload["task_label"])
            typer.echo("executor: %s (%s)" % (payload["executor"]["name"], payload["executor"]["type"]))
            typer.echo("plugin: %s" % (payload["plugin"] or "-"))
            typer.echo("engine: %s" % (payload["engine"] or "-"))
            typer.echo("resolved_input_paths:")
            typer.echo(yaml.safe_dump(payload["resolved_input_paths"], sort_keys=False), nl=False)
            typer.echo("configured_values:")
            typer.echo(yaml.safe_dump(payload["configured"], sort_keys=False), nl=False)
            typer.echo("inherited_defaults:")
            typer.echo(yaml.safe_dump(payload["inherited_defaults"], sort_keys=False), nl=False)
    except _CONFIG_ERRORS as exc:
        if json_output:
            typer.echo(json.dumps({
                "schema_version": "1.0", "status": "invalid", "errors": [str(exc)]
            }, indent=2, ensure_ascii=False))
        else:
            typer.echo("Configuration show failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


@config_app.command("init")
def config_init(
    workflow: str = typer.Argument(..., help="Workflow starter to generate."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="YAML output path."),
):
    """Generate a safe starter YAML and, for create, a companion sample CSV."""
    name = _workflow(workflow)
    destination = output or Path("%s.yaml" % name)
    try:
        written, companion = write_template(name, destination)
        cfg, _ = resolve_config(written)
        validate_config(cfg, workflow=name, check_inputs=False)
        typer.echo("config: %s" % written)
        if companion:
            typer.echo("sample_sheet: %s" % companion)
        typer.echo("next: nerd config validate %s" % written)
    except _CONFIG_ERRORS as exc:
        typer.echo("Config initialization failed: %s" % exc, err=True)
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Sample sheets
# ---------------------------------------------------------------------------

samples_app = typer.Typer(no_args_is_help=True, help="Build and check sample sheets for create.")


def _samples_project(ctx: typer.Context, project: Optional[Path], sheet: Optional[Path] = None):
    """The project for a samples command, or None outside one (never an error)."""
    try:
        return _command_context(ctx, project).resolve_project(config_path=sheet)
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
    json_output: bool = _JSON,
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
    project: Optional[Path] = typer.Option(None, "--project", help="Project whose inputs and lab count as defined."),
    json_output: bool = _JSON,
):
    """Report every problem create would hit in a sample sheet (exit 0/3/1)."""
    from nerd.samples import build_catalog, check_sheet, report_exit_code
    from nerd.samples.check import format_issue

    if json_output:
        _set_json_logging(ctx)
    project_cfg = _samples_project(ctx, project, sheet)
    if project is not None and project_cfg is None:
        typer.echo("samples check failed: no nerd project at %s" % project, err=True)
        raise typer.Exit(code=1)
    try:
        catalog = build_catalog(project_cfg, constructs, buffers, runs)
        report = check_sheet(
            sheet, catalog=catalog, check_files=not no_files,
            executors=project_cfg.executors if project_cfg else {},
        )
    except (OSError, ValueError) as exc:
        typer.echo("samples check failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    report["project_root"] = str(project_cfg.root) if project_cfg else None
    code = report_exit_code(report)
    report["status"] = {0: "ok", 3: "warnings", 1: "errors"}[code]
    if json_output:
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
        raise typer.Exit(code=code)
    sources = (["project %s (inputs store and lab)" % project_cfg.root] if project_cfg else []) + [
        str(p) for p in (*constructs, *buffers, *runs)]
    typer.echo("sheet: %s (%d row(s))" % (report["sheet"], report["rows"]))
    typer.echo("references: %s" % ("checked against %s" % ", ".join(sources)
                                    if report["references_checked"] else "not checked"))
    for issue in report["issues"]:
        typer.echo("%s  %s" % ("ERROR" if issue["severity"] == "error" else "WARN ", format_issue(issue)))
    if report["truncated"]:
        typer.echo("... (first 300 issues shown; the counts below are complete)")
    if report["by_code"]:
        typer.echo("by code: %s" % ", ".join("%s=%d" % kv for kv in sorted(report["by_code"].items())))
    typer.echo("%d error(s), %d warning(s)" % (report["error_count"], report["warning_count"]))
    raise typer.Exit(code=code)


@samples_app.command("tokens")
def samples_tokens(
    tokens: Optional[Path] = typer.Option(None, "--tokens", help="Token vocabulary YAML (default: built-in)."),
    json_output: bool = _JSON,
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
    project: Optional[Path] = _PROJECT,
    json_output: bool = _JSON,
):
    """Check the project, its store files, executors, ShapeMapper, R and FASTQs (exit 0/3/1)."""
    from nerd.doctor import render, run_doctor

    if json_output:
        _set_json_logging(ctx)
    report = run_doctor(_command_context(ctx, project), configs or [], profile=profile, offline=offline)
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

# Settings commands (wave 4.5a): setup, lab, project, config where, executor show.
from nerd.settings.commands import register as _register_settings_commands  # noqa: E402

_register_settings_commands(app, config_app, init_command=project_init)


# ---------------------------------------------------------------------------
# Web UI
# ---------------------------------------------------------------------------

def _ensure_webui_port_available(host: str, port: int, mode: str) -> None:
    """Fail before opening a browser when another Web UI owns the address."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    probe = socket.socket(family, socket.SOCK_STREAM)
    try:
        probe.bind((host, port))
    except OSError as exc:
        raise ContextResolutionError(
            "Port %s is already in use, so the %s Web UI was not started. "
            "Close the existing server or choose another port with --port." % (port, mode)
        ) from exc
    finally:
        probe.close()


def _launch_webui(ctx: typer.Context, mode: str, project: Optional[Path], host: str, port: int,
                  open_browser: bool) -> None:
    """Shared startup for the create, edit, view and analyze workspaces."""
    try:
        import uvicorn
    except ImportError:
        typer.echo("The webui extra isn't installed. Run: pip install -e \".[webui]\"", err=True)
        raise typer.Exit(code=1)

    try:
        _ensure_webui_port_available(host, port, mode)
        selected = _resolve_project(ctx, project)
        import nerd.webui.app as webui_module

        webui_module.set_mode(mode)
        info = webui_module.session.connect(str(selected.root), webui_module.session.label,
                                            read_only=mode in {"view", "analyze", "edit"})
    except (ContextResolutionError, ProjectConfigError, NerdUserError, OSError, ValueError) as exc:
        typer.echo("Web UI startup failed: %s" % exc, err=True)
        if getattr(exc, "hint", None):
            typer.echo("hint: %s" % exc.hint, err=True)
        raise typer.Exit(code=1)

    typer.echo("Serving nerd Web UI (%s) at http://%s:%s" % (mode, host, port))
    typer.echo("project: %s" % info["project_dir"])
    typer.echo("inputs_store: %s" % info["inputs_store"])
    typer.echo("output_directory: %s" % info["output_dir"])

    if open_browser:
        import threading
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}/")).start()

    server = uvicorn.Server(uvicorn.Config(webui_module.app, host=host, port=port, log_level="info"))
    webui_module.set_server(server)
    try:
        server.run()
    finally:
        webui_module.set_server(None)


def _webui_command(mode: str, help_text: str):
    def command(
        ctx: typer.Context,
        project: Optional[Path] = typer.Option(
            None, "--project", "-p", help="Project root or direct .nerd/project.toml; defaults to project discovery."),
        host: str = typer.Option("127.0.0.1", "--host"),
        port: int = typer.Option(WEBUI_DEFAULT_PORTS[mode], "--port"),
        open_browser: bool = typer.Option(True, "--open-browser/--no-open-browser"),
    ) -> None:
        _launch_webui(ctx, mode, project, host, port, open_browser)

    command.__name__ = "webui_%s" % mode
    command.__doc__ = help_text
    webui_app.command(mode)(command)
    return command


webui_create = _webui_command("create", "Build sample sheets and import them into the project.")
webui_edit = _webui_command("edit", "Browse the project's inputs (read-only; editing returns in a later release).")
webui_view = _webui_command("view", "Browse the project's inputs and results in a read-only Web UI.")
webui_analyze = _webui_command("analyze", "Interactively compare probing modification rates and time courses.")


@app.command("ui")
def ui_command(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8424, "--port"),
    open_browser: bool = typer.Option(True, "--open-browser/--no-open-browser"),
) -> None:
    """Open the nerd web UI (4.6): process and interpret every experiment in one app."""
    try:
        import uvicorn
    except ImportError:
        typer.echo("The webui extra isn't installed. Run: pip install -e \".[webui]\"", err=True)
        raise typer.Exit(code=1)
    from nerd.webui import spa

    try:
        _ensure_webui_port_available(host, port, "nerd ui")
        server_app = spa.make_app()
    except (ContextResolutionError, FileNotFoundError) as exc:
        typer.echo("nerd ui startup failed: %s" % exc, err=True)
        raise typer.Exit(code=1)
    url = "http://%s:%s/" % (host, port)
    typer.echo("Serving the nerd web UI at %s" % url)
    typer.echo("note: the HTTP API isn't mounted yet, so the page shows example data.")
    if open_browser:
        import threading
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.Server(uvicorn.Config(server_app, host=host, port=port, log_level="info")).run()


if __name__ == "__main__":
    app()
