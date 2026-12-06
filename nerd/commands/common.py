"""What every command module shares: the invocation context, argument checks and failure output.

``nerd.cli``'s callback stores the global options (``--experiment``,
``--verbose``, ``--quiet``, ``--no-color``, ``--log-file``) on the typer
context; the helpers here read them. A failure prints one line and a hint
(or, with ``--verbose``, the traceback), and exits with the documented code.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import time
from pathlib import Path
from typing import Any, List, Optional

import typer
import yaml

from nerd import specs
from nerd.errors import ConfigError, NerdUserError
from nerd.project import ProjectConfig, ProjectContext
from nerd.reporting.summary import TaskIssue, TaskSummary, render_human, render_json
from nerd.utils.logging import setup_logger

#: Errors shown as one line plus a hint, never with a traceback.
USER_ERRORS = (NerdUserError, FileNotFoundError, yaml.YAMLError, SystemExit)

#: Options most commands share.
JSON_OPTION = typer.Option(False, "--json", help="Write only JSON to stdout.")
PROJECT_OPTION = typer.Option(None, "--experiment", help="Experiment directory.")


def workflow_arg(value: Optional[str]) -> Optional[str]:
    """A workflow argument: aliases resolve; an unknown or 0.2 name exits 2 with one line and a hint."""
    if value is None:
        return None
    try:
        return specs.workflow_name(value)
    except ConfigError as exc:
        usage_error(str(exc), exc.hint)


def task_id_arg(value: Optional[str]) -> Optional[str]:
    """A ``tsk_`` task ID; 0.2's integer IDs exit 2 with a hint."""
    if value is None:
        return None
    text = str(value).strip()
    if not text.startswith("tsk_"):
        usage_error("%r is not a task ID; task IDs look like tsk_0193... (0.2's numbers are gone)." % text,
                    "Run `nerd task list` to see your tasks and their IDs.")
    return text


def usage_error(message: str, hint: Optional[str] = None) -> None:
    """A command-line usage error: one line, an optional hint, exit 2."""
    typer.echo("Error: %s" % message, err=True)
    for line in hint_lines(hint):
        typer.echo(line, err=True)
    raise typer.Exit(code=2)


def hint_lines(hint: Optional[str]) -> List[str]:
    """``hint: ...``, with any further lines of the hint indented under the first."""
    if not hint:
        return []
    first, *rest = str(hint).splitlines()
    return ["hint: %s" % first] + ["      %s" % line for line in rest]


def invocation(ctx: Optional[typer.Context]) -> dict:
    """The global options of this invocation (defaults when there is no context)."""
    if ctx is not None and isinstance(ctx.obj, dict):
        return ctx.obj
    return {"project_context": ProjectContext(), "verbose": False, "log_file": None,
            "quiet": False, "no_color": False}


def command_context(ctx: typer.Context, project: Optional[Path] = None) -> ProjectContext:
    return invocation(ctx)["project_context"].with_overrides(project=project)


def project_option(ctx: typer.Context, project: Optional[Path]) -> Optional[Path]:
    """The --experiment given to the command, else to nerd itself, else None (discover)."""
    return project or invocation(ctx)["project_context"].project


def resolve_project(ctx: typer.Context, project: Optional[Path]) -> ProjectConfig:
    return command_context(ctx, project).resolve_project(required=True)


def no_color(ctx: typer.Context) -> bool:
    return bool(invocation(ctx).get("no_color", False))


def emit_summary(summary: TaskSummary, json_output: bool = False) -> None:
    typer.echo(render_json(summary) if json_output else render_human(summary), nl=False)


def set_json_logging(ctx: typer.Context) -> None:
    """Keep log lines off stdout, so --json writes only JSON there."""
    options = invocation(ctx)
    setup_logger(logfile=options.get("log_file"), verbose=options.get("verbose", False),
                 quiet=options.get("quiet", False), no_color=options.get("no_color", False),
                 json_mode=True)


def utc_text(moment: datetime) -> str:
    """A UTC time as the stores write it: 2026-12-05T10:00:00.123Z."""
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (moment.microsecond // 1000)


def failure_summary(workflow: str, exc: BaseException, *, started: float,
                    store_path: Optional[str] = None) -> TaskSummary:
    """The one JSON summary a failed command writes with --json."""
    duration = round(time.monotonic() - started, 6)
    ended_at = datetime.now(timezone.utc)
    return TaskSummary(
        status="failed", workflow=workflow,
        started_at=utc_text(ended_at - timedelta(seconds=duration)),
        ended_at=utc_text(ended_at), duration_seconds=duration,
        counts={"attempted": 1, "succeeded": 0, "failed": 1, "skipped": 0},
        failures=[TaskIssue("execution_failed", str(exc))],
        store_path=store_path,
    )


def failure_lines(prefix: str, exc: BaseException) -> List[str]:
    """One line for the error plus its hint (user errors) or the --verbose pointer."""
    if isinstance(exc, USER_ERRORS):
        return ["%s: %s" % (prefix, exc)] + hint_lines(getattr(exc, "hint", None))
    return ["%s: %s: %s" % (prefix, type(exc).__name__, exc),
            "Re-run with --verbose for the traceback."]


def report_failure(ctx: typer.Context, prefix: str, exc: BaseException, *,
                   json_output: bool = False) -> None:
    """Print a failure without a traceback unless --verbose was given.

    The traceback still goes to the run log file, when there is one.
    """
    import logging

    log = logging.getLogger("nerd")
    record = log.makeRecord(log.name, logging.ERROR, __file__, 0, "%s: %s", (prefix, exc), (
        type(exc), exc, exc.__traceback__))
    verbose = invocation(ctx).get("verbose", False)
    for handler in log.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.handle(record)
        elif verbose and not json_output:
            handler.handle(record)
    if not json_output and not verbose:
        for line in failure_lines(prefix, exc):
            typer.echo(line, err=True)
    elif not json_output and isinstance(exc, USER_ERRORS):
        for line in hint_lines(getattr(exc, "hint", None)):
            typer.echo(line, err=True)


def fail(ctx: typer.Context, prefix: str, exc: BaseException, *, code: int = 1) -> None:
    report_failure(ctx, prefix, exc)
    raise typer.Exit(code=code)


def run_log(ctx: typer.Context, cfg: Any, json_output: bool) -> Optional[Path]:
    """Start a run's log file (unless --log-file named one) and return its path.

    The log goes in ``<run.output_dir>/run_logs/``, named by the time and
    the config's hash; it keeps the traceback of a failure.
    """
    from nerd.utils.config import output_dir_for
    from nerd.utils.hashing import config_hash

    options = invocation(ctx)
    if options.get("log_file") is not None:
        return Path(options["log_file"])
    log_dir = output_dir_for(cfg) / "run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    selected = log_dir / ("%s__cfg-%s.log" % (datetime.now().strftime("%Y-%m-%dT%H-%M-%S"), config_hash(cfg)))
    setup_logger(logfile=selected, verbose=options.get("verbose", False),
                 quiet=options.get("quiet", False), no_color=options.get("no_color", False),
                 json_mode=json_output)
    return selected


def open_reader(ctx: typer.Context, project: Optional[Path], failure: str):
    """(experiment root, a read-only reader over every store file), or exit 1 with one line and a hint."""
    from nerd.read import open_project_reader

    try:
        root = resolve_project(ctx, project).root
        return root, open_project_reader(root)
    except (Exception, SystemExit) as exc:
        fail(ctx, "%s failed" % failure, exc)


__all__ = [
    "USER_ERRORS", "JSON_OPTION", "PROJECT_OPTION", "workflow_arg", "task_id_arg", "usage_error", "hint_lines",
    "invocation", "command_context", "project_option", "resolve_project", "no_color", "emit_summary",
    "set_json_logging", "utc_text", "failure_summary", "failure_lines", "report_failure", "fail", "run_log",
    "open_reader",
]
