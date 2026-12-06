"""``nerd run WORKFLOW CONFIG``: run a workflow now, or submit it with ``--detach``."""

from __future__ import annotations

from datetime import datetime
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import typer

from nerd import specs
from nerd.commands.common import (
    emit_summary, failure_summary, invocation, project_option, report_failure, set_json_logging,
    workflow_arg,
)
from nerd.commands.task import _row_checks, _show_task_row, _task_summary
from nerd.configuration import resolve_config, validate_config
from nerd.project import ProjectContext
from nerd.reporting.summary import TaskSummary, status_exit_code, summary_exit_code
from nerd.utils.config import output_dir_for
from nerd.utils.hashing import config_hash
from nerd.utils.logging import setup_logger

from nerd.commands.describe import WORKFLOW_SUMMARIES  # noqa: E402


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
    name = workflow_arg(workflow)
    if profile and not detach:
        typer.echo("--profile is only supported with --detach.", err=True)
        raise typer.Exit(code=2)
    if dry_run and detach:
        typer.echo("--dry-run cannot be combined with --detach.", err=True)
        raise typer.Exit(code=2)
    config, task_kwargs = _sheet_source(name, config_path, label, detach)
    _run_command(ctx, name, config, task_kwargs, detach=detach, profile=profile,
                 project=project_option(ctx, project), json_output=json_output, dry_run=dry_run)


def _run_command(ctx: typer.Context, name: str, config: Any, task_kwargs: Optional[Dict[str, Any]], *,
                 detach: bool, profile: Optional[str], project: Optional[Path], json_output: bool,
                 dry_run: bool) -> None:
    from nerd.tasks import service
    from nerd.tasks.session import open_session

    started = time.monotonic()
    if json_output:
        set_json_logging(ctx)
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
        report_failure(ctx, "Submission failed" if detach else "Run failed", exc, json_output=json_output)
        if json_output:
            emit_summary(failure_summary(name, exc, started=started), True)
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
            emit_summary(_task_summary(row, checks=checks), True)
        else:
            _show_task_row(row, no_color=invocation(ctx).get("no_color", False), checks=checks)
        code = status_exit_code(str(row["task_state"]))
    else:
        summary = outcome.summary
        if summary is None:
            summary = TaskSummary(status=outcome.status, workflow=name, task_id=outcome.task_id,
                                  store_path=str(outcome.store) if outcome.store else None)
        if log_path is not None:
            summary.log_path = str(log_path)
        emit_summary(summary, json_output)
        code = summary_exit_code(summary)
    if code:
        raise typer.Exit(code=code)
