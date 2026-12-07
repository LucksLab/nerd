"""``nerd run STEP [CONFIG]``: run a step now, or submit it with ``--detach``.

The step's config is built from ``[defaults.<step>]`` (the lab's, then the
experiment's), then CONFIG, then the flags, which win; see
:mod:`nerd.services.runs`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, List, Mapping, Optional

import typer

from nerd.commands.common import (
    emit_summary, failure_summary, project_option, report_failure, run_log, set_json_logging, usage_error,
    workflow_arg,
)
from nerd.commands.describe import WORKFLOW_SUMMARIES
from nerd.reporting.summary import TaskSummary, summary_exit_code


def _workflow_epilog() -> str:
    """Render the step list shown in 'nerd run' help.

    Rich collapses single newlines in an epilog, so each line is its own
    paragraph and no column padding is used: the text stays readable at any
    terminal width.
    """
    from nerd.services.runs import STEPS

    lines = ["Steps:"]
    lines.extend("%s - %s" % (name, WORKFLOW_SUMMARIES[name]) for name in STEPS)
    # No square brackets: rich would read [defaults.STEP] as markup and drop it.
    lines.append("The config is the step's defaults (the lab's, then the experiment's), then CONFIG, then the "
                 "flags, which win; --dry-run shows each value and where it came from.")
    lines.append("For example: nerd run mut_count --missing; nerd run timecourse --groups 70_3,75_3 "
                 "--set min_points=4; nerd run tempgrad tempgrad.yaml --force.")
    lines.append("Inputs are imported with nerd create samples|nmr|group.")
    return "\n\n".join(lines)


def render_config(values: List[Any]) -> List[str]:
    """``config:`` and one line per value: ``key: value  (source)``."""
    lines = ["config:"]
    width = max([len(key) for key, _, _ in values] + [0])
    for key, value, source in values:
        shown = json.dumps(value, ensure_ascii=False, default=str) if not isinstance(value, str) else value
        lines.append("  %-*s  %s  (%s)" % (width + 1, key + ":", shown, source))
    return lines


def render_plan(plan: Mapping[str, Any], config_values: Optional[List[Any]] = None) -> str:
    """A step's dry run as text: its config, then what would be selected, skipped and run."""
    lines: List[str] = []
    units = list(plan.get("units") or [])
    lines.append("%s (dry run, label %s, as %s): nothing was written" % (
        plan.get("workflow"), plan.get("label"), plan.get("person")))
    if config_values:
        lines.extend(render_config(config_values))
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


def _step_arg(step: str) -> str:
    """The step a STEP argument names; exit 2 for create, nmr_create and anything else that is not a step."""
    from nerd.services.runs import CREATE_COMMANDS, STEPS

    text = str(step).strip().lower()
    if text in CREATE_COMMANDS:
        usage_error("`nerd run %s` was replaced by `%s`." % (text, CREATE_COMMANDS[text]),
                    "Import a sample sheet or create config with `nerd create samples`, NMR reactions with "
                    "`nerd create nmr`.")
    name = workflow_arg(step)
    if name not in STEPS:
        usage_error("%s is not a step `nerd run` runs." % name, "Steps: %s." % ", ".join(STEPS))
    return name


def run(
    ctx: typer.Context,
    step: Optional[str] = typer.Argument(
        None, metavar="STEP", show_default=False, help="Step to run; see the list below."),
    config_path: Optional[Path] = typer.Argument(
        None, metavar="[CONFIG]", exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True,
        show_default=False, help="Step config (YAML). Optional: the flags and your defaults may say it all."),
    missing: bool = typer.Option(
        False, "--missing", help="Only subjects without a result of this step yet (missing_only)."),
    groups: Optional[List[str]] = typer.Option(
        None, "--groups", metavar="G,...", help="Reaction groups, by label or grp_ ID (reaction_groups)."),
    samples: Optional[List[str]] = typer.Option(
        None, "--samples", metavar="S,...", help="mut_count: samples, by name or smp_ ID (samples)."),
    exclude: Optional[List[str]] = typer.Option(
        None, "--exclude", metavar="S,...", help="Samples to leave out of the groups (exclude)."),
    sets: Optional[List[str]] = typer.Option(
        None, "--set", metavar="KEY=VALUE",
        help="Set a key of the step's block (dotted, e.g. params.n_proc=4; run.KEY for the run block). "
             "Repeatable."),
    uses: Optional[List[str]] = typer.Option(
        None, "--uses", metavar="SUBJECT=RES_ID",
        help="The result a group, sample or reaction uses (uses). Repeatable."),
    force: bool = typer.Option(
        False, "--force", help="Make new result versions even where identical results exist (force)."),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Check the config and show each value's source and what would be selected; write nothing."),
    detach: bool = typer.Option(False, "--detach", help="Submit a durable task and return without waiting."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Executor profile used with --detach."),
    project: Optional[Path] = typer.Option(None, "--experiment", help="Experiment directory."),
    json_output: bool = typer.Option(False, "--json", help="Write only the JSON result to stdout."),
):
    """Run a step now, or submit it with --detach."""
    from nerd.samples import is_sheet_path
    from nerd.services import runs

    if step is None:
        # A bare 'nerd run' is a request for help.
        typer.echo(ctx.get_help())
        raise typer.Exit(code=0 if config_path is None else 2)
    name = _step_arg(step)
    if profile and not detach:
        usage_error("--profile is only supported with --detach.")
    if dry_run and detach:
        usage_error("--dry-run cannot be combined with --detach.")
    if config_path is not None and is_sheet_path(config_path):
        usage_error("%s is a sample sheet; `nerd run` takes a step config." % config_path.name,
                    "Import the sheet with `nerd create samples %s`." % config_path.name)
    request = runs.StepRequest(
        name, config=config_path, missing=missing, groups=groups or (), samples=samples or (),
        exclude=exclude or (), sets=sets or (), uses=uses or (), force=force, executor=profile)
    _run_command(ctx, request, project=project_option(ctx, project), detach=detach, dry_run=dry_run,
                 json_output=json_output)


def _run_command(ctx: typer.Context, request: Any, *, project: Optional[Path], detach: bool, dry_run: bool,
                 json_output: bool) -> None:
    from nerd.commands.task import show_task_view
    from nerd.services import runs, tasks

    started = time.monotonic()
    if json_output:
        set_json_logging(ctx)
    log_path = None
    try:
        # Check the whole config first (keys, run.label, executors, QC
        # thresholds), so nothing is claimed or written for a bad one.
        built = runs.build_step_config(request, project=project)
        if detach:
            outcome = runs.submit_step(built, project=project)
        else:
            if not dry_run:
                log_path = run_log(ctx, built.resolved, json_output)
            outcome = runs.run_step(built, project=project, dry_run=dry_run)
    except (Exception, SystemExit) as exc:
        report_failure(ctx, "Submission failed" if detach else "Run failed", exc, json_output=json_output)
        if json_output:
            emit_summary(failure_summary(request.step, exc, started=started), True)
        raise typer.Exit(code=1)
    if outcome.status == "dry_run":
        if json_output:
            typer.echo(json.dumps(dict(outcome.to_dict(), schema_version="2.0"), indent=2, ensure_ascii=False,
                                  default=str))
        else:
            typer.echo(render_plan(outcome.outcome.plan or {}, built.values()), nl=False)
        return
    if detach:
        try:
            view = tasks.show_task(project or built.project_root, str(outcome.outcome.task_id), refresh=False)
        except (Exception, SystemExit) as exc:
            report_failure(ctx, "Submission failed", exc, json_output=json_output)
            raise typer.Exit(code=1)
        show_task_view(ctx, view, json_output=json_output)
        code = view.exit_code
    else:
        summary = outcome.outcome.summary
        if summary is None:
            summary = TaskSummary(status=outcome.status, workflow=request.step, task_id=outcome.outcome.task_id,
                                  store_path=str(outcome.outcome.store) if outcome.outcome.store else None)
        if log_path is not None:
            summary.log_path = str(log_path)
        emit_summary(summary, json_output)
        code = summary_exit_code(summary)
    if code:
        raise typer.Exit(code=code)


__all__ = ["run", "render_plan", "render_config"]
