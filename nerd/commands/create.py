"""``nerd create samples|entries|nmr|group``: import inputs into the experiment (the experiment owner only)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional

import typer

from nerd.commands.common import (
    JSON_OPTION, PROJECT_OPTION, emit_summary, failure_summary, project_option, report_failure, run_log,
    set_json_logging, usage_error,
)
from nerd.reporting.summary import TaskSummary, summary_exit_code

create_app = typer.Typer(
    no_args_is_help=True,
    help="Import inputs: samples, NMR reactions and reaction groups, and entry files of constructs, "
         "buffers and sequencing runs (the experiment owner only).",
)

_DRY_RUN = typer.Option(False, "--dry-run", help="Check everything and show what would be imported; write nothing.")


def plan_issues(plan: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    """Every issue of an import's dry run: the inputs', then the derived samples'."""
    return list((plan.get("inputs") or {}).get("issues") or []) + list(
        (plan.get("derived_samples") or {}).get("issues") or [])


def render_import_plan(plan: Mapping[str, Any], *, groups: bool = False) -> str:
    """An import's dry run as text: counts per table, then every issue (with ``groups``, each group too)."""
    report = plan["inputs"]
    lines: List[str] = ["create (dry run): nothing was written",
                        "store: %s" % report.get("store"),
                        "lab: %s" % (report.get("lab") or "none (built-in probes only)")]
    for table, counts in sorted((report.get("counts") or {}).items()):
        if isinstance(counts, Mapping) and any(counts.values()):
            lines.append("  %-22s %s" % (table, ", ".join("%s=%s" % kv for kv in sorted(counts.items()))))
    derived = plan.get("derived_samples")
    if derived:
        lines.append("  %-22s %s" % ("derived_samples", ", ".join(
            "%s=%s" % kv for kv in sorted((derived.get("counts") or {}).items()))))
    if groups:
        for group in report.get("reaction_groups") or []:
            lines.append("  group %s: varies %s, %s samples (%s)" % (
                group.get("label"), group.get("varies"), group.get("members"), group.get("status")))
    issues = plan_issues(plan)
    for issue in issues:
        where = issue.get("line") or issue.get("message")
        lines.append("%s  %s" % ("ERROR" if issue.get("severity") == "error" else "WARN ", where))
        if issue.get("hint") and issue.get("severity") == "error":
            lines.append("       hint: %s" % issue["hint"])
    errors = sum(1 for issue in issues if issue.get("severity") == "error")
    lines.append("%d error(s), %d warning(s)" % (errors, len(issues) - errors))
    return "\n".join(lines) + "\n"


def _import(ctx: typer.Context, prepare: Callable[[Optional[Path]], Any], *, project: Optional[Path],
            dry_run: bool, json_output: bool) -> None:
    """Check an import, start its run log, run it (or plan it) and print the outcome."""
    from nerd.services import inputs
    from nerd.services.common import find_project

    started = time.monotonic()
    if json_output:
        set_json_logging(ctx)
    project = project_option(ctx, project)
    log_path = None
    try:
        request = prepare(project)
        if not dry_run:
            # Find the experiment before the run log is created, so an import
            # outside any experiment fails without writing anything.
            find_project(project, config_path=getattr(request.resolved, "source_path", None))
            log_path = run_log(ctx, request.resolved, json_output)
        outcome = inputs.run_create(request, project=project, dry_run=dry_run)
    except (Exception, SystemExit) as exc:
        report_failure(ctx, "Create failed", exc, json_output=json_output)
        if json_output:
            emit_summary(failure_summary("create", exc, started=started), True)
        raise typer.Exit(code=1)
    if outcome.status == "dry_run":
        if json_output:
            typer.echo(json.dumps(dict(outcome.to_dict(), schema_version="2.0"), indent=2, ensure_ascii=False,
                                  default=str))
        else:
            typer.echo(render_import_plan(outcome.plan or {}, groups=request.kind == "group"), nl=False)
        # As `nerd config validate`: a plan with errors exits 1, so scripts can stop.
        if any(issue.get("severity") == "error" for issue in plan_issues(outcome.plan or {})):
            raise typer.Exit(code=1)
        return
    summary = outcome.summary
    if summary is None:
        summary = TaskSummary(status=outcome.status, workflow="create", task_id=outcome.task_id,
                              store_path=str(outcome.store) if outcome.store else None)
    if log_path is not None:
        summary.log_path = str(log_path)
    emit_summary(summary, json_output)
    code = summary_exit_code(summary)
    if code:
        raise typer.Exit(code=code)


@create_app.command("samples")
def create_samples(
    ctx: typer.Context,
    source: Path = typer.Argument(
        ..., metavar="SHEET_OR_CONFIG", exists=True, file_okay=True, dir_okay=True, readable=True,
        resolve_path=True, show_default=False,
        help="A sample sheet (CSV/TSV) or a create config (YAML; it may also hold nmr_create:)."),
    label: Optional[str] = typer.Option(
        None, "--label", help="run.label for a sample sheet (default: the sheet's file stem)."),
    dry_run: bool = _DRY_RUN,
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Import samples (and their constructs, buffers, sequencing runs and reaction groups)."""
    from nerd.samples import is_sheet_path
    from nerd.services import inputs

    if source.is_dir():
        usage_error(inputs.folder_message(source), inputs.folder_hint(source))
    if label is not None and not is_sheet_path(source):
        usage_error("--label is only used when SHEET_OR_CONFIG is a sample sheet (CSV/TSV).",
                    "Set run.label in the YAML config instead.")
    _import(ctx, lambda where: inputs.prepare_samples(source, label=label, project=where), project=project,
            dry_run=dry_run, json_output=json_output)


@create_app.command("entries")
def create_entries(
    ctx: typer.Context,
    paths: List[Path] = typer.Argument(
        ..., metavar="FILE_OR_FOLDER...", exists=True, file_okay=True, dir_okay=True, readable=True,
        resolve_path=True, show_default=False,
        help="Entry files (NAME.construct, NAME.buffer, NAME.seqrun) or folders of them."),
    label: Optional[str] = typer.Option(None, "--label", help="run.label of the import (default: entries)."),
    dry_run: bool = _DRY_RUN,
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Import constructs, buffers and sequencing runs from entry files, all or nothing.

    Each file holds one entry (`nerd export entries` writes them, e.g. from a
    0.2 nerd.sqlite). Constructs and buffers are also added to the lab
    registry, checked against it: a sequence or buffer name already
    registered with other content is refused.
    """
    from nerd.services import inputs

    _import(ctx, lambda where: inputs.prepare_entries(paths, label=label, project=where), project=project,
            dry_run=dry_run, json_output=json_output)


@create_app.command("nmr")
def create_nmr(
    ctx: typer.Context,
    config: Path = typer.Argument(
        ..., metavar="CONFIG", exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True,
        show_default=False, help="A create config with an nmr_create: block."),
    dry_run: bool = _DRY_RUN,
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Import NMR reactions (and their buffers and trace files)."""
    from nerd.services import inputs

    _import(ctx, lambda where: inputs.prepare_nmr(config, project=where), project=project, dry_run=dry_run,
            json_output=json_output)


@create_app.command("group")
def create_group(
    ctx: typer.Context,
    label: str = typer.Argument(..., metavar="LABEL", show_default=False, help="The new group's label."),
    varies: str = typer.Option(
        ..., "--varies", show_default=False,
        help="The condition the group varies: time, temperature, probe_concentration or additive:<name>."),
    samples: Optional[List[str]] = typer.Option(
        None, "--samples", metavar="A,B,...",
        help="Its samples (names or smp_ IDs), comma-separated or repeated."),
    from_group: Optional[str] = typer.Option(
        None, "--from-group", metavar="LABEL", help="Start from this group's samples (label or grp_ ID)."),
    dry_run: bool = _DRY_RUN,
    project: Optional[Path] = PROJECT_OPTION,
    json_output: bool = JSON_OPTION,
):
    """Define a reaction group of samples already imported; they stay in their other groups.

    The group is checked like a group in an import: only the condition it
    varies may differ among its treated samples (untreated controls are
    exempt), and its label must be new.
    """
    from nerd.services import inputs

    _import(ctx, lambda where: inputs.prepare_group(label, varies, samples or (), from_group=from_group,
                                                    project=where),
            project=project, dry_run=dry_run, json_output=json_output)


__all__ = ["create_app", "render_import_plan"]
