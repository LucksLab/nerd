"""``nerd samples``: build and check sample sheets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from nerd.commands.common import JSON_OPTION, command_context, set_json_logging
from nerd.project import ContextResolutionError

# ---------------------------------------------------------------------------
# Sample sheets
# ---------------------------------------------------------------------------

samples_app = typer.Typer(no_args_is_help=True, help="Build and check sample sheets for create.")


def _samples_project(ctx: typer.Context, project: Optional[Path], sheet: Optional[Path] = None):
    """The experiment for a samples command, or None outside one (never an error)."""
    try:
        return command_context(ctx, project).resolve_project(config_path=sheet)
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
    tokens: Optional[Path] = typer.Option(
        None, "--tokens", help="Token vocabulary YAML (default: the built-in tokens and your own)."),
    force: bool = typer.Option(False, "--force", help="Replace OUTPUT if it exists."),
    project: Optional[Path] = typer.Option(None, "--experiment",
                                           help="Experiment directory (for remote_hpc aliases)."),
    json_output: bool = JSON_OPTION,
):
    """Write a sample sheet from a FASTQ directory and naming patterns."""
    from nerd.fastq_sources import FastqSourceError
    from nerd.samples import InferError, infer_sheet, parse_sets

    if json_output:
        set_json_logging(ctx)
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
    project: Optional[Path] = typer.Option(None, "--experiment",
                                           help="Experiment whose inputs and lab count as defined."),
    json_output: bool = JSON_OPTION,
):
    """Report every problem create would hit in a sample sheet (exit 0/3/1)."""
    from nerd.samples import build_catalog, check_sheet, report_exit_code
    from nerd.samples.check import format_issue

    if json_output:
        set_json_logging(ctx)
    project_cfg = _samples_project(ctx, project, sheet)
    if project is not None and project_cfg is None:
        typer.echo("samples check failed: no nerd experiment at %s" % project, err=True)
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
    report["experiment_root"] = str(project_cfg.root) if project_cfg else None
    code = report_exit_code(report)
    report["status"] = {0: "ok", 3: "warnings", 1: "errors"}[code]
    if json_output:
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
        raise typer.Exit(code=code)
    sources = (["experiment %s (inputs store and lab)" % project_cfg.root] if project_cfg else []) + [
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
    tokens: Optional[Path] = typer.Option(
        None, "--tokens", help="Token vocabulary YAML (default: the built-in tokens and your own)."),
    json_output: bool = JSON_OPTION,
):
    """List the [tokens] a naming pattern can use."""
    from nerd.samples import list_tokens

    entries = list_tokens(tokens)
    if json_output:
        typer.echo(json.dumps(entries, indent=2, ensure_ascii=False))
        return
    table = Table("token", "column", "meaning")
    for entry in entries:
        table.add_row(escape(entry["token"]), entry["column"] or "-", escape(entry["description"]))
    Console().print(table)
    typer.echo("Text between tokens must match literally; a token takes everything up to "
               "the next literal. [*] ignores a segment.")
