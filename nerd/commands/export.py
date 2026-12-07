"""``nerd export``: results as CSV (the most recent usable result of each subject)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, List, Optional

import typer

from nerd.commands.common import PROJECT_OPTION, fail, open_reader, resolve_project, task_id_arg
from nerd.errors import NerdUserError

export_app = typer.Typer(no_args_is_help=True,
                         help="Export results as CSV (the most recent usable result of each subject).")


def _export(ctx: typer.Context, name: str, output: Optional[Path], project: Optional[Path],
            owner: Optional[str], *, names: str, **options: Any) -> None:
    """Write export ``name``; ``names`` says what the positional arguments name, for the usage error."""
    from nerd.read import Selection, export_csv

    chosen = sum(1 for key, value in options.items() if key != "task_id" and value)
    if chosen + (options.get("task_id") is not None) != 1:
        typer.echo("Error: Choose exactly one of %s, --all or --task-id." % names, err=True)
        raise typer.Exit(code=2)
    root, conn = open_reader(ctx, project, "Export")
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
        fail(ctx, "Export failed", exc)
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
_EXPORT_TASK = typer.Option(None, "--task-id", callback=task_id_arg, help="Only results this task (tsk_...) recorded.")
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
    project: Optional[Path] = PROJECT_OPTION,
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
    project: Optional[Path] = PROJECT_OPTION,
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
    project: Optional[Path] = PROJECT_OPTION,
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
    project: Optional[Path] = PROJECT_OPTION,
) -> None:
    """Export NMR kinetic fits (kdeg or kadd per reaction)."""
    _export(ctx, "nmr_kinetic_fit", output, project, owner, names="NMR reaction IDs",
            reactions=reactions or None, all_reactions=all_reactions, task_id=task_id)


@export_app.command("entries")
def export_entries(
    ctx: typer.Context,
    output: Path = typer.Option(..., "--output", "-o", help="Folder to write the entry files into."),
    from_db: Optional[Path] = typer.Option(
        None, "--from-db", help="A nerd 0.2 nerd.sqlite or a 0.3 inputs.sqlite (default: this experiment's)."),
    from_lab: bool = typer.Option(False, "--lab", help="Export the lab registry's constructs, buffers and sequencing runs."),
    kind: Optional[str] = typer.Option(
        None, "--kind", help="construct, buffer, seqrun or a comma-separated list (default: all)."),
    name: Optional[str] = typer.Option(None, "--name", help="Only these names or disp_names, comma-separated."),
    force: bool = typer.Option(False, "--force", help="Replace entry files that already exist."),
    json_output: bool = typer.Option(False, "--json", help="Write only JSON to stdout."),
    project: Optional[Path] = PROJECT_OPTION,
) -> None:
    """Write constructs, buffers and sequencing runs as .construct, .buffer and .seqrun files.

    One small YAML file per entry, named from its disp_name (or run name).
    A construct keeps its numbering (sites and regions). Import them with
    `nerd create entries` (an experiment) or `nerd lab import` (the lab).
    """
    import json

    from nerd.inputs import entries

    try:
        kinds = [entries.normalize_kind(part) for part in (kind or "").split(",") if part.strip()] \
            or list(entries.SECTION)
        skipped: List[str] = []
        if from_lab and from_db is not None:
            typer.echo("Error: Choose one of --from-db and --lab.", err=True)
            raise typer.Exit(code=2)
        if from_lab:
            from nerd.settings.services import current_lab

            lab = current_lab(None)
            records, source = entries.from_lab(lab.root, kinds, skipped), "lab %s" % lab.root
        else:
            path = from_db if from_db is not None else resolve_project(ctx, project).inputs_store
            records, source = entries.from_database(path, kinds, skipped), str(Path(path).expanduser())
        chosen = entries.select(records, (name or "").split(","))
        if name and not chosen:
            raise NerdUserError("No entry in %s is named %s." % (source, name),
                                hint="Leave --name out to export every entry.")
        report = entries.export_entries(chosen, output, source=source, force=force)
        report.skipped[:0] = skipped
    except typer.Exit:
        raise
    except Exception as exc:
        fail(ctx, "Export failed", exc)
    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    plural = {"construct": "constructs", "buffer": "buffers", "sequencing_run": "sequencing runs"}
    counts = ", ".join("%d %s" % (count, plural[k] if count != 1 else k.replace("_", " "))
                       for k, count in report.counts.items()) or "nothing"
    typer.echo("Wrote %s to %s" % (counts, Path(output).expanduser()))
    for line in report.skipped:
        typer.echo("skipped: %s" % line, err=True)


@export_app.command("probe_timecourse", hidden=True,
                    context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def export_probe_timecourse(ctx: typer.Context) -> None:
    """Renamed in 0.3: nerd export timecourse."""
    typer.echo("Error: `nerd export probe_timecourse` was renamed `nerd export timecourse`.", err=True)
    typer.echo("hint: Name groups by label (nerd export timecourse 70_3) and tasks by tsk_ ID.", err=True)
    raise typer.Exit(code=2)
