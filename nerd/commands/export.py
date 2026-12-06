"""``nerd export``: results as CSV (the most recent usable result of each subject)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, List, Optional

import typer

from nerd.commands.common import PROJECT_OPTION, fail, open_reader, task_id_arg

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


@export_app.command("probe_timecourse", hidden=True,
                    context_settings={"allow_extra_args": True, "ignore_unknown_options": True})


def export_probe_timecourse(ctx: typer.Context) -> None:
    """Renamed in 0.3: nerd export timecourse."""
    typer.echo("Error: `nerd export probe_timecourse` was renamed `nerd export timecourse`.", err=True)
    typer.echo("hint: Name groups by label (nerd export timecourse 70_3) and tasks by tsk_ ID.", err=True)
    raise typer.Exit(code=2)
