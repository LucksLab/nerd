"""Command-line interface for NERD, powered by Typer.

This module holds the ``app`` (the ``nerd`` entry point, ``nerd.cli:app``)
and its global options, and assembles the command groups. Each command
lives in a module of :mod:`nerd.commands` and is a thin wrapper: it parses
flags, calls :mod:`nerd.services` (or a library module that is already
a plain function, such as :mod:`nerd.read` for exports and queries), and
prints. The settings commands (setup, lab, experiment,
executor, defaults, config where) are registered by
:func:`nerd.settings.commands.register`.

``--project`` (renamed ``--experiment``) is refused, on every command, by
:class:`RootGroup` before any command parses its options.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from typer.core import TyperGroup

from nerd.commands import config as config_commands
from nerd.commands import create as create_commands
from nerd.commands import db as db_commands
from nerd.commands import describe as describe_commands
from nerd.commands import doctor as doctor_commands
from nerd.commands import export as export_commands
from nerd.commands import plugin as plugin_commands
from nerd.commands import project as project_commands
from nerd.commands import query as query_commands
from nerd.commands import results as results_commands
from nerd.commands import run as run_commands
from nerd.commands import samples as samples_commands
from nerd.commands import status as status_commands
from nerd.commands import task as task_commands
from nerd.commands import ui as ui_commands
from nerd.commands import upgrade as upgrade_commands
from nerd.commands import webui as webui_commands
from nerd.project import ProjectContext
from nerd.utils.logging import setup_logger

#: Global and per-command flags renamed in 0.3: old -> new.
RENAMED_FLAGS = {"--project": "--experiment"}
#: Command groups renamed in 0.3: old -> (new, its subcommands).
RENAMED_GROUPS = {"project": ("experiment", ("new", "open", "list"))}


def refuse_renamed_flags(args) -> None:
    """Exit 2 naming the replacement when ``args`` use a renamed flag (before any ``--``)."""
    from nerd.commands.common import usage_error

    for arg in args:
        if arg == "--":
            return
        flag = str(arg).split("=", 1)[0]
        if flag in RENAMED_FLAGS:
            usage_error("%s was renamed %s." % (flag, RENAMED_FLAGS[flag]),
                        "nerd 0.3 calls a folder with .nerd/ an experiment: pass %s PATH."
                        % RENAMED_FLAGS[flag])


def refuse_renamed_group(args) -> None:
    """Exit 2 naming the replacement when ``args`` start with a renamed group (``nerd project ...``)."""
    from nerd.commands.common import usage_error

    if not args or args[0] not in RENAMED_GROUPS:
        return
    old, (new, subcommands) = args[0], RENAMED_GROUPS[args[0]]
    sub = " %s" % args[1] if len(args) > 1 and args[1] in subcommands else ""
    usage_error("`nerd %s%s` was renamed `nerd %s%s`." % (old, sub, new, sub),
                "nerd 0.3 calls a folder with .nerd/ an experiment: `nerd %s %s`."
                % (new, "|".join(subcommands)))


class RootGroup(TyperGroup):
    """The ``nerd`` group: refuses renamed flags and command groups, naming the new ones."""

    def parse_args(self, ctx, args):
        refuse_renamed_flags(args)
        return super().parse_args(ctx, args)

    def resolve_command(self, ctx, args):
        refuse_renamed_group(args)
        return super().resolve_command(ctx, args)


app = typer.Typer(
    cls=RootGroup,
    no_args_is_help=True,
    help="NERD: A toolkit for quantitative analysis of RNA reactivity, energetics, and kinetics.",
    context_settings={"help_option_names": ["-h", "--help"]},
)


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
    project: Optional[Path] = typer.Option(
        None, "--experiment", help="Experiment root or direct .nerd/experiment.toml path."),
    log_file: Optional[Path] = typer.Option(None, "--log-file", help="Write NERD logs to this file."),
):
    """Initialize invocation-scoped experiment and logging context."""
    ctx.obj = {
        "project_context": ProjectContext(project=project),
        "verbose": verbose,
        "log_file": log_file, "quiet": quiet, "no_color": no_color,
    }
    setup_logger(logfile=log_file, verbose=verbose, quiet=quiet, no_color=no_color)


# Commands, in the order `nerd --help` lists them.
app.add_typer(create_commands.create_app, name="create")
app.command("run", epilog=run_commands._workflow_epilog())(run_commands.run)
app.add_typer(results_commands.results_app, name="results")
app.command("status")(status_commands.status)
app.command("query")(query_commands.query)
app.command("demo")(project_commands.demo)
app.command("init")(project_commands.project_init)
app.command("describe")(describe_commands.describe)
app.command("doctor")(doctor_commands.doctor)
app.add_typer(task_commands.task_app, name="task")
app.add_typer(samples_commands.samples_app, name="samples")
app.add_typer(plugin_commands.plugin_app, name="plugin")
app.add_typer(plugin_commands.image_app, name="image")
app.add_typer(db_commands.db_app, name="db")
app.add_typer(config_commands.config_app, name="config")
app.add_typer(export_commands.export_app, name="export")
app.add_typer(webui_commands.webui_app, name="webui")
app.command("ui")(ui_commands.ui)
app.command("upgrade")(upgrade_commands.upgrade)

# Settings commands (wave 4.5a): setup, lab, experiment, config where, executor show.
from nerd.settings.commands import register as _register_settings_commands  # noqa: E402

_register_settings_commands(app, config_commands.config_app, init_command=project_commands.project_init)


if __name__ == "__main__":
    app()
