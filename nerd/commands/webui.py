"""``nerd webui``: the sample-sheet builder and the read-only browsers."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Optional

import typer

from nerd.commands.common import resolve_project, usage_error
from nerd.errors import NerdUserError
from nerd.project import ContextResolutionError, ProjectConfigError

webui_app = typer.Typer(no_args_is_help=True,
                        help="Build sample sheets, browse inputs, or analyze results in the Web UI.")

WEBUI_DEFAULT_PORTS = {
    "analyze": 8420,
    "create": 8421,
    "edit": 8422,
    "view": 8423,
}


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
        typer.echo("The web UI needs uvicorn, which this nerd is missing; reinstall nerd (nerd upgrade).", err=True)
        raise typer.Exit(code=1)

    try:
        _ensure_webui_port_available(host, port, mode)
        selected = resolve_project(ctx, project)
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
    typer.echo("experiment: %s" % info["experiment_dir"])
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


def _refuse_short_project(value: Optional[str]) -> None:
    """``-p`` was ``--project``'s short form before the rename (``--project`` itself is refused in nerd.cli)."""
    if value is not None:
        usage_error("-p was renamed -e (--experiment).",
                    "nerd 0.3 calls a folder with .nerd/ an experiment: pass --experiment PATH.")


def _webui_command(mode: str, help_text: str):
    def command(
        ctx: typer.Context,
        project: Optional[Path] = typer.Option(
            None, "--experiment", "-e",
            help="Experiment root or direct .nerd/experiment.toml; defaults to experiment discovery."),
        _old_short: Optional[str] = typer.Option(
            None, "-p", hidden=True, expose_value=False, callback=_refuse_short_project),
        host: str = typer.Option("127.0.0.1", "--host"),
        port: int = typer.Option(WEBUI_DEFAULT_PORTS[mode], "--port"),
        open_browser: bool = typer.Option(True, "--open-browser/--no-open-browser"),
    ) -> None:
        _launch_webui(ctx, mode, project, host, port, open_browser)

    command.__name__ = "webui_%s" % mode
    command.__doc__ = help_text
    webui_app.command(mode)(command)
    return command


webui_create = _webui_command("create", "Build sample sheets and import them into the experiment.")
webui_edit = _webui_command("edit", "Browse the experiment's inputs (read-only; editing returns in a later release).")
webui_view = _webui_command("view", "Browse the experiment's inputs and results in a read-only Web UI.")
webui_analyze = _webui_command("analyze", "Interactively compare probing modification rates and time courses.")
