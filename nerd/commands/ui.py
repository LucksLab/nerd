"""``nerd ui``: the local web app, the API (``/api``) and, once wave 4.6 builds it, the UI (``/``).

One server for every experiment opened on this computer. With
``--experiment PATH``, or when run inside an experiment, that experiment
is opened first (as ``nerd experiment open``), so it is in the list. The
server binds 127.0.0.1 unless ``--host`` says otherwise: it acts as you,
on your files. ``nerd webui`` (the 0.2 browsers) is unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import typer

from nerd.commands.common import command_context
from nerd.errors import NerdUserError
from nerd.project import ContextResolutionError, ProjectConfigError

#: The default port (the 0.2 browsers use 8420-8423).
UI_DEFAULT_PORT = 8424


def _open_experiment(ctx: typer.Context, project: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Open the experiment named by --experiment (or the one we are in); None when there is none."""
    from nerd.settings.services import project_open

    selected = command_context(ctx, project).resolve_project(required=project is not None)
    if selected is None:
        return None
    return project_open(selected.root)


def ui(
    ctx: typer.Context,
    project: Optional[Path] = typer.Option(
        None, "--experiment", "-e", help="Open this experiment first (default: the one you are in, if any)."),
    port: int = typer.Option(UI_DEFAULT_PORT, "--port", help="Port to serve on."),
    host: str = typer.Option("127.0.0.1", "--host", help="Address to bind; keep 127.0.0.1 unless you mean it."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not open a browser tab."),
) -> None:
    """Open the nerd web app: every experiment you opened, in your browser."""
    try:
        import uvicorn
    except ImportError:
        typer.echo("nerd ui needs uvicorn, which this nerd is missing; reinstall nerd (nerd upgrade).", err=True)
        raise typer.Exit(code=1)
    from nerd.api import create_app
    from nerd.api.app import DIST_DIR, allowed_hosts_for
    from nerd.commands.webui import _ensure_webui_port_available

    try:
        _ensure_webui_port_available(host, port, "nerd ui")
        opened = _open_experiment(ctx, project)
        server_app = create_app(allowed_hosts=allowed_hosts_for(host))
    except (ContextResolutionError, ProjectConfigError, NerdUserError, OSError, ValueError) as exc:
        typer.echo("nerd ui startup failed: %s" % exc, err=True)
        if getattr(exc, "hint", None):
            typer.echo("hint: %s" % exc.hint, err=True)
        raise typer.Exit(code=1)

    url = "http://%s:%s/" % ("[%s]" % host if ":" in host else host, port)
    built = (DIST_DIR / "index.html").is_file()
    typer.echo("Serving nerd at %s" % url)
    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.echo("warning: --host %s lets other computers reach this server, which acts as you on your "
                   "files. Use it only on a network you trust." % host, err=True)
    if opened is not None:
        typer.echo("experiment: %s (%s)" % (opened["name"], opened["root"]))
    if not built:
        typer.echo("The web UI is not built yet (wave 4.6); the API and %sapi/docs work." % url)
    if not no_browser:
        import threading
        import webbrowser

        target = url if built else url + "api/docs"
        threading.Timer(1.0, lambda: webbrowser.open(target)).start()
    uvicorn.Server(uvicorn.Config(server_app, host=host, port=port, log_level="info")).run()


__all__ = ["ui", "UI_DEFAULT_PORT"]
