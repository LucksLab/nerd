"""Serve the 4.6 web UI: the Svelte app built into ``nerd/webui/dist``.

The app is static files plus a hash router, so serving it needs no Node at
run time. Until the HTTP API (handoff section 4) is mounted under ``/api``,
the page runs on its built-in mock data; open it with ``?api=http`` to talk
to a server that has the API.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

DIST_DIR = Path(__file__).parent / "dist"


def dist_ready(dist: Path = DIST_DIR) -> bool:
    """True when the built app is present (``npm run build`` in webui/)."""
    return (dist / "index.html").is_file()


def make_app(api: Optional[Any] = None, dist: Path = DIST_DIR):
    """A FastAPI app that serves the built UI at ``/`` and, if given, ``api`` under ``/api``."""
    from fastapi import FastAPI
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    if not dist_ready(dist):
        raise FileNotFoundError(
            "The web UI isn't built: %s is missing. Run `npm ci && npm run build` in webui/." % (dist / "index.html")
        )
    app = FastAPI(title="nerd ui", docs_url=None, redoc_url=None, openapi_url=None)
    if api is not None:
        app.mount("/api", api)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(dist / "index.html", headers={"cache-control": "no-cache"})

    app.mount("/", StaticFiles(directory=str(dist)), name="ui")
    return app
