"""The FastAPI app: routers under ``/api``, nerd errors as JSON, the built UI at ``/``.

OpenAPI is published at ``/api/openapi.json``; the 4.6 frontend generates its
TypeScript types from it.

Errors: a :class:`~nerd.errors.NerdUserError` becomes
``{"error": message, "hint": hint, "type": class name}`` with a status that
says who must act:

* 403: :class:`~nerd.errors.NotOwnerError` (only the owner may do this);
* 404: :class:`~nerd.api.deps.NotFoundError` (no such experiment, result, ...);
* 409: :class:`~nerd.store.errors.LeaseError` (another writer holds the file)
  and :class:`~nerd.api.deps.ConflictError` (a stale draft revision, ...);
* 400: every other user error.

Anything else is a bug: FastAPI answers 500 and the server log has the traceback.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from nerd.errors import NerdUserError, NotOwnerError

try:  # the webui extra
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.staticfiles import StaticFiles
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError('The web API needs the webui extra: pip install -e ".[webui]"') from exc

from nerd.api import deps
from nerd.api.routes import ROUTERS

#: Where the 4.6 build puts the Svelte app (it ships in the wheel).
DIST_DIR = Path(__file__).resolve().parent.parent / "webui" / "dist"


def _status(exc: NerdUserError) -> int:
    from nerd.store.errors import LeaseError

    if isinstance(exc, NotOwnerError):
        return 403
    if isinstance(exc, deps.NotFoundError):
        return 404
    if isinstance(exc, (LeaseError, deps.ConflictError)):
        return 409
    return 400


def error_body(exc: NerdUserError) -> dict:
    return {"error": str(exc), "hint": exc.hint, "type": type(exc).__name__}


def create_app(*, dist: Optional[Path] = None) -> FastAPI:
    """The API app. ``dist`` overrides where the built UI is served from."""
    app = FastAPI(
        title="nerd",
        description="The local nerd API. See docs/design/ui-handoff-v7.md §4.",
        openapi_url="/api/openapi.json",
        docs_url="/api/docs",
        redoc_url=None,
    )

    @app.exception_handler(NerdUserError)
    async def _nerd_error(_request: Request, exc: NerdUserError) -> JSONResponse:
        return JSONResponse(status_code=_status(exc), content=error_body(exc))

    for router in ROUTERS:
        app.include_router(router, prefix="/api")

    ui = dist if dist is not None else DIST_DIR
    if (ui / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(ui), html=True), name="ui")
    return app
