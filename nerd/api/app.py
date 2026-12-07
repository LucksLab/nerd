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

Host check: the server acts as the person who started it (it runs tasks and
writes their results), so it answers only requests whose ``Host`` header names
a loopback address, or the address ``nerd ui --host`` bound. A web page cannot
then reach it through DNS rebinding. JSON bodies already need a CORS preflight,
and no CORS headers are sent, so other origins cannot call it from a browser.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from nerd.errors import NerdUserError, NotOwnerError

try:  # dependencies of every install since 0.3.1
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.middleware.trustedhost import TrustedHostMiddleware
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError("The web API needs fastapi, which this nerd is missing; reinstall nerd (nerd upgrade).") from exc

from nerd.api import deps
from nerd.api.routes import ROUTERS

#: Where the 4.6 build puts the Svelte app (it ships in the wheel).
DIST_DIR = Path(__file__).resolve().parent.parent / "webui" / "dist"

#: Host names the server answers to by default ("testserver" is FastAPI's TestClient).
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1", "[::1]", "testserver")
_WILDCARD_BINDS = ("0.0.0.0", "::", "")


def allowed_hosts_for(bind: Optional[str] = None) -> List[str]:
    """Host headers to accept when serving on ``bind``.

    Loopback always; the bound address too. Binding every interface
    (``0.0.0.0``) accepts any Host header, because the names it is reached by
    are not known; ``nerd ui`` warns before doing that.
    """
    if bind is not None and bind.strip("[]") in _WILDCARD_BINDS:
        return ["*"]
    hosts = list(LOOPBACK_HOSTS)
    if bind and bind not in hosts:
        hosts.append(bind)
    return hosts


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


def create_app(*, dist: Optional[Path] = None, allowed_hosts: Optional[Sequence[str]] = None) -> FastAPI:
    """The API app.

    ``dist`` overrides where the built UI is served from; ``allowed_hosts``
    the Host headers it answers (default: loopback, see :func:`allowed_hosts_for`).
    """
    app = FastAPI(
        title="nerd",
        description="The local nerd API. See docs/design/ui-handoff-v7.md §4.",
        openapi_url="/api/openapi.json",
        docs_url="/api/docs",
        redoc_url=None,
    )

    app.add_middleware(TrustedHostMiddleware,
                       allowed_hosts=list(allowed_hosts) if allowed_hosts is not None else allowed_hosts_for())

    @app.exception_handler(NerdUserError)
    async def _nerd_error(_request: Request, exc: NerdUserError) -> JSONResponse:
        return JSONResponse(status_code=_status(exc), content=error_body(exc))

    for router in ROUTERS:
        app.include_router(router, prefix="/api")

    ui = dist if dist is not None else DIST_DIR
    if (ui / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(ui), html=True), name="ui")
    return app
