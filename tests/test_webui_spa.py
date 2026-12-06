"""nerd ui serves the built 4.6 web UI from nerd/webui/dist."""
import asyncio

import pytest

pytest.importorskip("fastapi")

from nerd.webui import spa  # noqa: E402


def _get(app, path):
    """One GET through the ASGI app (TestClient needs httpx, which nerd does not install)."""
    sent = []
    calls = []
    done = None

    async def receive():
        # the request once; then the client stays connected until the response is complete
        nonlocal done
        calls.append(1)
        if len(calls) == 1:
            return {"type": "http.request", "body": b"", "more_body": False}
        done = done or asyncio.Event()
        await done.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        nonlocal done
        sent.append(msg)
        if msg["type"] == "http.response.body" and not msg.get("more_body"):
            done = done or asyncio.Event()
            done.set()

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
             "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"", "headers": [],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80)}
    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], dict((k.decode(), v.decode()) for k, v in start["headers"]), body.decode()


def _dist(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><div id=root></div>")
    (tmp_path / "assets" / "app.js").write_text("console.log(1)")
    return tmp_path


def test_serves_index_and_assets(tmp_path):
    app = spa.make_app(dist=_dist(tmp_path))
    status, headers, body = _get(app, "/")
    assert status == 200 and "root" in body
    assert headers["cache-control"] == "no-cache"
    assert _get(app, "/assets/app.js")[2] == "console.log(1)"
    assert _get(app, "/nothing.js")[0] == 404


def test_mounts_an_api_under_api(tmp_path):
    from fastapi import FastAPI

    api = FastAPI()
    api.get("/me")(lambda: {"netid": "ekc"})
    status, _, body = _get(spa.make_app(api=api, dist=_dist(tmp_path)), "/api/me")
    assert status == 200 and '"netid":"ekc"' in body.replace(" ", "")


def test_missing_build_names_the_fix(tmp_path):
    assert not spa.dist_ready(tmp_path)
    with pytest.raises(FileNotFoundError, match="npm run build"):
        spa.make_app(dist=tmp_path)
