"""The API app's frame: OpenAPI, the error mapping and experiment resolution."""

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi import APIRouter  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from nerd.api import app as api_app  # noqa: E402
from nerd.api import deps  # noqa: E402
from nerd.errors import NerdUserError, NotOwnerError  # noqa: E402
from nerd.store.errors import LeaseError, PickError  # noqa: E402


def _client_with(route_errors, **kwargs):
    router = APIRouter()
    def raiser_for(exc):
        def raiser():
            raise exc
        return raiser

    for path, exc in route_errors.items():
        router.add_api_route(path, raiser_for(exc), methods=["GET"])
    # No built UI: its mount at "/" would answer the test routes added after it.
    kwargs.setdefault("dist", Path(__file__).parent / "no-built-ui")
    app = api_app.create_app(**kwargs)
    app.include_router(router, prefix="/api/test")
    return TestClient(app)


def test_openapi_is_served_under_api():
    client = TestClient(api_app.create_app())
    response = client.get("/api/openapi.json")
    assert response.status_code == 200
    assert response.json()["info"]["title"] == "nerd"


@pytest.mark.parametrize("exc,status", [
    (NotOwnerError("only ekc", hint="ask ekc"), 403),
    (PickError("not yours"), 403),
    (deps.NotFoundError("no such thing"), 404),
    (LeaseError("busy"), 409),
    (deps.ConflictError("stale revision"), 409),
    (NerdUserError("bad value", hint="fix it"), 400),
])
def test_user_errors_become_json_with_a_status(exc, status):
    client = _client_with({"/boom": exc})
    response = client.get("/api/test/boom")
    assert response.status_code == status
    body = response.json()
    assert body["error"] == str(exc)
    assert body["hint"] == exc.hint
    assert body["type"] == type(exc).__name__


def test_unknown_experiment_is_404(monkeypatch):
    monkeypatch.setattr(deps, "known_experiments", lambda: {})
    with pytest.raises(deps.NotFoundError) as caught:
        deps.experiment_root("exp_" + "0" * 32)
    assert "nerd experiment open" in caught.value.hint


def test_experiment_root_comes_from_the_recent_list(tmp_path, monkeypatch):
    from nerd.services import projects

    root = tmp_path / "exp"
    monkeypatch.setattr(projects, "project_list", lambda: {"experiments": [
        {"path": str(root), "experiment_id": "exp_a", "exists": True},
        {"path": str(tmp_path / "gone"), "experiment_id": "exp_b", "exists": False},
    ]})
    assert deps.experiment_root("exp_a") == root
    with pytest.raises(deps.NotFoundError):
        deps.experiment_root("exp_b")


def test_built_ui_is_served_when_present(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>nerd</title>")
    client = TestClient(api_app.create_app(dist=tmp_path))
    assert "nerd" in client.get("/").text
    assert client.get("/api/openapi.json").status_code == 200


def test_requests_naming_another_host_are_refused():
    client = TestClient(api_app.create_app())
    assert client.get("/api/openapi.json", headers={"host": "localhost:8600"}).status_code == 200
    assert client.get("/api/openapi.json", headers={"host": "127.0.0.1:8600"}).status_code == 200
    assert client.get("/api/openapi.json", headers={"host": "evil.example:8600"}).status_code == 400


@pytest.mark.parametrize("bind,expected", [
    (None, False), ("127.0.0.1", False), ("192.168.1.5", False), ("0.0.0.0", True), ("::", True),
])
def test_allowed_hosts_for_a_bind_address(bind, expected):
    hosts = api_app.allowed_hosts_for(bind)
    assert ("*" in hosts) is expected
    if bind and not expected:
        assert bind in hosts
    assert "localhost" in hosts or expected
