"""``nerd ui``: serves the web API with uvicorn (stubbed here, as the webui tests do)."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from nerd.cli import app  # noqa: E402
from nerd.commands.ui import UI_DEFAULT_PORT  # noqa: E402
from nerd.settings.user import load_user_config  # noqa: E402

from tests.helpers_api_runs import EXP, make_api_experiment  # noqa: E402


@pytest.fixture
def served(monkeypatch):
    """A fake uvicorn.Server and webbrowser.open that record what they were given."""
    observed = {"opened": []}
    monkeypatch.setattr("nerd.commands.webui._ensure_webui_port_available", lambda *args: None)

    class FakeServer:
        def __init__(self, config):
            observed.update(app=config.app, host=config.host, port=config.port)

        def run(self):
            observed["ran"] = True

    class Timer:
        def __init__(self, delay, call):
            self.call = call

        def start(self):
            self.call()

    monkeypatch.setattr("uvicorn.Server", FakeServer)
    monkeypatch.setattr("threading.Timer", Timer)
    monkeypatch.setattr("webbrowser.open", lambda url: observed["opened"].append(url))
    return observed


def test_ui_serves_the_api_on_localhost(cli_runner, served, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(app, ["ui", "--no-browser"])
    assert result.exit_code == 0, result.output
    assert served["ran"] is True and served["host"] == "127.0.0.1" and served["port"] == UI_DEFAULT_PORT
    assert "Serving nerd at http://127.0.0.1:%d/" % UI_DEFAULT_PORT in result.output
    paths = served["app"].openapi()["paths"]
    assert "/api/me" in paths and "/api/experiments/{e}/run" in paths
    assert served["opened"] == []


def test_ui_without_a_built_frontend_says_the_api_still_works(cli_runner, served, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("nerd.api.app.DIST_DIR", tmp_path / "no-dist")
    result = cli_runner.invoke(app, ["ui", "--port", "9123"])
    assert result.exit_code == 0, result.output
    lines = [line for line in result.output.splitlines() if "not built" in line]
    assert lines == ["The web UI is not built yet (wave 4.6); the API and http://127.0.0.1:9123/api/docs work."]
    assert served["opened"] == ["http://127.0.0.1:9123/api/docs"] and served["port"] == 9123


def test_ui_with_an_experiment_opens_it_first(cli_runner, served, tmp_path_factory, tmp_path):
    experiment = make_api_experiment(tmp_path_factory, tmp_path)
    config = load_user_config()
    config.recent_projects = []
    from nerd.settings.user import save_user_config

    save_user_config(config)
    result = cli_runner.invoke(app, ["ui", "--experiment", str(experiment.root), "--no-browser"])
    assert result.exit_code == 0, result.output
    assert "experiment: demo (%s)" % experiment.root in result.output
    assert [item.project_uuid for item in load_user_config().recent_projects] == [EXP]


def test_ui_inside_an_experiment_opens_it(cli_runner, served, tmp_path_factory, tmp_path, monkeypatch):
    experiment = make_api_experiment(tmp_path_factory, tmp_path)
    monkeypatch.chdir(experiment.root)
    result = cli_runner.invoke(app, ["ui", "--no-browser"])
    assert result.exit_code == 0, result.output
    assert "experiment: demo" in result.output


def test_ui_refuses_a_folder_that_is_not_an_experiment(cli_runner, served, tmp_path):
    result = cli_runner.invoke(app, ["ui", "--experiment", str(tmp_path / "nothing"), "--no-browser"])
    assert result.exit_code == 1
    assert "nerd ui startup failed" in result.output and "ran" not in served


def test_ui_refuses_a_busy_port(cli_runner, tmp_path, monkeypatch):
    import socket

    monkeypatch.chdir(tmp_path)
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    try:
        port = holder.getsockname()[1]
        result = cli_runner.invoke(app, ["ui", "--port", str(port), "--no-browser"])
    finally:
        holder.close()
    assert result.exit_code == 1 and "already in use" in result.output
