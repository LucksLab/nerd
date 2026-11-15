"""Characterize database/context selection before the CLI context redesign."""


import pytest

from nerd.cli import app
from nerd.db import api as db_api
from nerd.project import ContextResolutionError, ProjectContext


def _initialized(path):
    conn = db_api.connect(path)
    db_api.init_schema(conn)
    conn.close()


def test_explicit_database_selection_is_used_for_task_listing(
    cli_runner, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    selected_db = tmp_path / "state" / "selected.sqlite"
    _initialized(selected_db)

    result = cli_runner.invoke(app, ["--db", str(selected_db), "task", "list"])

    assert result.exit_code == 0, result.output
    assert "No tasks found" in result.output
    assert selected_db.is_file()
    assert not (tmp_path / "nerd.sqlite").exists()


def test_listing_without_context_does_not_create_database_in_cwd(
    cli_runner, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    result = cli_runner.invoke(app, ["task", "list"])

    assert result.exit_code == 1
    assert "No NERD database context found" in result.output
    assert not (tmp_path / "nerd.sqlite").exists()


def test_database_selector_is_natural_on_lifecycle_command(
    cli_runner, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    selected_db = tmp_path / "selected.sqlite"
    _initialized(selected_db)

    result = cli_runner.invoke(app, ["task", "show", "1", "--db", str(selected_db)])

    assert result.exit_code == 1
    assert "Task 1 does not exist" in result.output
    assert selected_db.exists()
    assert not (tmp_path / "nerd.sqlite").exists()


def test_listing_ignores_loose_database_in_parent(cli_runner, tmp_path, monkeypatch):
    # A nerd.sqlite lying in cwd or a parent is no longer picked up: only a
    # project (.nerd/project.toml), --db/--project, or NERD_PROJECT/NERD_DB.
    _initialized(tmp_path / "nerd.sqlite")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    result = cli_runner.invoke(app, ["task", "list"])

    assert result.exit_code == 1
    assert "No NERD database context found" in result.output


def test_context_precedence_is_explicit_project_then_environment(tmp_path, cli_runner):
    env_db = tmp_path / "environment.sqlite"
    explicit_db = tmp_path / "explicit.sqlite"
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "proj"
    assert cli_runner.invoke(app, ["init", str(root)]).exit_code == 0
    config = root / "c.yaml"
    config.write_text("run:\n  label: x\n")
    env = {"NERD_DB": str(env_db)}

    assert ProjectContext(db=explicit_db).resolve_database(
        config_path=config, environ=env, cwd=outside
    ) == explicit_db
    assert ProjectContext().resolve_database(
        config_path=config, environ=env, cwd=outside
    ) == (root / ".nerd" / "nerd.sqlite").resolve()
    assert ProjectContext().resolve_database(environ=env, cwd=root) == (
        root / ".nerd" / "nerd.sqlite"
    ).resolve()
    assert ProjectContext().resolve_database(environ=env, cwd=outside) == env_db
    with pytest.raises(ContextResolutionError, match="No nerd project found for"):
        ProjectContext().resolve_database(
            config_path=outside / "c.yaml", environ={}, cwd=outside
        )
