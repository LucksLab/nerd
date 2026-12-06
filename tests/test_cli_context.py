"""Which project a command works in: --project, the config's project, the cwd's, NERD_PROJECT."""

import shutil
from pathlib import Path

import pytest

from nerd.cli import app
from nerd.project import ContextResolutionError, ProjectContext

LEGACY_FIXTURE = Path(__file__).parent / "data" / "legacy_v0.sqlite"


def _init(cli_runner, root):
    result = cli_runner.invoke(app, ["init", str(root)])
    assert result.exit_code == 0, result.output
    return root


def _store_files(folder):
    return sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*.sqlite"))


def test_explicit_project_is_used_for_task_listing(cli_runner, tmp_path, monkeypatch):
    root = _init(cli_runner, tmp_path / "proj")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    for argv in (["--project", str(root), "task", "list"], ["task", "list", "--project", str(root)]):
        result = cli_runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        assert "No tasks found" in result.output
    # Listing reads; it creates no results file, and nothing in the cwd.
    assert _store_files(tmp_path) == ["proj/.nerd/inputs.sqlite"]


def test_listing_without_a_project_fails_without_writing(cli_runner, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NERD_PROJECT", raising=False)

    result = cli_runner.invoke(app, ["task", "list"])

    assert result.exit_code == 1
    assert "No NERD project found" in result.output
    assert "Traceback" not in result.output
    assert list(tmp_path.iterdir()) == []


def test_lifecycle_commands_take_tsk_ids_in_the_selected_project(cli_runner, tmp_path, monkeypatch):
    root = _init(cli_runner, tmp_path / "proj")
    monkeypatch.chdir(tmp_path)

    unknown = "tsk_" + "0" * 32
    result = cli_runner.invoke(app, ["task", "show", unknown, "--project", str(root)])
    assert result.exit_code == 1
    assert "Task %s is not one of" % unknown in result.output
    assert "hint: Run `nerd task list`" in result.output

    # 0.2's integer task IDs are a usage error (exit 2) with a hint, before any project is read.
    for command in ("show", "logs", "wait", "watch", "collect", "cancel", "retry"):
        result = cli_runner.invoke(app, ["task", command, "1", "--project", str(root)])
        assert result.exit_code == 2, (command, result.output)
        assert "'1' is not a task ID" in result.output
        assert "nerd task list" in result.output
    assert _store_files(tmp_path) == ["proj/.nerd/inputs.sqlite"]


def test_a_loose_database_in_a_parent_is_not_a_project(cli_runner, tmp_path, monkeypatch):
    # Only .nerd/project.toml (or --project, or NERD_PROJECT) selects a project.
    shutil.copy(LEGACY_FIXTURE, tmp_path / "nerd.sqlite")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    monkeypatch.delenv("NERD_PROJECT", raising=False)

    result = cli_runner.invoke(app, ["task", "list"])

    assert result.exit_code == 1
    assert "No NERD project found" in result.output


def test_a_0_2_project_is_refused_with_the_fix(cli_runner, tmp_path, monkeypatch):
    root = tmp_path / "old"
    (root / ".nerd").mkdir(parents=True)
    (root / ".nerd" / "project.toml").write_text(
        '[project]\nname = "old"\n\n[paths]\ndatabase = ".nerd/nerd.sqlite"\noutput = "outputs"\n')
    shutil.copy(LEGACY_FIXTURE, root / ".nerd" / "nerd.sqlite")
    before = (root / ".nerd" / "nerd.sqlite").read_bytes()
    monkeypatch.chdir(root)

    for argv in (["task", "list"], ["status"], ["db", "summary"], ["query", "SELECT 1"], ["project", "open"]):
        result = cli_runner.invoke(app, argv)
        assert result.exit_code == 1, (argv, result.output)
        assert "is a nerd 0.2 database, which this nerd does not read or migrate" in result.output
        assert "hint: Create a new project with 'nerd project new'" in result.output
        assert "Traceback" not in result.output
    assert (root / ".nerd" / "nerd.sqlite").read_bytes() == before
    assert not (root / ".nerd" / "inputs.sqlite").exists()


def test_context_precedence_is_explicit_then_config_then_cwd_then_environment(tmp_path, cli_runner):
    roots = {name: _init(cli_runner, tmp_path / name) for name in ("explicit", "configured", "cwd", "env")}
    config = roots["configured"] / "c.yaml"
    config.write_text("run:\n  label: x\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    env = {"NERD_PROJECT": str(roots["env"])}

    def chosen(context, **kwargs):
        return context.resolve_project(environ=env, **kwargs).root

    assert chosen(ProjectContext(project=roots["explicit"]), config_path=config, cwd=roots["cwd"]) == \
        roots["explicit"].resolve()
    assert chosen(ProjectContext(), config_path=config, cwd=outside) == roots["configured"].resolve()
    assert chosen(ProjectContext(), cwd=roots["cwd"]) == roots["cwd"].resolve()
    assert chosen(ProjectContext(), cwd=outside) == roots["env"].resolve()
    with pytest.raises(ContextResolutionError, match="No NERD project found"):
        ProjectContext().resolve_project(config_path=outside / "c.yaml", environ={}, cwd=outside,
                                         required=True)
