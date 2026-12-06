"""Which experiment a command works in: --experiment, the config's, the cwd's, NERD_EXPERIMENT.

The renamed spellings (`nerd project`, `--project`, `NERD_PROJECT`) and 0.2
folders are refused with one line naming the replacement.
"""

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

    for argv in (["--experiment", str(root), "task", "list"], ["task", "list", "--experiment", str(root)]):
        result = cli_runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        assert "No tasks found" in result.output
    # Listing reads; it creates no results file, and nothing in the cwd.
    assert _store_files(tmp_path) == ["proj/.nerd/inputs.sqlite"]


def test_listing_without_a_project_fails_without_writing(cli_runner, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NERD_EXPERIMENT", raising=False)

    result = cli_runner.invoke(app, ["task", "list"])

    assert result.exit_code == 1
    assert "No NERD experiment found" in result.output
    assert "Traceback" not in result.output
    assert list(tmp_path.iterdir()) == []


def test_lifecycle_commands_take_tsk_ids_in_the_selected_project(cli_runner, tmp_path, monkeypatch):
    root = _init(cli_runner, tmp_path / "proj")
    monkeypatch.chdir(tmp_path)

    unknown = "tsk_" + "0" * 32
    result = cli_runner.invoke(app, ["task", "show", unknown, "--experiment", str(root)])
    assert result.exit_code == 1
    assert "Task %s is not one of" % unknown in result.output
    assert "hint: Run `nerd task list`" in result.output

    # 0.2's integer task IDs are a usage error (exit 2) with a hint, before any project is read.
    for command in ("show", "logs", "wait", "watch", "collect", "cancel", "retry"):
        result = cli_runner.invoke(app, ["task", command, "1", "--experiment", str(root)])
        assert result.exit_code == 2, (command, result.output)
        assert "'1' is not a task ID" in result.output
        assert "nerd task list" in result.output
    assert _store_files(tmp_path) == ["proj/.nerd/inputs.sqlite"]


def test_a_loose_database_in_a_parent_is_not_a_project(cli_runner, tmp_path, monkeypatch):
    # Only .nerd/experiment.toml (or --experiment, or NERD_EXPERIMENT) selects an experiment.
    shutil.copy(LEGACY_FIXTURE, tmp_path / "nerd.sqlite")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    monkeypatch.delenv("NERD_EXPERIMENT", raising=False)

    result = cli_runner.invoke(app, ["task", "list"])

    assert result.exit_code == 1
    assert "No NERD experiment found" in result.output


ZERO_TWO_HINT = ("hint: Create an experiment with `nerd experiment new` and re-import its samples with "
                 "`nerd create samples`.")


def _zero_two(root, *, database=True):
    """A 0.2 project folder: .nerd/project.toml, and (by default) its .nerd/nerd.sqlite."""
    (root / ".nerd").mkdir(parents=True)
    (root / ".nerd" / "project.toml").write_text(
        '[project]\nname = "old"\n\n[paths]\ndatabase = ".nerd/nerd.sqlite"\noutput = "outputs"\n')
    if database:
        shutil.copy(LEGACY_FIXTURE, root / ".nerd" / "nerd.sqlite")
    return root


def test_a_0_2_project_is_refused_with_the_fix(cli_runner, tmp_path, monkeypatch):
    root = _zero_two(tmp_path / "old")
    before = (root / ".nerd" / "nerd.sqlite").read_bytes()
    monkeypatch.chdir(root)

    for argv in (["task", "list"], ["status"], ["db", "summary"], ["query", "SELECT 1"], ["experiment", "open"]):
        result = cli_runner.invoke(app, argv)
        assert result.exit_code == 1, (argv, result.output)
        assert "is a nerd 0.2 database, which this nerd does not read or migrate" in result.output
        assert ZERO_TWO_HINT in result.output
        assert "Traceback" not in result.output
    assert (root / ".nerd" / "nerd.sqlite").read_bytes() == before
    assert not (root / ".nerd" / "inputs.sqlite").exists()


def test_a_0_2_project_file_without_its_database_is_refused(cli_runner, tmp_path, monkeypatch):
    root = _zero_two(tmp_path / "old", database=False)
    (root / "sub").mkdir()
    monkeypatch.chdir(root / "sub")
    for argv in (["status"], ["--experiment", str(root), "status"], ["status", "--experiment", str(root)],
                 ["experiment", "open", str(root)], ["doctor", "--offline"]):
        result = cli_runner.invoke(app, argv)
        assert result.exit_code == 1, (argv, result.output)
        assert "is a nerd 0.2 project (.nerd/project.toml, no .nerd/experiment.toml)" in result.output
        assert ZERO_TWO_HINT.replace("hint: ", "") in result.output
        assert "Traceback" not in result.output
    assert sorted(p.name for p in (root / ".nerd").iterdir()) == ["project.toml"]


def test_experiment_new_in_a_0_2_folder_makes_an_experiment_beside_it(cli_runner, tmp_path, monkeypatch):
    root = _zero_two(tmp_path / "old")
    result = cli_runner.invoke(app, ["experiment", "new", str(root), "--existing"])
    assert result.exit_code == 0, result.output
    monkeypatch.chdir(root)
    status = cli_runner.invoke(app, ["status"])
    assert status.exit_code == 0, status.output
    assert sorted(p.name for p in (root / ".nerd").iterdir()) == [
        "experiment.toml", "inputs.sqlite", "nerd.sqlite", "project.toml"]


@pytest.mark.parametrize("argv, old, new", [
    (["project", "new", "x"], "nerd project new", "nerd experiment new"),
    (["project", "open"], "nerd project open", "nerd experiment open"),
    (["project", "list", "--json"], "nerd project list", "nerd experiment list"),
    (["project"], "nerd project", "nerd experiment"),
])
def test_the_project_group_is_refused_naming_experiment(cli_runner, tmp_path, monkeypatch, argv, old, new):
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
    assert result.output.splitlines()[0] == "Error: `%s` was renamed `%s`." % (old, new)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("argv", [
    ["--project", "X", "status"],
    ["status", "--project", "X"],
    ["status", "--project=X"],
    ["run", "mut_count", "--project", "X", "--dry-run"],
    ["create", "samples", "sheet.csv", "--project", "X"],
    ["webui", "view", "--project", "X"],
    ["executor", "list", "--project", "X"],
    ["defaults", "show", "--project", "X"],
    ["config", "where", "user.netid", "--project", "X"],
])
def test_the_project_flag_is_refused_naming_experiment(cli_runner, tmp_path, monkeypatch, argv):
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
    assert result.output.splitlines() == [
        "Error: --project was renamed --experiment.",
        "hint: nerd 0.3 calls a folder with .nerd/ an experiment: pass --experiment PATH."]
    assert list(tmp_path.iterdir()) == []


def test_the_web_ui_short_project_flag_is_refused_naming_e(cli_runner, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(app, ["webui", "view", "-p", "X"])
    assert result.exit_code == 2, result.output
    assert result.output.splitlines() == [
        "Error: -p was renamed -e (--experiment).",
        "hint: nerd 0.3 calls a folder with .nerd/ an experiment: pass --experiment PATH."]
    assert list(tmp_path.iterdir()) == []


def test_a_value_after_double_dash_is_not_a_flag(cli_runner, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(app, ["query", "--", "--project"])
    assert "--project was renamed" not in result.output


def test_nerd_project_variable_is_refused_naming_nerd_experiment(tmp_path, cli_runner):
    root = _init(cli_runner, tmp_path / "exp")
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ContextResolutionError, match="NERD_PROJECT is set, but nerd 0.3 reads NERD_EXPERIMENT") \
            as raised:
        ProjectContext().resolve_project(environ={"NERD_PROJECT": str(root)}, cwd=outside)
    assert raised.value.hint == "Rename it: export NERD_EXPERIMENT=%s" % root
    # NERD_EXPERIMENT wins when both are set.
    both = {"NERD_PROJECT": str(root), "NERD_EXPERIMENT": str(root)}
    assert ProjectContext().resolve_project(environ=both, cwd=outside).root == root.resolve()


def test_context_precedence_is_explicit_then_config_then_cwd_then_environment(tmp_path, cli_runner):
    roots = {name: _init(cli_runner, tmp_path / name) for name in ("explicit", "configured", "cwd", "env")}
    config = roots["configured"] / "c.yaml"
    config.write_text("run:\n  label: x\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    env = {"NERD_EXPERIMENT": str(roots["env"])}

    def chosen(context, **kwargs):
        return context.resolve_project(environ=env, **kwargs).root

    assert chosen(ProjectContext(project=roots["explicit"]), config_path=config, cwd=roots["cwd"]) == \
        roots["explicit"].resolve()
    assert chosen(ProjectContext(), config_path=config, cwd=outside) == roots["configured"].resolve()
    assert chosen(ProjectContext(), cwd=roots["cwd"]) == roots["cwd"].resolve()
    assert chosen(ProjectContext(), cwd=outside) == roots["env"].resolve()
    with pytest.raises(ContextResolutionError, match="No NERD experiment found"):
        ProjectContext().resolve_project(config_path=outside / "c.yaml", environ={}, cwd=outside,
                                         required=True)
