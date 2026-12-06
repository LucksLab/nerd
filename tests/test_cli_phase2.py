"""The `nerd task` command group, and how run --detach and task commands reach nerd.tasks.service."""

from pathlib import Path

from typer.main import get_command

from nerd.cli import app
from tests.helpers_cli import TASK_ID, cli_project, task_row, words


def test_phase2_group_inventory_and_help(cli_runner):
    root = get_command(app)
    task = root.commands["task"]

    assert set(task.commands) == {"list", "show", "logs", "wait", "watch", "collect", "cancel", "retry"}
    assert set(root.commands["image"].commands) == {"inspect", "prepare"}
    assert set(root.commands["plugin"].commands["doctor"].commands) == {"shapemapper"}

    help_result = cli_runner.invoke(app, ["task", "--help"])
    assert help_result.exit_code == 0
    for name in task.commands:
        assert name in help_result.output


def test_run_detach_submits_through_the_service_with_the_project(cli_runner, tmp_path, monkeypatch):
    from nerd.tasks import service

    root = cli_project(tmp_path / "proj")
    config_path = root / "configs" / "config.yaml"
    config_path.parent.mkdir()
    config_path.write_text(
        "run:\n  label: submit-test\n  output_dir: ignored\n"
        "executors:\n  quest:\n    type: local\n  laptop:\n    type: local\n"
        "mut_count:\n  reaction_groups: [rg_1]\n"
    )
    observed = {}

    def fake_submit(workflow, config, *, executor=None, project=None, **kwargs):
        observed.update(workflow=workflow, config=Path(config.source_path), executor=executor,
                        project=Path(project), kwargs=kwargs)
        return service.TaskOutcome(workflow, "submitted", TASK_ID, detached=True)

    def fake_show(session, task_id, *, refresh=True):
        observed.update(session_root=session.root, shown=task_id, refresh=refresh)
        return task_row(task_id, task_name="mut_count")

    monkeypatch.setattr(service, "submit_task", fake_submit)
    monkeypatch.setattr(service, "show_task", fake_show)
    result = cli_runner.invoke(app, [
        "run", "mut_count", str(config_path), "--detach", "--profile", "quest", "--experiment", str(root),
    ])

    assert result.exit_code == 0, result.output
    assert observed == {
        "workflow": "mut_count", "config": config_path.resolve(), "executor": "quest", "project": root,
        "kwargs": {}, "session_root": root.resolve(), "shown": TASK_ID, "refresh": False,
    }
    normalized = words(result.output)
    assert "Task %s · mut_count" % TASK_ID in normalized
    assert "Executor quest · Slurm job fake-41" in normalized
    assert "Attempt ID" not in normalized
    assert not (root / ".nerd" / "results").exists()  # nothing was submitted for real


def test_run_profile_needs_detach_and_dry_run_refuses_detach(cli_runner, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("run:\n  label: x\nmut_count: {missing_only: true}\n")
    profile = cli_runner.invoke(app, ["run", "mut_count", str(config_path), "--profile", "quest"])
    assert profile.exit_code == 2 and "--profile is only supported with --detach." in profile.stderr
    both = cli_runner.invoke(app, ["run", "mut_count", str(config_path), "--dry-run", "--detach"])
    assert both.exit_code == 2 and "--dry-run cannot be combined with --detach." in both.stderr


def test_task_subcommands_share_the_explicit_project(cli_runner, tmp_path, monkeypatch):
    from nerd.tasks import service

    root = cli_project(tmp_path / "proj")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    observed = []

    def fake_reconcile(session, task_id):
        observed.append(("reconcile", session.root, task_id))
        return task_row(task_id)

    def fake_show(session, task_id, *, refresh=True):
        observed.append(("show", session.root, task_id))
        return task_row(task_id)

    monkeypatch.setattr(service, "reconcile", fake_reconcile)
    monkeypatch.setattr(service, "show_task", fake_show)
    result = cli_runner.invoke(app, ["task", "show", TASK_ID, "--experiment", str(root), "--details"])

    assert result.exit_code == 0, result.output
    assert observed == [("reconcile", root.resolve(), TASK_ID), ("show", root.resolve(), TASK_ID)]
    normalized = words(result.output)
    assert "Details" in normalized
    assert "Attempt ID %s/1" % TASK_ID in normalized
    assert "Executor type ssh_slurm" in normalized
    assert "Next" in normalized

    # The same project given to nerd itself, before the command.
    observed.clear()
    again = cli_runner.invoke(app, ["--experiment", str(root), "task", "show", TASK_ID])
    assert again.exit_code == 0, again.output
    assert [entry[1] for entry in observed] == [root.resolve(), root.resolve()]


def test_lifecycle_commands_route_to_the_service(cli_runner, tmp_path, monkeypatch):
    from nerd.tasks import service

    root = cli_project(tmp_path / "proj")
    calls = []
    for name in ("cancel", "retry", "collect"):
        monkeypatch.setattr(service, name, lambda session, task_id, _name=name: calls.append((_name, task_id)))
    monkeypatch.setattr(service, "show_task", lambda session, task_id, *, refresh=True: task_row(task_id))

    for name in ("cancel", "retry", "collect"):
        result = cli_runner.invoke(app, ["task", name, TASK_ID, "--experiment", str(root)])
        assert result.exit_code == 0, result.output
        assert "Deprecated:" not in result.output
    assert calls == [("cancel", TASK_ID), ("retry", TASK_ID), ("collect", TASK_ID)]
    # 0.2's top-level wrapper is gone.
    legacy = cli_runner.invoke(app, ["cancel", TASK_ID, "--experiment", str(root)])
    assert legacy.exit_code == 2 and "No such command 'cancel'" in legacy.output


def test_task_list_filters_are_forwarded(cli_runner, tmp_path, monkeypatch):
    from nerd.tasks import service

    root = cli_project(tmp_path / "proj")
    observed = {}

    def fake_list(session, *, label=None, state=None, task_name=None, limit=50, refresh=True):
        observed.update(root=session.root, label=label, state=state, task_name=task_name, limit=limit,
                        refresh=refresh)
        return []

    monkeypatch.setattr(service, "list_tasks", fake_list)
    result = cli_runner.invoke(app, [
        "task", "list", "--experiment", str(root), "--label", "batch-a",
        "--state", "failed", "--workflow", "mut_count", "--limit", "3",
    ])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "No tasks found."
    assert observed == {"root": root.resolve(), "label": "batch-a", "state": "failed", "task_name": "mut_count",
                        "limit": 3, "refresh": True}

    alias = cli_runner.invoke(app, ["task", "list", "--experiment", str(root), "-w", "nmr_create", "--no-refresh"])
    assert alias.exit_code == 0, alias.output
    assert observed["task_name"] == "create" and observed["refresh"] is False
