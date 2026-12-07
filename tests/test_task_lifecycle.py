"""The CLI's lifecycle surface, a detached submit on a named profile, and a task that raises."""

import pytest
from typer.main import get_command

from nerd.cli import app
from nerd.tasks import service
from nerd.tasks.nmr_kinetic_fit import NmrKineticFitTask
from tests.helpers_tasks import as_person, nmr_project
from tests.tasks_store_helpers import query, results_file

TASK_COMMANDS = {"list", "show", "wait", "logs", "collect", "cancel", "retry", "watch"}


def test_lifecycle_command_inventory_is_available():
    commands = get_command(app).commands
    assert {"run", "task", "status"} <= set(commands)
    assert TASK_COMMANDS <= set(commands["task"].commands)


def test_detached_submit_uses_the_project_and_the_named_executor_profile(cli_runner, tmp_path):
    root, config = nmr_project(tmp_path, executors={"quest": {"type": "local"}, "laptop": {"type": "local"}})
    as_person("ekc")
    result = cli_runner.invoke(app, ["--experiment", str(root), "run", "nmr_kinetic_fit", str(config),
                                     "--detach", "--profile", "quest"])

    assert result.exit_code == 0, result.output
    (task,) = query(results_file(root), "SELECT id, backend, state, task_name FROM core_tasks")
    assert (task["backend"], task["state"], task["task_name"]) == ("quest", "completed", "nmr_kinetic_fit")
    assert task["id"] in result.output


def test_a_task_that_raises_is_durably_failed_and_releases_its_claims(tmp_path, monkeypatch):
    root, config = nmr_project(tmp_path)

    def broken(self, run, unit):
        raise ValueError("representative output validation failure")

    monkeypatch.setattr(NmrKineticFitTask, "run_unit", broken)
    with pytest.raises(ValueError, match="representative output validation failure"):
        service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")

    (task,) = query(results_file(root), "SELECT id, state, ended_at, message FROM core_tasks")
    assert task["state"] == "failed"
    assert task["ended_at"] is not None
    assert task["message"] == "ValueError: representative output validation failure"
    (attempt,) = query(results_file(root), "SELECT state, executor_type FROM core_scheduler_attempts")
    assert tuple(attempt) == ("validation_failed", "controller")
    # Claimed results are released as failed, so the next launch retries them in place.
    assert {r[0] for r in query(results_file(root), "SELECT status FROM results")} == {"failed"}
