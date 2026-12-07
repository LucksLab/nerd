"""Lifecycle views must work for tasks run in this process with ``nerd run``."""

import json

import pytest

from nerd.cli import app
from nerd.errors import NerdUserError
from nerd.scheduler import lifecycle
from nerd.tasks import service
from nerd.tasks.session import open_session
from tests.helpers_tasks import as_person, nmr_project

MISSING = "tsk_" + "0" * 32


@pytest.fixture
def synchronous_run(tmp_path):
    root, config = nmr_project(tmp_path)
    as_person("ekc")
    outcome = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")
    assert outcome.status == "completed"
    session = open_session(root, "ekc")
    yield root, config, session, outcome
    session.close()


def test_an_in_process_task_is_described_by_its_controller_attempt(synchronous_run):
    _, _, session, outcome = synchronous_run

    row = service.reconcile(session, outcome.task_id)

    assert row["task_id"] == outcome.task_id
    assert row["task_state"] == "completed"
    assert row["executor_type"] == lifecycle.CONTROLLER
    assert row["scheduler_attempt_id"] == "%s/1" % outcome.task_id
    assert row["scheduler_state"] == "completed"


def test_suggested_next_action_succeeds_for_an_in_process_task(cli_runner, synchronous_run):
    root, _, _, outcome = synchronous_run
    assert outcome.summary.next_actions == ["nerd task show %s" % outcome.task_id]

    shown = cli_runner.invoke(app, ["--experiment", str(root), "task", "show", outcome.task_id])
    as_json = cli_runner.invoke(app, ["--experiment", str(root), "task", "show", outcome.task_id, "--json"])

    assert shown.exit_code == 0, shown.output
    assert "completed" in shown.output
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.stdout)
    assert payload["status"] == "completed"
    assert payload["task_id"] == outcome.task_id
    assert payload["metrics"]["executor_type"] == lifecycle.CONTROLLER


@pytest.mark.parametrize("action", [service.cancel, service.retry, service.collect])
def test_scheduler_only_actions_explain_in_process_tasks(synchronous_run, action):
    _, _, session, outcome = synchronous_run

    with pytest.raises(ValueError, match="ran inside nerd, so there is nothing to"):
        action(session, outcome.task_id)


def test_scheduler_only_actions_exit_1_with_the_reason(cli_runner, synchronous_run):
    root, _, _, outcome = synchronous_run

    result = cli_runner.invoke(app, ["--experiment", str(root), "task", "cancel", outcome.task_id])

    assert result.exit_code == 1
    assert "ran inside nerd, so there is nothing to cancel" in result.output


def test_missing_task_is_reported_as_missing(cli_runner, synchronous_run):
    root, _, session, _ = synchronous_run

    with pytest.raises(NerdUserError, match="Task %s is not one of ppl_ekc's tasks" % MISSING):
        service.reconcile(session, MISSING)
    shown = cli_runner.invoke(app, ["--experiment", str(root), "task", "show", MISSING])
    assert shown.exit_code == 1
    assert "nerd task list" in shown.output
    # 0.2's integer IDs are a usage error, not a lookup.
    assert cli_runner.invoke(app, ["--experiment", str(root), "task", "show", "999"]).exit_code == 2


@pytest.fixture
def cached_run(synchronous_run):
    root, config, session, first = synchronous_run
    cached = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")
    assert cached.status == "cached"
    assert cached.summary.counts["cached"] == 2 and cached.summary.counts["attempted"] == 0
    return root, session, first, cached


def test_task_list_includes_cached_tasks_without_reconciling_them(cli_runner, cached_run, monkeypatch):
    root, _, first, cached = cached_run

    def unexpected_reconcile(records, task_id, handler=None):
        raise AssertionError("finished task %s was sent for reconciliation" % task_id)

    monkeypatch.setattr(lifecycle, "reconcile", unexpected_reconcile)
    result = cli_runner.invoke(app, ["--experiment", str(root), "task", "list"])

    assert result.exit_code == 0, result.output
    assert "cached" in result.output
    assert cached.task_id in result.output and first.task_id in result.output


@pytest.mark.parametrize("waiter", [service.wait, service.watch])
def test_waiting_on_a_cached_task_returns_immediately(cached_run, waiter):
    _, session, _, cached = cached_run

    def unexpected_sleep(seconds):
        raise AssertionError("waited on a task that is already finished")

    row = waiter(session, cached.task_id, sleep=unexpected_sleep)

    assert row["task_state"] == "cached"
