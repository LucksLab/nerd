"""Lifecycle views must work for tasks run in-process with ``nerd run``."""

import json

import pytest

from nerd.cli import app
from nerd.db import api as db_api
from nerd.pipeline.tasks.base import Task
from nerd.scheduler import service, store


class _InProcessTask(Task):
    name = "_synchronous_lifecycle"
    scope_kind = "global"

    def prepare(self, cfg):
        return {}, {}

    def command(self, ctx, inputs, params):
        return None

    def consume_outputs(self, ctx, inputs, params, run_dir, task_id=None):
        return {"counts": {"attempted": 2, "succeeded": 2}}


@pytest.fixture
def synchronous_run(tmp_path):
    db_path = tmp_path / "nerd.sqlite"
    conn = db_api.connect(db_path)
    db_api.init_schema(conn)
    cfg = {"run": {"label": "sync", "output_dir": str(tmp_path / "output"), "backend": "local"}}
    summary = _InProcessTask().exec(conn, cfg)
    yield conn, db_path, summary
    conn.close()


def test_synchronous_task_is_described_without_a_scheduler_attempt(synchronous_run):
    conn, _, summary = synchronous_run

    row = service.reconcile(conn, summary.task_id)

    assert row["task_id"] == summary.task_id
    assert row["task_state"] == "completed"
    assert row["executor_type"] == store.SYNCHRONOUS_EXECUTOR
    assert row["scheduler_attempt_id"] is None


def test_suggested_next_action_succeeds_for_synchronous_task(cli_runner, synchronous_run):
    _, db_path, summary = synchronous_run
    assert summary.next_actions == ["nerd task show %s" % summary.task_id]

    shown = cli_runner.invoke(app, ["task", "show", str(summary.task_id), "--db", str(db_path)])
    as_json = cli_runner.invoke(
        app, ["task", "show", str(summary.task_id), "--db", str(db_path), "--json"]
    )

    assert shown.exit_code == 0, shown.output
    assert "completed" in shown.output
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["status"] == "completed"
    assert payload["task_id"] == summary.task_id
    assert payload["metrics"]["executor_type"] == store.SYNCHRONOUS_EXECUTOR


def test_logs_for_in_process_task_point_to_the_run_log(cli_runner, synchronous_run):
    _, db_path, summary = synchronous_run

    result = cli_runner.invoke(app, ["task", "logs", str(summary.task_id), "--db", str(db_path)])

    assert result.exit_code == 0, result.output
    assert "wrote no command log" in result.output
    assert "run_logs" in result.output


@pytest.mark.parametrize("action", [service.cancel_task, service.retry_task, service.collect_task])
def test_scheduler_only_actions_explain_synchronous_tasks(synchronous_run, action):
    conn, _, summary = synchronous_run

    with pytest.raises(ValueError, match="ran synchronously"):
        action(conn, summary.task_id)


def test_missing_task_is_reported_as_missing(synchronous_run):
    conn, _, _ = synchronous_run

    with pytest.raises(ValueError, match="Task 999 does not exist"):
        service.reconcile(conn, 999)
