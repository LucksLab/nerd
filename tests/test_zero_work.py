"""A run that attempts nothing must fail and must never become a cache hit."""

import pytest

from nerd.db import api as db_api
from nerd.pipeline.tasks import TASK_REGISTRY
from nerd.pipeline.tasks.base import NoWorkPerformedError, Task
from nerd.scheduler import store
from nerd.scheduler.service import submit_task


class _CountingTask(Task):
    name = "_zero_work"
    scope_kind = "global"
    attempted = 0

    def prepare(self, cfg):
        return {}, {}

    def command(self, ctx, inputs, params):
        return None

    def consume_outputs(self, ctx, inputs, params, run_dir, task_id=None):
        return {"counts": {"attempted": type(self).attempted, "succeeded": type(self).attempted}}


class _LegacyTask(_CountingTask):
    name = "_zero_work_legacy"

    def consume_outputs(self, ctx, inputs, params, run_dir, task_id=None):
        return None


def _cfg(tmp_path):
    return {"run": {"label": "zero", "output_dir": str(tmp_path / "output"), "backend": "local"}}


@pytest.fixture
def conn(tmp_path):
    connection = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(connection)
    yield connection
    connection.close()


def _states(conn, name):
    return [row["state"] for row in conn.execute(
        "SELECT state FROM core_tasks WHERE task_name=? ORDER BY id", (name,)
    )]


def test_zero_attempted_run_is_recorded_as_failed(conn, tmp_path, monkeypatch):
    monkeypatch.setattr(_CountingTask, "attempted", 0)

    with pytest.raises(NoWorkPerformedError, match="selected 0 items"):
        _CountingTask().exec(conn, _cfg(tmp_path))

    assert _states(conn, _CountingTask.name) == ["failed"]
    message = conn.execute("SELECT message FROM core_tasks").fetchone()["message"]
    assert "No work was performed" in message


def test_zero_work_run_is_not_reused_once_inputs_exist(conn, tmp_path, monkeypatch):
    monkeypatch.setattr(_CountingTask, "attempted", 0)
    with pytest.raises(NoWorkPerformedError):
        _CountingTask().exec(conn, _cfg(tmp_path))

    # Same config, but the upstream data now exists.
    monkeypatch.setattr(_CountingTask, "attempted", 3)
    summary = _CountingTask().exec(conn, _cfg(tmp_path))

    assert summary.status == "completed"
    assert summary.counts["attempted"] == 3
    assert _states(conn, _CountingTask.name) == ["failed", "completed"]


def test_cache_hit_says_nothing_ran_and_how_to_force(conn, tmp_path, monkeypatch):
    monkeypatch.setattr(_CountingTask, "attempted", 3)
    first = _CountingTask().exec(conn, _cfg(tmp_path))

    cached = _CountingTask().exec(conn, _cfg(tmp_path))

    assert cached.status == "cached"
    assert [issue.code for issue in cached.warnings] == ["cached"]
    assert "task %s" % first.task_id in cached.warnings[0].message
    assert "force_run: true" in cached.warnings[0].message


def test_results_without_counts_still_complete(conn, tmp_path):
    summary = _LegacyTask().exec(conn, _cfg(tmp_path))

    assert summary.status == "completed"


def test_detached_in_process_unit_with_zero_work_fails(conn, tmp_path, monkeypatch):
    monkeypatch.setattr(_CountingTask, "attempted", 0)
    monkeypatch.setitem(TASK_REGISTRY, _CountingTask.name, _CountingTask)
    config = tmp_path / "config.yaml"
    config.write_text(
        "run:\n  label: zero\n  output_dir: output\n  executor: laptop\n"
        "executors:\n  laptop:\n    type: local\n"
    )

    with pytest.raises(NoWorkPerformedError):
        submit_task(conn, _CountingTask.name, config)

    assert _states(conn, _CountingTask.name) == ["failed"]
    task_id = conn.execute("SELECT id FROM core_tasks").fetchone()["id"]
    assert store.latest_attempt_for_task(conn, task_id)["scheduler_state"] == "validation_failed"
