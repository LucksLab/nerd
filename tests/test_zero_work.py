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


# --- probe_timecourse: placeholder engine and all-skipped rounds ---------------

from nerd.pipeline.plugins.timecourse import base as tc_base  # noqa: E402
from nerd.pipeline.plugins.timecourse.base import (  # noqa: E402
    NucleotideSeries,
    RoundResult,
    TimecourseEngine,
    TimecourseResult,
)
from nerd.pipeline.tasks.timecourse import ProbeTimecourseTask  # noqa: E402


def test_ode_fit_engine_is_refused_before_any_work():
    with pytest.raises(ValueError) as excinfo:
        ProbeTimecourseTask().prepare({"probe_timecourse": {"engine": "ode_fit", "reaction_groups": [1]}})
    message = str(excinfo.value)
    assert message.startswith("engine 'ode_fit' is not implemented yet; available: ")
    assert "python_baseline" in message and "r_integration" in message
    assert "ode_fit," not in message and not message.endswith("ode_fit")


class _AllSkippedEngine(TimecourseEngine):
    name = "_all_skipped"
    version = "0"

    def run(self, request):
        return TimecourseResult(
            engine=self.name, engine_version=self.version,
            metadata={"rg_id": request.rg_id},
            rounds=tuple(RoundResult(round_id=str(r), status="skipped") for r in request.rounds),
        )


def test_timecourse_with_every_round_skipped_fails(conn, tmp_path, monkeypatch):
    monkeypatch.setitem(tc_base._REGISTRY, _AllSkippedEngine.name, _AllSkippedEngine)
    conn.execute("INSERT INTO probe_reaction_groups (rg_id, rg_label) VALUES (1, 'rg1')")
    conn.commit()
    series = [NucleotideSeries(nt_id=1, timepoints=[0.0, 1.0, 2.0], fmod_values=[0.0, 0.1, 0.2])]
    monkeypatch.setattr(ProbeTimecourseTask, "_load_rg_dataset",
                        lambda self, *a, **k: (series, {}))
    monkeypatch.setattr(ProbeTimecourseTask, "_persist_result", lambda self, *a, **k: None)
    cfg = _cfg(tmp_path)
    cfg["probe_timecourse"] = {"engine": _AllSkippedEngine.name, "reaction_groups": [1],
                               "valtype": "modrate"}

    with pytest.raises(NoWorkPerformedError, match="none succeeded"):
        ProbeTimecourseTask().exec(conn, cfg)

    assert _states(conn, ProbeTimecourseTask.name) == ["failed"]
