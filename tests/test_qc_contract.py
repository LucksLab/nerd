"""The QC contract: checks, thresholds, statuses, exit codes and per-run files."""

import json
from pathlib import Path

import pytest

from nerd import qc
from nerd.cli import app
from nerd.db import api as db_api
from nerd.pipeline.tasks import TASK_REGISTRY
from nerd.pipeline.tasks.base import Task
from nerd.reporting.summary import TaskSummary, status_exit_code, summary_exit_code
from nerd.scheduler import store
from nerd.scheduler.service import collect_task, submit_task


# --- evaluation ----------------------------------------------------------------

def _one(observed, levels, name="r2_median", workflow="probe_timecourse"):
    return qc.evaluate(workflow, [qc.observe(name, observed, item="rg 1")],
                       {name: levels} if levels is not None else {})[0]


def test_check_without_threshold_reports_observed_value_as_not_configured():
    check = _one(0.42, None)
    assert check.status == "not_configured"
    assert check.observed == 0.42
    assert check.threshold is None
    assert check.comparator == ">="


@pytest.mark.parametrize(("observed", "status"), [(0.95, "pass"), (0.85, "warn"), (0.5, "fail")])
def test_higher_is_better_levels(observed, status):
    assert _one(observed, {"warn": 0.9, "fail": 0.8}).status == status


@pytest.mark.parametrize(("observed", "status"), [(0, "pass"), (3, "warn"), (11, "fail")])
def test_lower_is_better_levels(observed, status):
    check = _one(observed, {"warn": 2, "fail": 10}, name="sites_skipped_min_points")
    assert check.comparator == "<="
    assert check.status == status


def test_missing_observation_with_threshold_warns():
    check = _one(float("nan"), {"fail": 0.5})
    assert check.observed is None
    assert check.status == "warn"


def test_warn_only_and_fail_only_levels():
    assert _one(0.1, {"warn": 0.5}).status == "warn"
    assert _one(0.1, {"fail": 0.5}).status == "fail"
    assert _one(0.6, {"fail": 0.5}).status == "pass"


def test_combine_status_precedence():
    warn = _one(0.1, {"warn": 0.5})
    fail = _one(0.1, {"fail": 0.5})
    quiet = _one(0.1, None)
    assert qc.combine_status("completed", [quiet]) == "completed"
    assert qc.combine_status("completed", [quiet, warn]) == "completed_with_warnings"
    assert qc.combine_status("completed", [warn, fail]) == "failed_qc"
    assert qc.combine_status("partial_success", [warn]) == "partial_success"
    assert qc.combine_status("partial_success", [fail]) == "failed_qc"
    assert qc.combine_status("failed", [fail]) == "failed"


def test_exit_codes():
    assert status_exit_code("completed") == 0
    assert status_exit_code("cached") == 0
    assert status_exit_code("partial_success") == 2
    assert status_exit_code("completed_with_warnings") == 3
    assert status_exit_code("failed_qc") == 1
    assert status_exit_code("failed") == 1
    assert summary_exit_code(TaskSummary(status="completed_with_warnings", workflow="x")) == 3


# --- threshold configuration -----------------------------------------------------

def test_thresholds_merge_project_then_workflow_block():
    cfg = {
        "qc": {"probe_timecourse": {"r2_median": {"warn": 0.9, "fail": 0.5}}},
        "probe_timecourse": {"qc": {"r2_median": {"warn": 0.95}, "kdeg_max": {"fail": 1.0}}},
    }
    assert qc.thresholds_for(cfg, "probe_timecourse") == {
        "r2_median": {"warn": 0.95, "fail": 0.5}, "kdeg_max": {"fail": 1.0},
    }
    assert qc.thresholds_for(cfg, "mut_count") == {}


@pytest.mark.parametrize("block", [
    {"r2_medain": {"warn": 0.9}},
    {"r2_median": {"warning": 0.9}},
    {"r2_median": {"warn": "high"}},
    {"r2_median": 0.9},
])
def test_malformed_thresholds_are_rejected(block):
    with pytest.raises(qc.QCConfigError):
        qc.thresholds_for({"probe_timecourse": {"qc": block}}, "probe_timecourse")


def test_check_parameter_is_accepted_only_where_declared():
    cfg = {"probe_timecourse": {"qc": {"r2_floor_fraction": {"floor": 0.8, "warn": 0.9}}}}
    assert qc.thresholds_for(cfg, "probe_timecourse")["r2_floor_fraction"]["floor"] == 0.8
    with pytest.raises(qc.QCConfigError, match="unknown key"):
        qc.thresholds_for({"probe_timecourse": {"qc": {"r2_median": {"floor": 1}}}},
                          "probe_timecourse")


def test_project_toml_qc_table_reaches_the_resolved_config(tmp_path):
    from nerd.configuration import resolve_config, validate_config
    from nerd.project import ProjectContext
    from nerd.utils.hashing import config_hash

    (tmp_path / ".nerd").mkdir()
    (tmp_path / ".nerd" / "project.toml").write_text(
        '[project]\nname = "qc-test"\n\n[qc.probe_timecourse.r2_median]\nwarn = 0.9\n'
    )
    config = tmp_path / "fit.yaml"
    config.write_text("run:\n  label: fit\nprobe_timecourse:\n  reaction_groups: [1]\n")
    cfg, project = resolve_config(config, context=ProjectContext(project=tmp_path))
    assert project.qc == {"probe_timecourse": {"r2_median": {"warn": 0.9}}}
    assert qc.thresholds_for(cfg, "probe_timecourse") == {"r2_median": {"warn": 0.9}}
    validate_config(cfg, check_inputs=False)

    # Thresholds judge results; they are not part of the cache identity.
    with_block = tmp_path / "fit_qc.yaml"
    with_block.write_text(
        "run:\n  label: fit\nprobe_timecourse:\n  reaction_groups: [1]\n  qc:\n    kdeg_max:\n      fail: 5\n"
    )
    cfg_qc, _ = resolve_config(with_block, context=ProjectContext(project=tmp_path))
    assert config_hash(cfg_qc, length=64) == config_hash(cfg, length=64)


def test_project_toml_rejects_unknown_qc_check(tmp_path):
    from nerd.project import ProjectConfigError, load_project

    (tmp_path / ".nerd").mkdir()
    (tmp_path / ".nerd" / "project.toml").write_text(
        '[project]\nname = "qc-test"\n\n[qc.mut_count.depth_median]\nwarn = 100\n'
    )
    with pytest.raises(ProjectConfigError, match="read_depth_median"):
        load_project(tmp_path)


# --- statuses through the task lifecycle ------------------------------------------

class _QCTask(Task):
    """Reports one check; the observed value is set by each test."""

    name = "_qc_task"
    scope_kind = "global"
    observed = 0.5
    check_name = "score"

    def prepare(self, cfg):
        return {}, {}

    def command(self, ctx, inputs, params):
        return None

    def consume_outputs(self, ctx, inputs, params, run_dir, task_id=None):
        return {
            "counts": {"attempted": 1, "succeeded": 1},
            "checks": [qc.observe(type(self).check_name, type(self).observed, item="thing",
                                  comparator=">=", entity=("rg", 1))],
            "plots": [{"section": "demo", "title": "line", "x_label": "x", "y_label": "y",
                       "series": [{"name": "data", "kind": "points", "points": [[0, 1], [1, 2]]}]}],
        }


def _cfg(tmp_path, levels=None):
    cfg = {"run": {"label": "qc", "output_dir": str(tmp_path / "output"), "backend": "local"}}
    if levels is not None:
        cfg["_qc_task"] = {"qc": {"score": levels}}
    return cfg


@pytest.fixture
def conn(tmp_path):
    connection = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(connection)
    yield connection
    connection.close()


def _states(conn):
    return [row["state"] for row in conn.execute(
        "SELECT state FROM core_tasks WHERE task_name='_qc_task' ORDER BY id")]


def test_no_threshold_stays_completed_and_writes_qc_files(conn, tmp_path):
    summary = _QCTask().exec(conn, _cfg(tmp_path))

    assert summary.status == "completed"
    assert [c.status for c in summary.checks] == ["not_configured"]
    kinds = {a.kind: a.path for a in summary.artifacts}
    payload = json.loads(Path(kinds["qc_json"]).read_text())
    assert payload["task_id"] == summary.task_id
    assert payload["checks"][0]["observed"] == 0.5
    assert payload["entities"] == {"rg": {"1": {"qc_status": "not_configured"}}} or \
        payload["entities"]["rg"]["1"]["qc_status"] in {"pass", "not_configured"}
    html = Path(kinds["report_html"]).read_text()
    assert html.startswith("<!doctype html>") and "<svg" in html
    assert qc.load_task_qc(conn, summary.task_id)["task_id"] == summary.task_id


def test_warn_check_completes_with_warnings_and_is_reused(conn, tmp_path):
    first = _QCTask().exec(conn, _cfg(tmp_path, {"warn": 0.9}))
    assert first.status == "completed_with_warnings"
    assert _states(conn) == ["completed_with_warnings"]

    cached = _QCTask().exec(conn, _cfg(tmp_path, {"warn": 0.9}))
    assert cached.status == "cached"
    assert cached.source_task_id == first.task_id
    assert cached.checks == []


def test_fail_check_is_failed_qc_and_never_a_cache_hit(conn, tmp_path):
    first = _QCTask().exec(conn, _cfg(tmp_path, {"fail": 0.9}))
    assert first.status == "failed_qc"
    second = _QCTask().exec(conn, _cfg(tmp_path, {"fail": 0.9}))
    assert second.status == "failed_qc"
    assert _states(conn) == ["failed_qc", "failed_qc"]


def test_cli_exit_codes_for_qc_statuses(cli_runner, tmp_path, monkeypatch):
    monkeypatch.setitem(TASK_REGISTRY, "create", _QCTask)
    db = str(tmp_path / "nerd.sqlite")

    def run(levels, label):
        config = tmp_path / ("%s.yaml" % label)
        block = "create:\n  buffers: [{name: b}]\n"
        if levels is not None:
            block += "  qc:\n    group_time_points: %s\n" % json.dumps(levels)
        config.write_text("run:\n  label: %s\n  output_dir: out\n%s" % (label, block))
        return cli_runner.invoke(app, ["--db", db, "run", "create", str(config), "--json"])

    monkeypatch.setattr(_QCTask, "name", "create")
    monkeypatch.setattr(_QCTask, "check_name", "group_time_points")
    assert run(None, "plain").exit_code == 0
    warned = run({"warn": 0.9}, "warned")
    assert warned.exit_code == 3, warned.output
    assert json.loads(warned.stdout)["status"] == "completed_with_warnings"
    assert run({"fail": 0.9}, "failed").exit_code == 1

    task_id = json.loads(warned.stdout)["task_id"]
    shown = cli_runner.invoke(app, ["task", "show", str(task_id), "--db", db, "--json"])
    assert shown.exit_code == 3, shown.output
    payload = json.loads(shown.stdout)
    assert payload["status"] == "completed_with_warnings"
    assert payload["checks"][0]["status"] == "warn"


def test_detached_in_process_unit_gets_the_same_qc(conn, tmp_path, monkeypatch):
    monkeypatch.setitem(TASK_REGISTRY, _QCTask.name, _QCTask)
    config = tmp_path / "config.yaml"
    config.write_text(
        "run:\n  label: qc\n  output_dir: output\n  executor: laptop\n"
        "executors:\n  laptop:\n    type: local\n"
        "_qc_task:\n  qc:\n    score:\n      warn: 0.9\n"
    )
    row = submit_task(conn, _QCTask.name, config)

    task_id = int(row["task_id"])
    assert store.task_record(conn, task_id)["state"] == "completed_with_warnings"
    payload = qc.load_task_qc(conn, task_id)
    assert payload["status"] == "completed_with_warnings"
    assert payload["checks"][0]["status"] == "warn"


class _CommandQCTask(_QCTask):
    name = "_qc_command_task"

    def command(self, ctx, inputs, params):
        return "true"


def test_scheduler_collect_applies_qc(conn, tmp_path, monkeypatch):
    import time

    monkeypatch.setitem(TASK_REGISTRY, _CommandQCTask.name, _CommandQCTask)
    config = tmp_path / "config.yaml"
    config.write_text(
        "run:\n  label: qc\n  output_dir: output\n  executor: laptop\n"
        "executors:\n  laptop:\n    type: local\n"
        "_qc_command_task:\n  qc:\n    score:\n      fail: 0.9\n"
    )
    row = submit_task(conn, _CommandQCTask.name, config)
    task_id = int(row["task_id"])
    from nerd.scheduler.service import wait_for_task
    deadline = time.time() + 30
    row = wait_for_task(conn, task_id, collect=True, poll_interval=0.05)
    assert time.time() < deadline
    assert store.task_record(conn, task_id)["state"] == "failed_qc"
    assert qc.load_task_qc(conn, task_id)["checks"][0]["status"] == "fail"


def test_batch_rollup_counts_qc_states(conn):
    parent = db_api.begin_task(conn, "x", "work_batch", None, "local", "/o", "l", "k")
    states = ["completed", "completed_with_warnings"]
    for index, state in enumerate(states):
        child = db_api.begin_task(conn, "x", "rg", index, "local", "/o", "l", "k%d" % index)
        store.attach_child(conn, child, parent, "u%d" % index, "u%d" % index, index)
        db_api.finish_task(conn, child, state)
    assert store.rollup_parent(conn, parent)["state"] == "completed_with_warnings"
    extra = db_api.begin_task(conn, "x", "rg", 9, "local", "/o", "l", "k9")
    store.attach_child(conn, extra, parent, "u9", "u9", 9)
    db_api.finish_task(conn, extra, "failed_qc")
    assert store.rollup_parent(conn, parent)["state"] == "partial_success"


def test_every_check_is_documented():
    text = (Path(__file__).resolve().parents[1] / "docs" / "cli" / "qc.md").read_text()
    for workflow, specs in qc.CHECKS.items():
        for name in specs:
            assert "`%s`" % name in text, (workflow, name)
