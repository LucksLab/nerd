"""The QC contract: checks, thresholds, statuses, exit codes and per-run files.

The lifecycle tests judge an NMR degradation fit by ``fit_r2``: the demo
traces fit with R^2 just under 1, so ``warn: 1.0`` warns, ``fail: 1.0``
fails and ``warn: 0.5`` passes.
"""

import json
from pathlib import Path

import pytest

from nerd import qc
from nerd.cli import app
from nerd.project import ProjectConfigError, load_project
from nerd.reporting.summary import TaskSummary, status_exit_code, summary_exit_code
from nerd.tasks import service
from nerd.tasks.session import open_session
from tests.helpers_tasks import as_person, nmr_fit_config, nmr_project
from tests.tasks_store_helpers import (
    import_demo, mut_count_config, new_project, query, results_file, stub_on_path, write_config,
)

REPO = Path(__file__).resolve().parents[1]


# --- evaluation ----------------------------------------------------------------

def _one(observed, levels, name="r2_median", workflow="timecourse"):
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
        "qc": {"timecourse": {"r2_median": {"warn": 0.9, "fail": 0.5}}},
        "timecourse": {"qc": {"r2_median": {"warn": 0.95}, "kdeg_max": {"fail": 1.0}}},
    }
    assert qc.thresholds_for(cfg, "timecourse") == {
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
        qc.thresholds_for({"timecourse": {"qc": block}}, "timecourse")


def test_check_parameter_is_accepted_only_where_declared():
    cfg = {"timecourse": {"qc": {"r2_floor_fraction": {"floor": 0.8, "warn": 0.9}}}}
    assert qc.thresholds_for(cfg, "timecourse")["r2_floor_fraction"]["floor"] == 0.8
    with pytest.raises(qc.QCConfigError, match="unknown key"):
        qc.thresholds_for({"timecourse": {"qc": {"r2_median": {"floor": 1}}}}, "timecourse")


def _append_project_toml(root, text):
    path = Path(root) / ".nerd" / "experiment.toml"
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


def test_project_toml_qc_table_judges_the_run(tmp_path):
    root, config = nmr_project(tmp_path)
    _append_project_toml(root, "\n[qc.nmr_kinetic_fit.fit_r2]\nwarn = 1.0\n")
    assert load_project(root).qc == {"nmr_kinetic_fit": {"fit_r2": {"warn": 1.0}}}

    summary = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc").summary

    assert summary.status == "completed_with_warnings"
    qc_json = next(Path(a.path) for a in summary.artifacts if a.kind == "qc_json")
    assert json.loads(qc_json.read_text())["thresholds"] == {"fit_r2": {"warn": 1.0}}


@pytest.mark.parametrize(("table", "message"), [
    ("[qc.mut_count.depth_median]\nwarn = 100\n", "read_depth_median"),
    ("[qc.probe_timecourse.r2_median]\nwarn = 0.9\n", "renamed `timecourse`"),
])
def test_project_toml_rejects_unknown_qc_checks_and_old_workflow_names(tmp_path, table, message):
    root = new_project(tmp_path)
    _append_project_toml(root, "\n" + table)
    with pytest.raises(ProjectConfigError, match=message):
        load_project(root)


# --- statuses through the task lifecycle ------------------------------------------

def _qc_config(root, name, levels, **block):
    return write_config(root, name, nmr_fit_config(qc={"fit_r2": levels}, **block))


def _qc_file(summary):
    return json.loads(Path(next(a.path for a in summary.artifacts if a.kind == "qc_json")).read_text())


def _states(root):
    return [r["state"] for r in query(results_file(root), "SELECT state FROM core_tasks ORDER BY rowid")]


def test_no_threshold_stays_completed_and_writes_qc_files(tmp_path):
    root, config = nmr_project(tmp_path)

    outcome = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")

    summary = outcome.summary
    assert summary.status == "completed"
    assert {c.name for c in summary.checks} == {"fit_r2", "k_rel_error", "fit_failures", "missing_trace_failures"}
    assert {c.status for c in summary.checks} == {"not_configured"}
    payload = _qc_file(summary)
    assert (payload["task_id"], payload["status"], payload["thresholds"]) == (outcome.task_id, "completed", {})
    observed = {c["observed"] for c in payload["checks"] if c["name"] == "fit_r2"}
    assert len(observed) == 2 and all(0.99 < value < 1.0 for value in observed)
    reactions = payload["entities"]["nmr_reaction"]
    assert len(reactions) == 2 and {r["qc_status"] for r in reactions.values()} == {"pass"}
    report = Path(next(a.path for a in summary.artifacts if a.kind == "report_html"))
    assert report.read_text().startswith("<!doctype html>")
    # The task record keeps both files, so `nerd task show` finds them later.
    session = open_session(root, "ekc")
    try:
        artifacts = service.show_task(session, outcome.task_id)["artifacts"]
    finally:
        session.close()
    assert artifacts["qc_json"] == str(Path(outcome.run_dir) / "qc.json")
    assert artifacts["report_html"] == str(report)


def test_a_warn_check_completes_with_warnings_and_is_cached(tmp_path):
    root, _ = nmr_project(tmp_path)
    config = _qc_config(root, "warn.yaml", {"warn": 1.0})

    first = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")
    assert first.status == "completed_with_warnings"
    assert {c.status for c in first.summary.checks if c.name == "fit_r2"} == {"warn"}
    assert _states(root) == ["completed_with_warnings"]

    cached = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")
    assert cached.status == "cached"
    assert cached.summary.checks == []
    reused = {r["result_id"] for r in cached.summary.metrics["results"]}
    assert reused == {r["result_id"] for r in first.summary.metrics["results"]}
    assert {r[0] for r in query(results_file(root), "SELECT task_id FROM results")} == {first.task_id}


def test_a_fail_check_is_failed_qc_and_cached_until_forced(tmp_path):
    root, _ = nmr_project(tmp_path)
    config = _qc_config(root, "fail.yaml", {"fail": 1.0})

    first = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")
    assert first.status == "failed_qc"
    assert _qc_file(first.summary)["status"] == "failed_qc"
    assert {r["qc_status"] for r in _qc_file(first.summary)["entities"]["nmr_reaction"].values()} == {"fail"}

    # 0.3 keeps a failed_qc result: only failed results are rerun without force.
    assert service.run_task("nmr_kinetic_fit", config, project=root, person="ekc").status == "cached"

    forced = service.run_task("nmr_kinetic_fit", _qc_config(root, "forced.yaml", {"fail": 1.0}, force=True),
                              project=root, person="ekc")
    assert forced.status == "failed_qc"
    assert _states(root) == ["failed_qc", "cached", "failed_qc"]
    rows = query(results_file(root), "SELECT version, status FROM results ORDER BY version")
    assert [tuple(r) for r in rows] == [(1, "failed_qc"), (1, "failed_qc"), (2, "failed_qc"), (2, "failed_qc")]


def test_thresholds_are_not_part_of_the_cache_identity(tmp_path):
    root, config = nmr_project(tmp_path)
    first = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")
    assert first.status == "completed"

    judged = service.run_task("nmr_kinetic_fit", _qc_config(root, "fail.yaml", {"fail": 1.0}),
                              project=root, person="ekc")

    assert judged.status == "cached"
    assert judged.summary.checks == []


def test_cli_exit_codes_for_qc_statuses(cli_runner, tmp_path):
    root, config = nmr_project(tmp_path)
    as_person("ekc")

    def run(path):
        return cli_runner.invoke(app, ["--experiment", str(root), "run", "nmr_kinetic_fit", str(path), "--json"])

    plain = run(config)
    assert plain.exit_code == 0, plain.output
    warned = run(_qc_config(root, "warned.yaml", {"warn": 1.0}, force=True))
    assert warned.exit_code == 3, warned.output
    assert json.loads(warned.stdout)["status"] == "completed_with_warnings"
    failed = run(_qc_config(root, "failed.yaml", {"fail": 1.0}, force=True))
    assert failed.exit_code == 1, failed.output
    assert json.loads(failed.stdout)["status"] == "failed_qc"
    passed = run(_qc_config(root, "passed.yaml", {"warn": 0.5}, force=True))
    assert passed.exit_code == 0, passed.output

    task_id = json.loads(warned.stdout)["task_id"]
    shown = cli_runner.invoke(app, ["--experiment", str(root), "task", "show", task_id, "--json"])
    assert shown.exit_code == 3, shown.output
    payload = json.loads(shown.stdout)
    assert payload["status"] == "completed_with_warnings"
    assert {c["status"] for c in payload["checks"] if c["name"] == "fit_r2"} == {"warn"}


def test_a_detached_in_process_task_gets_the_same_qc(tmp_path):
    root, _ = nmr_project(tmp_path, executors={"laptop": {"type": "local"}})
    config = _qc_config(root, "warn.yaml", {"warn": 1.0})

    outcome = service.submit_task("nmr_kinetic_fit", config, project=root, person="ekc", executor="laptop")

    assert outcome.detached and outcome.status == "completed_with_warnings"
    (task,) = query(results_file(root), "SELECT backend, state FROM core_tasks")
    assert tuple(task) == ("laptop", "completed_with_warnings")
    payload = _qc_file(outcome.summary)
    assert payload["status"] == "completed_with_warnings"
    assert {c["status"] for c in payload["checks"] if c["name"] == "fit_r2"} == {"warn"}


def test_scheduler_collect_applies_qc(tmp_path, monkeypatch):
    stub_on_path(monkeypatch)
    root = new_project(tmp_path)
    import_demo(root, tmp_path)
    # Each sample's depth warns; the stub's untreated/treated rate ratio (1.0) fails the task.
    config = write_config(root, "mc.yaml", mut_count_config(["70_3"], qc={
        "read_depth_median": {"warn": 1e12}, "untreated_to_treated_rate_ratio": {"fail": 0.5}}))

    outcome = service.submit_task("mut_count", config, project=root, person="ekc", executor="local")
    assert outcome.status not in ("failed_qc", "completed")  # judged only once the job is collected
    session = open_session(root, "ekc")
    try:
        done = service.wait(session, outcome.task_id, collect_outputs=True, poll_interval=0.05)
        artifacts = service.show_task(session, outcome.task_id, refresh=False)["artifacts"]
    finally:
        session.close()

    assert done["task_state"] == "failed_qc"
    assert done["task_message"].startswith("QC warn: read_depth_median")
    payload = json.loads(Path(artifacts["qc_json"]).read_text())
    assert payload["status"] == "failed_qc"
    by_name = {}
    for check in payload["checks"]:
        by_name.setdefault(check["name"], set()).add(check["status"])
    assert by_name["read_depth_median"] == {"warn"}
    assert by_name["untreated_to_treated_rate_ratio"] == {"fail"}
    statuses = {r[0] for r in query(results_file(root), "SELECT status FROM results WHERE step = 'mut_count'")}
    assert statuses == {"completed_with_warnings"}
    # The report draws each usable sample's read depth on a log axis.
    assert "read depth (log)" in Path(artifacts["report_html"]).read_text()


def test_every_check_is_documented():
    text = (REPO / "docs" / "cli" / "qc.md").read_text()
    for workflow, specs in qc.CHECKS.items():
        for name in specs:
            assert "`%s`" % name in text, (workflow, name)
