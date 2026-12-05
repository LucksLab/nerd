"""The 0.3 tasks end to end on a temp project: the demo's inputs through every step.

ShapeMapper is the demo stub (fixture profiles for every sample), so the
numbers mean nothing; what is checked is that each task selects, claims,
runs, records, writes ``qc.json`` and ``report.html``, and keeps its task
record in the right file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nerd.read import check_references
from nerd.tasks import service
from tests.tasks_store_helpers import (
    MELTED, import_demo, mut_count_config, new_project, query, results_file, statuses, stub_on_path, write_config,
)


def _artifacts(outcome) -> dict:
    return {a.kind: Path(a.path) for a in outcome.summary.artifacts}


def _check_run_files(outcome) -> None:
    paths = _artifacts(outcome)
    assert paths["qc_json"].is_file() and paths["report_html"].is_file()
    assert paths["qc_json"].parent == outcome.run_dir
    payload = json.loads(paths["qc_json"].read_text())
    assert payload["task_id"] == outcome.task_id


@pytest.fixture
def demo(tmp_path, monkeypatch):
    stub_on_path(monkeypatch)
    root = new_project(tmp_path)
    import_demo(root, tmp_path, nmr=True)
    return root


def test_probing_chain_from_the_demo_sheet(demo):
    root = demo
    inputs = root / ".nerd" / "inputs.sqlite"
    creates = query(inputs, "SELECT task_name, state, owner FROM core_tasks")
    assert [tuple(r) for r in creates] == [("create", "completed", "ppl_ekc")] * 3

    mc_cfg = write_config(root, "mut_count.yaml", mut_count_config())
    dry = service.run_task("mut_count", mc_cfg, project=root, person="ekc", dry_run=True)
    assert dry.status == "dry_run" and len(dry.plan["units"]) == 21
    assert any("--target artifacts/" in command for command in dry.plan["commands"])
    assert not results_file(root).exists()  # a dry run writes nothing

    counted = service.run_task("mut_count", mc_cfg, project=root, person="ekc")
    assert counted.status == "completed" and counted.summary.counts["succeeded"] == 21
    _check_run_files(counted)
    assert statuses(root, "mut_count") == {"completed": 21}
    names = {check.name for check in counted.summary.checks}
    assert {"untreated_to_treated_rate_ratio", "samples_skipped", "read_depth_median"} <= names

    again = service.run_task("mut_count", mc_cfg, project=root, person="ekc")
    assert again.status == "cached" and again.summary.counts["cached"] == 21
    assert statuses(root, "mut_count") == {"completed": 21}

    tc_cfg = write_config(root, "timecourse.yaml", {"run": {"label": "tc"}, "probe_timecourse": {
        "reaction_groups": MELTED, "engine_options": {"initial_kdeg": 0.0025}}})
    fitted = service.run_task("probe_timecourse", tc_cfg, project=root, person="ekc")
    assert fitted.status in ("completed", "completed_with_warnings") and fitted.summary.counts["succeeded"] == 3
    _check_run_files(fitted)

    tg_cfg = write_config(root, "tempgrad.yaml", {"run": {"label": "tg"}, "tempgrad_fit": {
        "mode": "arrhenius", "data_source": "probe_tc", "reaction_groups": MELTED}})
    series = service.run_task("tempgrad_fit", tg_cfg, project=root, person="ekc")
    assert series.summary.counts["attempted"] == 1
    _check_run_files(series)
    (row,) = query(results_file(root), "SELECT subject_kind, task_id FROM results WHERE step = 'tempgrad'")
    assert (row["subject_kind"], row["task_id"]) == ("series", series.task_id)

    tasks = query(results_file(root), "SELECT task_name, state, owner FROM core_tasks ORDER BY id")
    assert [r["task_name"] for r in tasks] == ["mut_count", "mut_count", "probe_timecourse", "tempgrad_fit"]
    assert {r["owner"] for r in tasks} == {"ppl_ekc"}
    # Every result points at the task that recorded it.
    orphans = query(results_file(root), "SELECT COUNT(*) FROM results WHERE task_id NOT IN "
                                        "(SELECT id FROM core_tasks)")
    assert orphans[0][0] == 0
    # The read layer agrees: every use, subject and task a result names resolves in some file.
    check = check_references(root)
    assert check.ok, [issue.message for issue in check.errors]


def test_nmr_degradation_fit_and_its_arrhenius(demo):
    root = demo
    fit_cfg = write_config(root, "fit_deg.yaml", {"run": {"label": "nmr"}, "nmr_kinetic_fit": {
        "fit_type": "degradation", "plugin": "lmfit_deg", "species": "dms"}})
    fits = service.run_task("nmr_kinetic_fit", fit_cfg, project=root, person="ekc")
    assert fits.status == "completed" and fits.summary.counts["succeeded"] == 11
    _check_run_files(fits)
    assert {c.name for c in fits.summary.checks} >= {"fit_r2", "fit_failures", "missing_trace_failures"}

    tg_cfg = write_config(root, "tempgrad_deg.yaml", {"run": {"label": "arrhenius"}, "tempgrad_fit": {
        "mode": "arrhenius", "data_source": "nmr", "filters": {"reaction_type": "deg", "buffer": "Schwalbe_bistris"}}})
    series = service.run_task("tempgrad_fit", tg_cfg, project=root, person="ekc")
    assert series.status in ("completed", "completed_with_warnings")
    _check_run_files(series)
    rows = query(results_file(root), "SELECT DISTINCT r.id FROM results r JOIN tempgrad_fits f "
                                     "ON f.result_id = r.id WHERE r.step = 'tempgrad' AND f.target_label = 'nmr_k|dms'")
    assert [r["id"] for r in rows] == [series.summary.metrics["results"][0]["result_id"]]


def test_a_python_task_submitted_detached_runs_at_submission(demo):
    root = demo
    fit_cfg = write_config(root, "fit_deg.yaml", {"run": {"label": "nmr"}, "nmr_kinetic_fit": {
        "fit_type": "degradation", "plugin": "lmfit_deg", "species": "dms"}})
    outcome = service.submit_task("nmr_kinetic_fit", fit_cfg, project=root, person="ekc", executor="local")
    assert outcome.detached and outcome.status == "completed"
    session = service.load_task("nmr_kinetic_fit", fit_cfg, project=root, person="ekc").session
    shown = service.show_task(session, outcome.task_id)
    assert shown["task_state"] == "completed" and shown["executor_type"] == "controller"
    assert {"run_dir", "qc_json", "report_html"} <= set(shown["artifacts"])
    with pytest.raises(ValueError, match="ran inside nerd"):
        service.collect(session, outcome.task_id)
    listed = service.list_tasks(session)
    assert [row["id"] for row in listed][0] == outcome.task_id
    assert any(row["task_name"] == "create" for row in listed)  # the owner sees create tasks too
