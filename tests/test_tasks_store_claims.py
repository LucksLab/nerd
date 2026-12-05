"""Claims, stale claims, people and the task records backends of the 0.3 tasks."""

from __future__ import annotations

from pathlib import Path

import pytest

from nerd.errors import NerdUserError
from nerd.scheduler import lifecycle
from nerd.scheduler.models import AttemptState, JobHandle, JobSpec, TaskState
from nerd.scheduler.records import LegacyTaskRecords, TaskRecords
from nerd.steps.common import claim
from nerd.tasks import reap_stale_claims, service
from nerd.tasks.records import StoreTaskRecords
from nerd.tasks.session import open_session
from tests.inputs_helpers import make_lab
from tests.steps_helpers import NMR_DEG, Project
from tests.tasks_store_helpers import (
    DEMO_CONFIGS, FakeCluster, dead_pid, import_demo, mut_count_config, new_project, query, results_file, statuses,
    stub_on_path, write_config,
)

FIT = {"run": {"label": "nmr"}, "nmr_kinetic_fit": {"fit_type": "degradation", "plugin": "lmfit_deg",
                                                    "species": "dms"}}


@pytest.fixture
def nmr_project(tmp_path):
    """Two NMR degradation reactions (25 and 30 C) in a project owned by ekc."""
    project = Project(tmp_path / "proj")
    for temperature in (25, 30):
        project.add_nmr_reaction(float(temperature), 1, NMR_DEG / ("dms_schwalbe_%dC_rep1.csv" % temperature))
    project.close()
    root = new_project(tmp_path, root=project.root, with_uuid=False)
    return root, write_config(root, "fit.yaml", FIT)


def _dead_task(session, config: Path, scheduler_id: str, executor_type: str = lifecycle.CONTROLLER,
               workdir: Path = None) -> str:
    """A task recorded as running, and its claims on every NMR reaction the config selects."""
    records = session.records()
    task_id = records.begin_task(task_name="nmr_kinetic_fit", scope_kind="nmr_reaction_batch",
                                 output_dir=session.root / "outputs", label="nmr")
    spec = JobSpec(command="", workdir=workdir or session.root / "outputs" / "gone",
                   provenance={"controller_host": lifecycle.this_host()})
    row = records.create_attempt(task_id, executor_type, executor_type, spec, config)
    records.transition_attempt(row["scheduler_attempt_id"], AttemptState.RUNNING, handle=JobHandle(scheduler_id))
    records.transition_task(task_id, TaskState.RUNNING)
    task = service.load_task("nmr_kinetic_fit", config, session=session)
    claim(session.workspace(), task.select(session.workspace()), task_id=task_id)
    return task_id


def test_a_claim_whose_process_died_is_reaped_and_retried_in_place(nmr_project):
    root, config = nmr_project
    session = open_session(root, "ekc")
    dead = _dead_task(session, config, "%s:%d" % (lifecycle.this_host(), dead_pid()))
    claimed = {r["id"] for r in query(results_file(root), "SELECT id FROM results WHERE status = 'pending'")}
    assert len(claimed) == 2

    outcome = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")
    assert outcome.status == "completed" and outcome.summary.counts["succeeded"] == 2
    rows = query(results_file(root), "SELECT id, version, status, task_id FROM results")
    # Retried in place: the same results, version 1, now recorded by the new task.
    assert {(r["id"], r["version"], r["status"], r["task_id"]) for r in rows} == {
        (rid, 1, "completed", outcome.task_id) for rid in claimed}
    (task,) = query(results_file(root), "SELECT state, message FROM core_tasks WHERE id = ?", (dead,))
    assert task["state"] == "failed" and "ended before it finished" in task["message"]


def test_a_claim_of_a_live_task_is_not_run_twice(nmr_project):
    root, config = nmr_project
    session = open_session(root, "ekc")
    _dead_task(session, config, lifecycle.controller_id())  # this process: alive
    outcome = service.run_task("nmr_kinetic_fit", config, session=session)
    assert outcome.status == "cached" and outcome.summary.counts["cached"] == 2
    assert any("still being made by another task" in note for note in
               (w.message for w in outcome.summary.warnings))
    assert statuses(root, "nmr_kinetic_fit") == {"pending": 2}


def test_reap_stale_claims_of_a_local_job_whose_process_is_gone(nmr_project):
    root, config = nmr_project
    session = open_session(root, "ekc")
    task_id = _dead_task(session, config, str(dead_pid()), executor_type="local",
                         workdir=root / "outputs" / "job")
    reaped = reap_stale_claims(session.workspace())
    assert len(reaped) == 2 and {r.task_id for r in reaped} == {task_id}
    assert "without a result file" in reaped[0].reason
    assert statuses(root, "nmr_kinetic_fit") == {"failed": 2}
    (task,) = query(results_file(root), "SELECT state FROM core_tasks WHERE id = ?", (task_id,))
    assert task["state"] == "failed"
    assert reap_stale_claims(session.workspace()) == []


def test_a_finished_local_job_is_not_stale(nmr_project):
    root, config = nmr_project
    session = open_session(root, "ekc")
    workdir = root / "outputs" / "job"
    workdir.mkdir(parents=True)
    (workdir / ".nerd-job-result.json").write_text('{"exit_code": 0}')
    _dead_task(session, config, str(dead_pid()), executor_type="local", workdir=workdir)
    assert reap_stale_claims(session.workspace()) == []  # it awaits collection, which records it
    assert statuses(root, "nmr_kinetic_fit") == {"pending": 2}


def test_reap_asks_slurm_only_when_told(tmp_path, monkeypatch):
    stub_on_path(monkeypatch)
    root = new_project(tmp_path, executors={"quest": {"type": "ssh_slurm", "host": "fakehpc",
                                                      "remote_base_dir": str(tmp_path / "remote")}})
    import_demo(root, tmp_path)
    cluster = FakeCluster(monkeypatch)
    cluster.run_jobs = False
    config = write_config(root, "mc.yaml", mut_count_config(["70_3"]))
    outcome = service.submit_task("mut_count", config, project=root, person="ekc", executor="quest")
    cluster.cancelled.update(cluster.jobs)  # scancel run outside nerd
    ws = open_session(root, "ekc").workspace()
    assert reap_stale_claims(ws) == []  # offline by default: Slurm is not asked
    reaped = reap_stale_claims(ws, check_scheduler=True)
    assert len(reaped) == 7 and "cancelled" in reaped[0].reason
    assert statuses(root, "mut_count") == {"failed": 7}
    (task,) = query(results_file(root), "SELECT state FROM core_tasks WHERE id = ?", (outcome.task_id,))
    assert task["state"] == "cancelled"


def test_each_person_records_tasks_and_results_in_their_own_file(nmr_project):
    root, config = nmr_project
    mine = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")
    theirs = service.run_task("nmr_kinetic_fit", config, project=root, person="smf")
    assert mine.status == theirs.status == "completed"
    assert mine.store == results_file(root, "ekc") and theirs.store == results_file(root, "smf")
    for person, outcome in (("ekc", mine), ("smf", theirs)):
        path = results_file(root, person)
        assert {r[0] for r in query(path, "SELECT DISTINCT owner FROM results")} == {"ppl_%s" % person}
        assert [r[0] for r in query(path, "SELECT id FROM core_tasks")] == [outcome.task_id]
        assert {r[0] for r in query(path, "SELECT DISTINCT owner FROM core_tasks")} == {"ppl_%s" % person}

    # smf's Arrhenius fit uses the NMR fits from anyone (the most recent), and is smf's own result.
    series = write_config(root, "tg.yaml", {"run": {"label": "tg"}, "tempgrad_fit": {
        "mode": "arrhenius", "data_source": "nmr", "filters": {"reaction_type": "deg"}}})
    fitted = service.run_task("tempgrad_fit", series, project=root, person="smf")
    assert fitted.status in ("completed", "completed_with_warnings")
    assert query(results_file(root, "ekc"), "SELECT COUNT(*) FROM results WHERE step = 'tempgrad'")[0][0] == 0
    smf_session = open_session(root, "smf")
    with pytest.raises(NerdUserError, match="not one of ppl_smf's tasks"):
        service.show_task(smf_session, mine.task_id)


def test_only_the_owner_imports_inputs(tmp_path):
    root = new_project(tmp_path, owner="ekc")
    lab = make_lab(tmp_path)
    with pytest.raises(NerdUserError, match=r"Only the project owner \(ekc\) can import inputs; you are smf"):
        service.run_task("create", DEMO_CONFIGS / "create_meta.yaml", project=root, person="smf",
                         task_kwargs={"lab": lab})
    assert not (root / ".nerd" / "inputs.sqlite").exists()
    with pytest.raises(NerdUserError, match="Only the project owner"):
        service.run_task("create", DEMO_CONFIGS / "create_meta.yaml", project=root, person="smf", dry_run=True,
                         task_kwargs={"lab": lab})

    done = service.run_task("create", DEMO_CONFIGS / "create_meta.yaml", project=root, person="ekc",
                            task_kwargs={"lab": lab})
    assert done.status == "completed" and done.store == root / ".nerd" / "inputs.sqlite"
    assert not (root / ".nerd" / "results").exists()  # create writes no results file
    again = service.run_task("create", DEMO_CONFIGS / "create_meta.yaml", project=root, person="ekc",
                             task_kwargs={"lab": lab})
    assert again.status == "cached"


def test_create_qc_and_its_dry_run(tmp_path):
    root = new_project(tmp_path)
    lab = make_lab(tmp_path)
    service.run_task("create", DEMO_CONFIGS / "create_meta.yaml", project=root, person="ekc",
                     task_kwargs={"lab": lab})
    dry = service.run_task("create", DEMO_CONFIGS / "create_probing_samples.yaml", project=root, person="ekc",
                           dry_run=True, task_kwargs={"lab": lab})
    assert dry.status == "dry_run" and dry.plan["inputs"]["counts"]["samples"] == {"new": 78}
    assert query(root / ".nerd" / "inputs.sqlite", "SELECT COUNT(*) FROM samples")[0][0] == 0

    done = service.run_task("create", DEMO_CONFIGS / "create_probing_samples.yaml", project=root, person="ekc",
                            task_kwargs={"lab": lab})
    checks = {(c.name, c.item): c.observed for c in done.summary.checks}
    assert checks[("fastq_missing_or_empty", None)] == 0
    assert checks[("group_time_points", "reaction group 70_3")] >= 3
    assert checks[("group_untreated_controls", "reaction group 70_3")] >= 1
    assert (done.run_dir / "qc.json").is_file() and (done.run_dir / "report.html").is_file()


def test_both_records_backends_implement_the_interface(tmp_path):
    from nerd.db import api as db_api

    conn = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(conn)
    legacy = LegacyTaskRecords(conn)
    store = StoreTaskRecords(tmp_path / "results" / "ekc.sqlite", "results", "ekc", "prj_" + "0" * 31 + "1")
    assert isinstance(legacy, TaskRecords) and isinstance(store, TaskRecords)

    config = tmp_path / "config.yaml"
    config.write_text("run:\n  label: x\n  executor: laptop\nexecutors:\n  laptop:\n    type: local\n")
    legacy_id = db_api.begin_task(conn, "example", "global", None, "laptop", str(tmp_path), "x", "key")
    store_id = store.begin_task(task_name="example", scope_kind="global", output_dir=tmp_path, label="x")
    for records, task_id in ((legacy, legacy_id), (store, store_id)):
        spec = JobSpec("true", tmp_path / ("work-%s" % task_id))
        row = records.create_attempt(task_id, "laptop", "local", spec, config)
        records.transition_attempt(row["scheduler_attempt_id"], AttemptState.QUEUED, handle=JobHandle(str(dead_pid())))
        # A local process gone without a result file fails the task (0.2 left it unknown).
        after = lifecycle.reconcile(records, task_id)
        assert after["task_state"] == "failed"
    conn.close()
    store.close()
