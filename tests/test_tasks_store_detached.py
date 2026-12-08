"""Detached 0.3 tasks: mut_count jobs on executors, collection, failure, retry and cancel.

The ``ssh_slurm`` executor is the real one with its ssh and rsync calls
replaced by :class:`tests.tasks_store_helpers.FakeCluster`, so staging,
the remote work directory and collection run as they would on Quest.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nerd.read import check_references
from nerd.tasks import service
from tests.tasks_store_helpers import (
    FakeCluster, import_demo, mut_count_config, new_project, query, results_file, statuses, stub_on_path,
    write_config,
)


@pytest.fixture
def cluster_project(tmp_path, monkeypatch):
    stub_on_path(monkeypatch)
    remote = tmp_path / "remote"
    root = new_project(tmp_path, executors={"quest": {"type": "ssh_slurm", "host": "fakehpc",
                                                      "remote_base_dir": str(remote)}})
    import_demo(root, tmp_path)
    return root, remote, FakeCluster(monkeypatch)


def _session(root, config):
    return service.load_task("mut_count", config, project=root, person="ekc").session


def _claims(root):
    return {r["id"]: (r["status"], r["version"], r["task_id"]) for r in query(
        results_file(root), "SELECT id, status, version, task_id FROM results WHERE step = 'mut_count'")}


def test_ssh_slurm_job_stages_runs_remotely_and_is_collected(cluster_project):
    root, remote, cluster = cluster_project
    config = write_config(root, "mc.yaml", mut_count_config(["70_3"]))
    outcome = service.submit_task("mut_count", config, project=root, person="ekc", executor="quest")
    assert outcome.detached and outcome.status == "submitted"
    # Claimed, not yet recorded: a second launch would see them as being made.
    assert statuses(root, "mut_count") == {"pending": 7}
    remote_dir = remote / outcome.run_dir.name
    staged = sorted(p.name for p in remote_dir.glob("artifacts/*/*.fastq.gz"))
    assert len(staged) == 14  # R1 and R2 of seven local samples, staged to the cluster
    session = _session(root, config)
    row = service.reconcile(session, outcome.task_id)
    assert row["task_state"] == "awaiting_collection" and row["remote_workdir"] == str(remote_dir)

    done = service.wait(session, outcome.task_id, collect_outputs=True, poll_interval=0.01)
    assert done["task_state"] == "completed"
    assert statuses(root, "mut_count") == {"completed": 7}
    assert {r[2] for r in _claims(root).values()} == {outcome.task_id}
    assert len(list(outcome.run_dir.glob("artifacts/*/*_profile.txt"))) == 7  # collected back
    assert (outcome.run_dir / "qc.json").is_file() and (outcome.run_dir / "report.html").is_file()
    assert "shapemapper stub" in service.logs(session, outcome.task_id)
    attempts = query(results_file(root), "SELECT executor_type, state, scheduler_id FROM core_scheduler_attempts")
    assert [tuple(r) for r in attempts] == [("ssh_slurm", "completed", "4000")]
    sbatch = next(c for c in cluster.commands if c[0] == "sbatch")
    assert sbatch[sbatch.index("--chdir") + 1] == str(remote_dir)


def test_a_failed_job_releases_its_claims_and_retry_reclaims_them_in_place(cluster_project, tmp_path, monkeypatch):
    root, remote, cluster = cluster_project
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "shapemapper").write_text("#!/usr/bin/env bash\necho 'shapemapper: out of memory' >&2\nexit 3\n")
    (broken / "shapemapper").chmod(0o755)
    path = __import__("os").environ["PATH"]
    monkeypatch.setenv("PATH", "%s:%s" % (broken, path))
    config = write_config(root, "mc.yaml", mut_count_config(["70_3"]))
    outcome = service.submit_task("mut_count", config, project=root, person="ekc", executor="quest")
    claimed = _claims(root)
    session = _session(root, config)

    failed = service.reconcile(session, outcome.task_id)
    assert failed["task_state"] == "failed" and failed["scheduler_state"] == "scheduler_failed"
    assert (outcome.run_dir / "failure.json").is_file()  # diagnostics synced back
    assert statuses(root, "mut_count") == {"failed": 7}

    monkeypatch.setenv("PATH", path)  # the stub works again
    retried = service.retry(session, outcome.task_id)
    assert retried["try_index"] == 2
    # The same results, claimed again by the same task: retried in place, not versioned.
    assert {rid: (s, v) for rid, (s, v, _) in _claims(root).items()} == {rid: ("pending", 1) for rid in claimed}
    done = service.wait(session, outcome.task_id, collect_outputs=True, poll_interval=0.01)
    assert done["task_state"] == "completed"
    assert set(_claims(root)) == set(claimed) and statuses(root, "mut_count") == {"completed": 7}


def test_cancel_releases_the_claims(cluster_project):
    root, remote, cluster = cluster_project
    cluster.run_jobs = False
    config = write_config(root, "mc.yaml", mut_count_config(["70_3"]))
    outcome = service.submit_task("mut_count", config, project=root, person="ekc", executor="quest")
    session = _session(root, config)
    assert service.reconcile(session, outcome.task_id)["task_state"] == "running"
    assert service.cancel(session, outcome.task_id)["task_state"] == "cancel_requested"
    assert statuses(root, "mut_count") == {"pending": 7}  # the job may still be stopping
    assert service.reconcile(session, outcome.task_id)["task_state"] == "cancelled"
    assert statuses(root, "mut_count") == {"failed": 7}


def test_a_refused_submission_fails_the_task_and_its_claims(cluster_project):
    root, remote, cluster = cluster_project
    cluster.refuse = "sbatch: error: invalid account"
    config = write_config(root, "mc.yaml", mut_count_config(["70_3"]))
    with pytest.raises(Exception, match="invalid account"):
        service.submit_task("mut_count", config, project=root, person="ekc", executor="quest")
    (task,) = query(results_file(root), "SELECT state, message FROM core_tasks")
    assert task["state"] == "failed" and "invalid account" in task["message"]
    assert statuses(root, "mut_count") == {"failed": 7}


def test_two_groups_fan_out_into_parallel_local_jobs(tmp_path, monkeypatch):
    stub_on_path(monkeypatch)
    root = new_project(tmp_path)
    import_demo(root, tmp_path)
    config = write_config(root, "mc.yaml", mut_count_config(["75_3", "80_3"]))
    outcome = service.submit_task("mut_count", config, project=root, person="ekc", executor="local")
    assert len(outcome.children) == 2
    session = _session(root, config)
    done = service.wait(session, outcome.task_id, collect_outputs=True, poll_interval=0.05)
    assert done["task_state"] == "completed" and done["counts"] == {"completed": 2}
    assert statuses(root, "mut_count") == {"completed": 14}
    units = query(results_file(root), "SELECT unit_key, parent_task_id, scope_kind FROM core_tasks "
                                      "WHERE parent_task_id IS NOT NULL ORDER BY unit_index")
    assert [r["unit_key"] for r in units] == ["rg-75_3", "rg-80_3"]
    for key in ("rg-75_3", "rg-80_3"):
        assert (outcome.run_dir / key / "qc.json").is_file()
    # Each result was recorded by the unit task that claimed it, never by the batch.
    owners = {r[0] for r in query(results_file(root), "SELECT DISTINCT task_id FROM results")}
    assert owners == {row["id"] for row in query(results_file(root),
                                                  "SELECT id FROM core_tasks WHERE parent_task_id IS NOT NULL")}

    check = check_references(root)
    assert check.ok, [issue.message for issue in check.errors]

    again = service.submit_task("mut_count", config, project=root, person="ekc", executor="local")
    assert again.status == "completed"  # every unit a cache hit: the batch is done at once
    assert query(results_file(root), "SELECT COUNT(*) FROM core_tasks WHERE parent_task_id = ? AND state = 'cached'",
                 (again.task_id,))[0][0] == 2


def test_one_failing_sample_does_not_stop_the_others_and_says_why(cluster_project, tmp_path, monkeypatch):
    """Samples run one after another in one job; a failed one is recorded with ShapeMapper's error lines."""
    root, remote, cluster = cluster_project
    flaky = tmp_path / "flaky"
    flaky.mkdir()
    real = Path(__file__).resolve().parents[1] / "scripts" / "demo_stubs" / "shapemapper"
    # The first sample this job runs fails the way ShapeMapper does; the rest run the stub.
    (flaky / "shapemapper").write_text(
        "#!/usr/bin/env bash\n"
        "if [ ! -e .flaky-done ]; then touch .flaky-done; name=\"\"\n"
        "  while [ $# -gt 0 ]; do [ \"$1\" = --name ] && name=$2; shift; done\n"
        "  printf 'Started ShapeMapper v2.3.0 at x\\nRunning BowtieIndexBuilder at x . . .\\n"
        "|BowtieIndexBuilder (RNA: r) output message:\\n| ERROR: target sequence contains invalid characters\\n"
        "ShapeMapper run failed at x.\\n' > \"${name}_shapemapper_log.txt\"\n"
        "  echo 'ShapeMapper run failed' >&2; exit 1; fi\n"
        "exec %s \"$@\"\n" % __import__("shlex").quote(str(real)))
    (flaky / "shapemapper").chmod(0o755)
    monkeypatch.setenv("PATH", "%s:%s" % (flaky, __import__("os").environ["PATH"]))
    config = write_config(root, "mc.yaml", mut_count_config(["70_3"]))
    outcome = service.submit_task("mut_count", config, project=root, person="ekc", executor="quest")
    session = _session(root, config)
    done = service.wait(session, outcome.task_id, collect_outputs=True, poll_interval=0.01)
    assert done["task_state"] == "partial_success"
    assert statuses(root, "mut_count") == {"completed": 6, "failed": 1}
    message = query(results_file(root), "SELECT message FROM results WHERE step = 'mut_count' AND status = 'failed'")
    assert "ShapeMapper failed for" in message[0][0] and "(exit 1)" in message[0][0]
    assert "ERROR: target sequence contains invalid characters" in message[0][0]
    assert sorted(p.name for p in (outcome.run_dir / ".nerd-exit").iterdir()) and len(
        list((outcome.run_dir / ".nerd-exit").iterdir())) == 7  # each sample's exit code, collected back


def test_a_cancelled_job_keeps_the_samples_it_finished(cluster_project):
    """Cancel after some samples ran: those are recorded, the rest fail saying they did not run."""
    import json

    from nerd.scheduler import progress
    from nerd.scheduler.models import AttemptState, JobStatus

    root, remote, cluster = cluster_project
    cluster.run_jobs = False
    config = write_config(root, "mc.yaml", mut_count_config(["70_3"]))
    outcome = service.submit_task("mut_count", config, project=root, person="ekc", executor="quest")
    session = _session(root, config)
    assert service.reconcile(session, outcome.task_id)["task_state"] == "running"
    # The job ran its first three samples before it was stopped: run the script, then keep those three.
    remote_dir = remote / outcome.run_dir.name
    labels = [u["label"] for u in json.loads((outcome.run_dir / ".nerd-units.json").read_text())["units"]]
    cluster.run_script(remote_dir)
    for label in labels[3:]:
        (remote_dir / ".nerd-exit" / label).unlink()
        for path in [*remote_dir.glob("artifacts/%s/*_profile.txt*" % label),
                     *remote_dir.glob("%s_shapemapper_log.txt" % label)]:
            path.unlink()
    (remote_dir / ".nerd-job-result.json").unlink()
    service.cancel(session, outcome.task_id)
    row = service.reconcile(session, outcome.task_id)
    assert row["task_state"] == "cancelled"
    assert "what it finished is kept" in row["task_message"]
    assert statuses(root, "mut_count") == {"completed": 3, "failed": 4}
    messages = [r[0] for r in query(results_file(root),
                                    "SELECT message FROM results WHERE step = 'mut_count' AND status = 'failed'")]
    assert all("did not run" in m for m in messages)
    stages = {u["label"]: u["stage"] for u in progress.read(outcome.run_dir)["units"]}
    assert [stages[label] for label in labels] == ["done"] * 3 + ["not_run"] * 4


def test_the_web_app_cancels_your_running_task(cluster_project, monkeypatch):
    from nerd.errors import NerdUserError
    from nerd.services import live

    root, remote, cluster = cluster_project
    cluster.run_jobs = False
    config = write_config(root, "mc.yaml", mut_count_config(["70_3"]))
    outcome = service.submit_task("mut_count", config, project=root, person="ekc", executor="quest")
    monkeypatch.setattr(live, "_experiments", lambda: {"exp": root})
    with pytest.raises(NerdUserError, match="only they can cancel it"):
        live.cancel_task(outcome.task_id, person="someone")
    item = live.cancel_task(outcome.task_id, person="ekc")
    assert item["id"] == outcome.task_id and item["state"] == "cancelled"
    assert ["scancel", "4000"] in cluster.commands
    with pytest.raises(NerdUserError, match="already ended"):
        live.cancel_task(outcome.task_id, person="ekc")
