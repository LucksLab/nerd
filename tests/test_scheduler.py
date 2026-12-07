"""Executors and the generic task lifecycle (nerd.scheduler) over a results file's task records.

The lifecycle tests drive :mod:`nerd.scheduler.lifecycle` directly with
plain shell jobs and :class:`tests.helpers_tasks.FileJobHandler`; the step
side of collection (recording results, claims) is covered by
tests/test_tasks_store_detached.py.
"""

import json
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from nerd.scheduler import lifecycle
from nerd.scheduler.executors import LocalProcessExecutor, SlurmExecutor, SSHSlurmExecutor
from nerd.scheduler.models import AttemptState, JobHandle, JobSpec, JobStatus, TaskState
from nerd.scheduler.profiles import ExecutorProfile, load_executor_profile
from nerd.tasks import service
from nerd.tasks.mut_count import clear_retry_outputs
from tests.helpers_tasks import FileJobHandler, begin, local_config, store_records
from tests.tasks_store_helpers import import_demo, mut_count_config, new_project, query, write_config

LAPTOP = ExecutorProfile("laptop", "local")


def test_named_profiles_and_ssh_credentials_are_explicit():
    cfg = {
        "run": {"label": "x"},
        "executors": {
            "laptop": {"type": "local"},
            "quest": {
                "type": "ssh_slurm",
                "host": "quest",
                "remote_base_dir": "/projects/example/nerd",
            },
        },
    }
    assert load_executor_profile(cfg, "laptop").executor_type == "local"
    assert load_executor_profile(cfg, "quest").options["host"] == "quest"
    cfg["executors"]["quest"]["password"] = "do-not-accept"
    with pytest.raises(ValueError, match="OpenSSH config"):
        load_executor_profile(cfg, "quest")


def test_store_records_keep_attempt_and_transition_history(tmp_path):
    records = store_records(tmp_path)
    task_id = begin(records, tmp_path)
    assert task_id.startswith("tsk_")
    row = records.create_attempt(task_id, "local", "local", JobSpec("true", tmp_path / "work"),
                                 tmp_path / "config.yaml")
    assert row["scheduler_attempt_id"] == "%s/1" % task_id
    records.transition_attempt(row["scheduler_attempt_id"], AttemptState.SUBMITTING)
    updated = records.get_attempt(row["scheduler_attempt_id"])
    assert updated["try_index"] == 1
    assert updated["scheduler_state"] == "submitting"
    history = [t["to_state"] for t in records.transitions(task_id) if t["entity_kind"] == "attempt"]
    assert history == ["pending", "submitting"]
    records.close()


def test_local_process_submit_is_detached_and_reconciles_result(tmp_path):
    executor = LocalProcessExecutor(LAPTOP)
    spec = JobSpec("sleep 0.2; echo finished", tmp_path)
    started = time.monotonic()
    handle = executor.submit(spec)
    assert time.monotonic() - started < 0.15
    deadline = time.monotonic() + 5
    status = executor.status(handle, spec)
    while status.state not in {AttemptState.SCHEDULER_COMPLETED, AttemptState.SCHEDULER_FAILED}:
        assert time.monotonic() < deadline
        time.sleep(0.05)
        status = executor.status(handle, spec)
    assert status.state == AttemptState.SCHEDULER_COMPLETED
    assert status.exit_code == 0
    assert "finished" in executor.logs(handle, spec)


def test_slurm_submit_is_parsable_and_never_waits(tmp_path, monkeypatch):
    executor = SlurmExecutor(ExecutorProfile("quest-login", "slurm"))
    calls = []

    def fake_run(args, timeout=30):
        calls.append(list(args))
        return Mock(returncode=0, stdout="12345;cluster\n", stderr="")

    monkeypatch.setattr(executor, "_run", fake_run)
    handle = executor.submit(JobSpec("echo ok", tmp_path, resources={"cpus": 4, "memory": 8}))
    assert handle.scheduler_id == "12345"
    assert calls[0][0] == "sbatch"
    assert "--parsable" in calls[0]
    assert "--wait" not in calls[0]
    assert calls[0][calls[0].index("--mem") + 1] == "8G"


def test_ssh_slurm_submits_through_openssh_without_wait(tmp_path, monkeypatch):
    profile = ExecutorProfile(
        "quest", "ssh_slurm",
        {"host": "quest", "remote_base_dir": "/scratch/test", "ssh_options": "-o BatchMode=yes"},
    )
    executor = SSHSlurmExecutor(profile)
    local_calls = []
    remote_calls = []

    def fake_run(args, timeout=30):
        local_calls.append(list(args))
        return Mock(returncode=0, stdout="", stderr="")

    def fake_remote(args):
        remote_calls.append(list(args))
        if args and args[0] == "sbatch":
            return Mock(returncode=0, stdout="6789\n", stderr="")
        return Mock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(executor, "_run", fake_run)
    monkeypatch.setattr(executor, "_remote", fake_remote)
    spec = JobSpec("echo ok", tmp_path, remote_workdir="/scratch/test/run")
    handle = executor.submit(spec)
    assert handle.scheduler_id == "6789"
    sbatch = next(call for call in remote_calls if call and call[0] == "sbatch")
    assert "--parsable" in sbatch
    assert "--wait" not in sbatch
    assert executor._ssh_base() == [
        "ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none",
        "-o", "BatchMode=yes", "-T",
    ]
    rsync = next(call for call in local_calls if call[0] == "rsync")
    assert rsync[1] == "-e"
    assert "BatchMode=yes" in rsync[2]
    assert "RemoteCommand=none" in rsync[2]
    assert rsync[2].endswith(" -T")


# ---------------------------------------------------------------------------
# The lifecycle, on local jobs
# ---------------------------------------------------------------------------

def _submit(records, tmp_path, command, *, workdir="work", handler=None, task_id=None):
    task_id = task_id or begin(records, tmp_path)
    spec = JobSpec(command, tmp_path / workdir)
    lifecycle.submit_attempt(records, task_id, spec, LAPTOP, local_config(tmp_path), handler=handler)
    return task_id


def _until_scheduler_done(records, task_id, handler=None):
    deadline = time.monotonic() + 10
    row = lifecycle.reconcile(records, task_id, handler=handler)
    while row["scheduler_state"] not in {"scheduler_completed", "scheduler_failed"}:
        assert time.monotonic() < deadline
        time.sleep(0.05)
        row = lifecycle.reconcile(records, task_id, handler=handler)
    return row


def test_a_job_is_only_completed_after_collection(tmp_path):
    records = store_records(tmp_path)
    handler = FileJobHandler()
    task_id = _submit(records, tmp_path, "printf 'scientific output\\n' > result.txt", handler=handler)
    assert records.task_record(task_id)["state"] == "submitted"

    row = _until_scheduler_done(records, task_id, handler)
    assert row["task_state"] == "awaiting_collection"
    collected = lifecycle.collect(records, task_id, handler)
    assert collected["scheduler_state"] == "completed"
    assert collected["task_state"] == "completed"
    assert (records.job_spec(collected).workdir / "validated.txt").is_file()
    records.close()


def test_scheduler_success_with_missing_output_fails_validation(tmp_path):
    records = store_records(tmp_path)
    handler = FileJobHandler()
    task_id = _submit(records, tmp_path, "true", handler=handler)
    _until_scheduler_done(records, task_id, handler)
    with pytest.raises(FileNotFoundError):
        lifecycle.collect(records, task_id, handler)
    failed = records.latest_attempt_for_task(task_id)
    assert failed["scheduler_state"] == "validation_failed"
    assert failed["task_state"] == "failed"
    assert failed["task_message"].startswith("Output validation failed:")
    # The handler is told, so the task's claims are released at once.
    assert [item[0] for item in handler.abandoned] == [task_id]
    records.close()


def test_cancel_and_retry_are_attempt_aware(tmp_path):
    records = store_records(tmp_path)
    handler = FileJobHandler()
    task_id = _submit(records, tmp_path, "sleep 30", handler=handler)
    cancelled = lifecycle.cancel(records, task_id, handler=handler)
    assert cancelled["scheduler_state"] == "cancelled"
    assert cancelled["task_state"] == "cancelled"
    second = lifecycle.retry(records, task_id, handler=handler)
    assert second["try_index"] == 2
    assert second["task_state"] == "submitted"
    assert handler.retried == [task_id]
    lifecycle.cancel(records, task_id, handler=handler)
    with pytest.raises(ValueError, match="already in terminal attempt state"):
        lifecycle.cancel(records, task_id, handler=handler)
    records.close()


def test_a_local_job_gone_without_a_result_file_fails(tmp_path, monkeypatch):
    records = store_records(tmp_path)
    task_id = begin(records, tmp_path)
    row = records.create_attempt(task_id, "laptop", "local", JobSpec("true", tmp_path / "work"),
                                 local_config(tmp_path))
    records.transition_attempt(row["scheduler_attempt_id"], AttemptState.QUEUED, handle=JobHandle("999999"))
    monkeypatch.setattr(lifecycle, "executor_for", lambda profile: Mock(
        status=lambda handle, spec: JobStatus(AttemptState.UNKNOWN, message="process gone")))
    after = lifecycle.reconcile(records, task_id)
    assert after["task_state"] == "failed"
    assert records.task_record(task_id)["message"] == "process gone"
    records.close()


def test_mut_count_retry_clears_only_generated_outputs(tmp_path):
    workdir = tmp_path / "rg-9"
    (workdir / "artifacts" / "sample").mkdir(parents=True)
    (workdir / "artifacts" / "sample" / "partial.txt").write_text("partial")
    (workdir / "shapemapper_temp").mkdir()
    (workdir / "shapemapper_temp" / "collision.txt").write_text("stale")
    (workdir / "keep.txt").write_text("keep")
    spec = JobSpec("shapemapper --name sample", workdir, remote_workdir="/scratch/nerd-runs/batch/rg-9")

    cleared = clear_retry_outputs(spec)

    assert not (workdir / "artifacts").exists()
    assert not (workdir / "shapemapper_temp").exists()
    assert (workdir / "keep.txt").read_text() == "keep"
    assert cleared.command.startswith("rm -rf -- artifacts shapemapper_temp\n")
    assert cleared.command.endswith("shapemapper --name sample")
    # A second retry does not stack the cleanup.
    assert clear_retry_outputs(cleared).command.count("rm -rf") == 1


def test_wait_collects_when_the_scheduler_finishes(monkeypatch):
    states = iter([{"task_state": "running"}, {"task_state": "awaiting_collection"}])
    sleeps = []
    collected = {"task_state": "completed", "scheduler_state": "completed"}
    records = Mock(is_parent_task=lambda task_id: False)

    monkeypatch.setattr(lifecycle, "reconcile", lambda records, task_id, handler=None: next(states))
    monkeypatch.setattr(lifecycle, "collect", lambda records, task_id, handler: collected)

    row = lifecycle.wait(records, "tsk_x", handler=object(), collect_outputs=True, poll_interval=0.25,
                         sleep=sleeps.append)
    assert row is collected
    assert sleeps == [0.25]
    with pytest.raises(ValueError, match="greater than zero"):
        lifecycle.wait(records, "tsk_x", poll_interval=0)


def test_a_batch_is_watched_and_its_units_collected_independently(tmp_path):
    records = store_records(tmp_path)
    handler = FileJobHandler()
    parent = begin(records, tmp_path, label="fanout")
    for index in range(2):
        child = records.begin_task(task_name="example", scope_kind="unit", output_dir=tmp_path, label="fanout",
                                   parent_task_id=parent, unit_key="unit-%d" % index, unit_label="unit %d" % index,
                                   unit_index=index)
        _submit(records, tmp_path, "printf 'scientific output\\n' > result.txt", workdir="unit-%d" % index,
                handler=handler, task_id=child)
    records.transition_task(parent, TaskState.SUBMITTED)
    assert len(records.child_task_ids(parent)) == 2
    assert records.task_overview(parent)["total_units"] == 2

    seen = []
    finished = lifecycle.watch(records, parent, handler=handler, collect_outputs=True, poll_interval=0.02,
                               on_update=seen.append)
    assert finished["task_state"] == "completed"
    assert finished["counts"] == {"completed": 2}
    assert seen and seen[-1]["task_state"] == "completed"
    records.close()


def test_a_batch_rolls_up_its_units_qc_states(tmp_path):
    records = store_records(tmp_path)
    parent = begin(records, tmp_path)

    def unit(index, state):
        child = records.begin_task(task_name="example", scope_kind="unit", output_dir=tmp_path, label="l",
                                   parent_task_id=parent, unit_key="u%d" % index, unit_label="u%d" % index,
                                   unit_index=index)
        records.transition_task(child, state)

    unit(0, "completed")
    unit(1, "completed_with_warnings")
    assert records.rollup_parent(parent)["state"] == "completed_with_warnings"
    unit(2, "cached")  # a unit whose results were all cache hits is done
    assert records.rollup_parent(parent)["state"] == "completed_with_warnings"
    unit(3, "failed_qc")
    assert records.rollup_parent(parent)["state"] == "partial_success"
    records.close()


def test_reconcile_failed_job_syncs_diagnostics_locally(tmp_path, monkeypatch):
    records = store_records(tmp_path)
    task_id = begin(records, tmp_path)
    spec = JobSpec("false", tmp_path / "work")
    row = records.create_attempt(task_id, "laptop", "local", spec, local_config(tmp_path))
    records.transition_attempt(row["scheduler_attempt_id"], AttemptState.QUEUED, handle=JobHandle("123"))

    class FailedExecutor:
        def status(self, handle, received_spec):
            return JobStatus(AttemptState.SCHEDULER_FAILED, exit_code=9, message="FAILED")

        def collect_diagnostics(self, handle, received_spec):
            received_spec.workdir.mkdir(parents=True, exist_ok=True)
            (received_spec.workdir / "command.log").write_text("shape failed\n")

    monkeypatch.setattr(lifecycle, "executor_for", lambda profile: FailedExecutor())
    failed = lifecycle.reconcile(records, task_id)
    assert failed["task_state"] == "failed"
    assert failed["exit_code"] == 9
    assert (spec.workdir / "command.log").read_text() == "shape failed\n"
    payload = json.loads((spec.workdir / "failure.json").read_text())
    assert payload["slurm_state"] == "FAILED"
    assert payload["task_id"] == task_id
    # Synced once: a second look does not fetch the diagnostics again.
    assert (spec.workdir / ".nerd-diagnostics-synced").is_file()
    records.close()


# ---------------------------------------------------------------------------
# mut_count's work units
# ---------------------------------------------------------------------------

@pytest.fixture
def demo(tmp_path):
    root = new_project(tmp_path)
    import_demo(root, tmp_path)
    return root


def _members(root, label):
    return [r[0] for r in query(root / ".nerd" / "inputs.sqlite",
                                "SELECT s.sample_name FROM samples s JOIN reaction_group_members m "
                                "ON m.sample_id = s.id JOIN reaction_groups g ON g.id = m.group_id "
                                "WHERE g.label = ? ORDER BY s.sample_name", (label,))]


def test_mut_count_plans_one_unit_per_reaction_group_without_duplicate_samples(demo):
    in_group, elsewhere = _members(demo, "75_3")[0], _members(demo, "70_3")[0]
    config = write_config(demo, "mc.yaml", mut_count_config(["75_3", "80_3"], samples=[in_group, elsewhere]))
    task = service.load_task("mut_count", config, project=demo, person="ekc")
    units = task.select(task.session.workspace())
    assert len(units) == len({unit.subject_id for unit in units}) == 15

    partitions = task.partitions(units)
    assert [(key, label, len(items)) for key, label, items in partitions] == [
        ("rg-75_3", "75_3", 7), ("rg-80_3", "80_3", 7), ("samples", "named samples", 1)]
    assert [unit.label for unit in partitions[2][2]] == [elsewhere]


def test_mut_count_refuses_a_selection_with_no_samples_left(demo):
    config = write_config(demo, "mc.yaml", mut_count_config(["70_3"], exclude=_members(demo, "70_3")))
    with pytest.raises(Exception, match="mut_count selected no samples to count") as excinfo:
        service.run_task("mut_count", config, project=demo, person="ekc", dry_run=True)
    assert "is excluded" in excinfo.value.hint
    assert not (demo / ".nerd" / "results").exists()


def test_a_job_that_wrote_no_profiles_fails_each_sample_on_collection(demo, tmp_path, monkeypatch):
    silent = tmp_path / "silent"
    silent.mkdir()
    (silent / "shapemapper").write_text("#!/usr/bin/env bash\necho 'nothing written'\nexit 0\n")
    (silent / "shapemapper").chmod(0o755)
    monkeypatch.setenv("PATH", "%s:%s" % (silent, __import__("os").environ["PATH"]))
    config = write_config(demo, "mc.yaml", mut_count_config(["70_3"]))
    outcome = service.submit_task("mut_count", config, project=demo, person="ekc", executor="local")
    session = service.load_task("mut_count", config, project=demo, person="ekc").session

    done = service.wait(session, outcome.task_id, collect_outputs=True, poll_interval=0.05)
    assert done["task_state"] == "failed"
    assert "No profile for sample" in done["task_message"] and "(and 6 more)" in done["task_message"]
    messages = [r[0] for r in query(Path(outcome.store), "SELECT message FROM results WHERE step = 'mut_count'")]
    assert len(messages) == 7 and all(m.startswith("No profile for sample") for m in messages)
