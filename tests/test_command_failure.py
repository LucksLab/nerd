"""A failing shell command must surface the tail of its command.log."""

import json
import os
import sqlite3
import time

import yaml

from nerd.cli import app
from nerd.scheduler.executors import LocalProcessExecutor
from nerd.scheduler.models import AttemptState, JobSpec
from nerd.scheduler.profiles import ExecutorProfile
from nerd.utils.io import tail_lines
from tests.helpers_cli import cli_project, write, write_create_config


FAILING = "echo preparing; echo 'ERROR: reference fasta not found' >&2; exit 3"


def test_tail_lines(tmp_path):
    path = tmp_path / "log.txt"
    assert tail_lines(path, 5) == ""
    path.write_text("a\nb\nc\n")
    assert tail_lines(path, 2) == "b\nc"
    assert tail_lines(path, 0) == ""
    assert tail_lines(str(path), 10) == "a\nb\nc"


def test_sync_command_failure_reports_command_log_tail(cli_runner, tmp_path, monkeypatch):
    root = cli_project(tmp_path / "proj")
    created = cli_runner.invoke(app, ["create", "samples", str(write_create_config(root))])
    assert created.exit_code == 0, created.output
    # A ShapeMapper that fails the way a missing reference would.
    shapemapper = write(tmp_path / "bin" / "shapemapper", "#!/bin/sh\n%s\n" % FAILING)
    shapemapper.chmod(0o755)
    monkeypatch.setenv("PATH", "%s:%s" % (shapemapper.parent, os.environ["PATH"]))
    config = write(root / "mut_count.yaml", yaml.safe_dump({"run": {"label": "fail"}, "mut_count": {
        "plugin": "shapemapper", "tool": {"bin": "shapemapper", "execution": "native", "version": "2.3"},
        "reaction_groups": ["rg_1"], "params": {"dms_mode": True, "amplicon": True, "n_proc": 1}}}))

    result = cli_runner.invoke(app, ["run", "mut_count", str(config), "--json"])

    assert result.exit_code == 1, result.output
    summary = json.loads(result.stdout)
    assert summary["status"] == "failed"
    job = next(failure for failure in summary["failures"] if failure["code"] == "job_failed")
    assert job["message"] == "The job exited with code 3: ERROR: reference fasta not found"
    assert job["details"]["exit_code"] == 3
    assert job["details"]["log_path"].endswith("command.log")
    assert "ERROR: reference fasta not found" in job["details"]["log_tail"]
    assert {failure["item"] for failure in summary["failures"] if failure["code"] == "result_failed"} == {
        "sample_1", "sample_2"}
    run_dir = next(a["path"] for a in summary["artifacts"] if a["kind"] == "output_directory")
    assert job["details"]["log_path"] == "%s/command.log" % run_dir
    assert "ERROR: reference fasta not found" in tail_lines("%s/command.log" % run_dir, 5)

    # The task and its results are recorded as failed in the person's results file.
    conn = sqlite3.connect(summary["store_path"])
    try:
        assert conn.execute("SELECT state FROM core_tasks WHERE id = ?",
                            (summary["task_id"],)).fetchone() == ("failed",)
        assert conn.execute("SELECT status, COUNT(*) FROM results GROUP BY status").fetchall() == [("failed", 2)]
    finally:
        conn.close()

    human = cli_runner.invoke(app, ["run", "mut_count", str(config)])
    assert human.exit_code == 1
    assert "failure [job_failed]: The job exited with code 3: ERROR: reference fasta not found" in human.stdout


def test_scheduler_local_process_failure_message_has_log_cause(tmp_path):
    executor = LocalProcessExecutor(ExecutorProfile("local", "local"))
    spec = JobSpec(FAILING, tmp_path)
    handle = executor.submit(spec)
    deadline = time.monotonic() + 5
    status = executor.status(handle, spec)
    while status.state not in {AttemptState.SCHEDULER_COMPLETED, AttemptState.SCHEDULER_FAILED}:
        assert time.monotonic() < deadline
        time.sleep(0.05)
        status = executor.status(handle, spec)
    assert status.state == AttemptState.SCHEDULER_FAILED
    assert status.exit_code == 3
    assert status.message == "exit code 3: ERROR: reference fasta not found"
