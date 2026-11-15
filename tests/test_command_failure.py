"""A failing shell command must surface the tail of its command.log."""

import time

import pytest

from nerd.cli import _failure_summary
from nerd.db import api as db_api
from nerd.pipeline.tasks.base import CommandFailedError, Task
from nerd.scheduler.executors import LocalProcessExecutor
from nerd.scheduler.models import AttemptState, JobSpec
from nerd.scheduler.profiles import ExecutorProfile
from nerd.utils.io import tail_lines


FAILING = "echo preparing; echo 'ERROR: reference fasta not found' >&2; exit 3"


class _FailingCommandTask(Task):
    name = "_failing_command"
    scope_kind = "global"

    def prepare(self, cfg):
        return {}, {}

    def command(self, ctx, inputs, params):
        return FAILING

    def consume_outputs(self, ctx, inputs, params, run_dir, task_id=None):
        raise AssertionError("outputs must not be consumed after a failed command")


def test_tail_lines(tmp_path):
    path = tmp_path / "log.txt"
    assert tail_lines(path, 5) == ""
    path.write_text("a\nb\nc\n")
    assert tail_lines(path, 2) == "b\nc"
    assert tail_lines(path, 0) == ""
    assert tail_lines(str(path), 10) == "a\nb\nc"


def test_sync_command_failure_reports_command_log_tail(tmp_path):
    conn = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(conn)
    cfg = {"run": {"label": "fail", "output_dir": str(tmp_path / "output"), "backend": "local"}}

    with pytest.raises(SystemExit) as excinfo:
        _FailingCommandTask().exec(conn, cfg)

    exc = excinfo.value
    assert isinstance(exc, CommandFailedError)
    assert exc.code == 3
    assert exc.log_path.endswith("command.log")
    assert "ERROR: reference fasta not found" in exc.log_tail
    assert str(exc).startswith("Command returned non-zero exit code: 3. Last lines of ")
    message = conn.execute("SELECT message FROM core_tasks").fetchone()["message"]
    assert "ERROR: reference fasta not found" in message
    assert exc.log_path in message

    failure = _failure_summary("_failing_command", exc, started=time.monotonic()).failures[0]
    assert failure.details["exit_code"] == 3
    assert failure.details["log_path"] == exc.log_path
    assert "ERROR: reference fasta not found" in failure.details["log_tail"]
    conn.close()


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
