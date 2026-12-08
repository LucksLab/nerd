"""The lifecycle of a detached task, over any :class:`~nerd.scheduler.records.TaskRecords`.

Reconcile, collect, cancel, retry, logs, wait, watch and list, written
against the records interface, so the task layer drives every executor
(local process, Slurm, Slurm over SSH) the same way and walks the same states:
``submitted`` -> ``running`` -> ``awaiting_collection`` -> ``collecting``
-> a finished state.

What a task does with its outputs is not the lifecycle's business. A
:class:`TaskHandler` supplies it:

* ``collect(records, row, spec)`` reads the outputs of a finished job and
  records them; it returns the task's final state and message;
* ``abandon(records, task_id, message)`` is called when a task ends without
  collection (its job failed, was cancelled or could not be submitted), so
  anything the task had claimed is released at once;
* ``prepare_retry(records, row, spec)`` readies a failed task for another
  attempt (clearing partial outputs, claiming again) and returns the spec
  to submit.

Two rules differ from 0.2, both because a task now holds claims that other
launches wait on:

* a local job whose process is gone without a result file fails the task
  (0.2 left it ``unknown`` forever); a local process cannot come back;
* a controller attempt (a task running inside a ``nerd`` process, recorded
  with scheduler ID ``<host>:<pid>``) whose process is gone on this
  computer fails the task too.
"""

from __future__ import annotations

import json
import os
import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple

from nerd.utils.config import load_config

from . import progress
from .executors import executor_for
from .models import (
    DONE_TASK_STATES, FINISHED_TASK_STATES, AttemptState, JobHandle, JobSpec, JobStatus, TaskState,
)
from .profiles import ExecutorProfile, load_executor_profile
from .records import Row, TaskId, TaskRecords, job_spec

#: Executor types that run inside a nerd process rather than through an executor.
CONTROLLER = "controller"
SYNCHRONOUS = "synchronous"
IN_PROCESS = frozenset({CONTROLLER, SYNCHRONOUS})

#: States after which a root task never changes again ("cached" has no TaskState member).
TERMINAL_TASK_STATES = frozenset(FINISHED_TASK_STATES | {"cached"})
#: Attempt states after which an attempt never changes again.
TERMINAL_ATTEMPT_STATES = frozenset({
    AttemptState.COMPLETED.value, AttemptState.VALIDATION_FAILED.value,
    AttemptState.SUBMISSION_FAILED.value, AttemptState.CANCELLED.value,
})
#: Attempt states an explicit retry may follow.
RETRYABLE_ATTEMPT_STATES = frozenset({
    AttemptState.SCHEDULER_FAILED.value, AttemptState.SUBMISSION_FAILED.value,
    AttemptState.CANCELLED.value, AttemptState.VALIDATION_FAILED.value,
})


class TaskHandler(Protocol):
    """What a task does with its outputs; see the module docstring."""

    def collect(self, records: TaskRecords, row: Row, spec: JobSpec) -> Tuple[str, Optional[str]]: ...

    def abandon(self, records: TaskRecords, task_id: TaskId, message: Optional[str]) -> None: ...

    def prepare_retry(self, records: TaskRecords, row: Row, spec: JobSpec) -> JobSpec: ...


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def this_host() -> str:
    return socket.gethostname()


def controller_id(pid: Optional[int] = None) -> str:
    """The scheduler ID of a controller attempt: ``<host>:<pid>``."""
    return "%s:%d" % (this_host(), os.getpid() if pid is None else int(pid))


def pid_running(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError, ValueError):
        return True
    return True


def dead_controller(scheduler_id: Optional[str]) -> Optional[str]:
    """Why a controller attempt's process is known to be gone, or None.

    Only a process on this computer can be checked; elsewhere the answer is
    "unknown", which is None.
    """
    text = str(scheduler_id or "")
    host, sep, pid = text.rpartition(":")
    if not sep or host != this_host() or not pid.isdigit():
        return None
    if pid_running(int(pid)):
        return None
    return "The nerd process running it (pid %s on %s) ended before it finished." % (pid, host)


def profile_for_row(row: Row) -> ExecutorProfile:
    """The executor profile an attempt was submitted with, from its config snapshot."""
    cfg = load_config(Path(row["config_path"]))
    return load_executor_profile(cfg, str(row["executor_profile"]))


def _attempt_key(row: Row) -> Any:
    return row["scheduler_attempt_id"]


def _abandon(handler: Optional[TaskHandler], records: TaskRecords, task_id: TaskId,
             message: Optional[str]) -> None:
    if handler is not None:
        handler.abandon(records, task_id, message)


def _fail(records: TaskRecords, handler: Optional[TaskHandler], task_id: TaskId, state: TaskState,
          message: Optional[str]) -> None:
    records.transition_task(task_id, state, message)
    _abandon(handler, records, task_id, message)


# ---------------------------------------------------------------------------
# Submit
# ---------------------------------------------------------------------------

def submit_attempt(records: TaskRecords, task_id: TaskId, spec: JobSpec, profile: ExecutorProfile,
                   config_path: Path, *, handler: Optional[TaskHandler] = None) -> Row:
    """Create an attempt and hand its job to the profile's executor (never waits)."""
    row = records.create_attempt(task_id, profile.name, profile.executor_type, spec, config_path)
    key = _attempt_key(row)
    records.transition_attempt(key, AttemptState.SUBMITTING)
    try:
        handle = executor_for(profile).submit(spec)
    except Exception as exc:
        status = JobStatus(AttemptState.SUBMISSION_FAILED, message=str(exc))
        records.transition_attempt(key, AttemptState.SUBMISSION_FAILED, status=status)
        _fail(records, handler, task_id, TaskState.FAILED, "Submission failed: %s" % exc)
        raise
    records.transition_attempt(key, AttemptState.QUEUED, handle=handle)
    records.transition_task(task_id, TaskState.SUBMITTED)
    return records.get_attempt(key)


# ---------------------------------------------------------------------------
# Reconcile
# ---------------------------------------------------------------------------

def _sync_failure_diagnostics(row: Row, status: JobStatus) -> None:
    spec = job_spec(row)
    marker = spec.workdir / ".nerd-diagnostics-synced"
    if marker.is_file():
        return
    spec.workdir.mkdir(parents=True, exist_ok=True)
    payload = {
        "task_id": row["task_id"], "scheduler_id": row["scheduler_id"], "state": status.state.value,
        "slurm_state": status.message, "exit_code": status.exit_code, "signal": status.signal,
        "started_at": status.started_at, "finished_at": status.finished_at,
    }
    (spec.workdir / "failure.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                                               encoding="utf-8")
    executor_for(profile_for_row(row)).collect_diagnostics(JobHandle(str(row["scheduler_id"])), spec)
    marker.write_text(datetime.now().isoformat() + "\n", encoding="utf-8")
    error_marker = spec.workdir / ".nerd-diagnostics-sync-error"
    if error_marker.exists():
        error_marker.unlink()


def _status(row: Row, spec: JobSpec) -> JobStatus:
    try:
        return executor_for(profile_for_row(row)).status(JobHandle(str(row["scheduler_id"])), spec)
    except Exception as exc:
        return JobStatus(AttemptState.UNKNOWN, message="Status check failed: %s" % exc)


def _reconcile_controller(records: TaskRecords, row: Row, handler: Optional[TaskHandler]) -> Row:
    if row["scheduler_state"] in TERMINAL_ATTEMPT_STATES or row["task_state"] in TERMINAL_TASK_STATES:
        return row
    why = dead_controller(row["scheduler_id"])
    if why is None:
        return row
    records.transition_attempt(_attempt_key(row), AttemptState.VALIDATION_FAILED,
                               status=JobStatus(AttemptState.VALIDATION_FAILED, message=why), collected=True)
    _fail(records, handler, row["task_id"], TaskState.FAILED, why)
    return records.latest_attempt_for_task(row["task_id"])


def _progress(row: Row, spec: JobSpec, state: AttemptState) -> Optional[str]:
    """Each sample's stage, read from the job's logs (``progress``), as the task's message."""
    try:
        force = state == AttemptState.SCHEDULER_COMPLETED
        return progress.update(executor_for(profile_for_row(row)), spec, row, state.value, force=force)
    except Exception:
        return None


#: Steps whose cancelled jobs still record what they finished (each sample is its own result).
KEEP_ON_CANCEL = ("mut_count",)


def _collect_cancelled(records: TaskRecords, row: Row, spec: JobSpec, status: JobStatus,
                       handler: Optional[TaskHandler]) -> bool:
    """Record what a cancelled job finished (mut_count: the samples counted before it stopped).

    The others are recorded as failed, saying they did not run. True when
    that worked; False leaves the caller to fail the task as before (a job
    cancelled before it started has no log to fetch).
    """
    if handler is None or str(row.get("task_name")) not in KEEP_ON_CANCEL:
        return False
    try:
        executor_for(profile_for_row(row)).collect(JobHandle(str(row["scheduler_id"])), spec)
        _, message = handler.collect(records, row, spec)
    except Exception:
        return False
    progress.settle(spec.workdir)
    records.transition_attempt(_attempt_key(row), AttemptState.CANCELLED, status=status, collected=True)
    records.transition_task(row["task_id"], TaskState.CANCELLED,
                            "Cancelled; what it finished is kept: %s" % (message or "nothing recorded"))
    return True


def _reconcile_one(records: TaskRecords, task_id: TaskId, handler: Optional[TaskHandler]) -> Row:
    row = records.latest_attempt_for_task(task_id)
    if row["executor_type"] == CONTROLLER:
        return _reconcile_controller(records, row, handler)
    if row["executor_type"] == SYNCHRONOUS or row["scheduler_state"] in TERMINAL_ATTEMPT_STATES:
        return row
    spec = job_spec(row)
    status = _status(row, spec)
    if status.state == AttemptState.UNKNOWN and row["executor_type"] == "local":
        # A local process that ended without a result file is gone for good,
        # unless it wrote the file just after the first look; look once more.
        status = _status(row, spec)
    records.transition_attempt(_attempt_key(row), status.state, status=status)
    where = _progress(row, spec, status.state)
    if status.state in {AttemptState.QUEUED, AttemptState.PENDING, AttemptState.SUBMITTING}:
        records.transition_task(task_id, TaskState.SUBMITTED, where)
    elif status.state == AttemptState.RUNNING:
        records.transition_task(task_id, TaskState.RUNNING, where)
    elif status.state == AttemptState.SCHEDULER_COMPLETED:
        records.transition_task(task_id, TaskState.AWAITING_COLLECTION, where)
    elif status.state == AttemptState.CANCELLED:
        if not _collect_cancelled(records, row, spec, status, handler):
            _fail(records, handler, task_id, TaskState.CANCELLED, status.message)
    elif status.state in {AttemptState.SCHEDULER_FAILED, AttemptState.SUBMISSION_FAILED}:
        diagnostic_error = None
        try:
            _sync_failure_diagnostics(row, status)
        except Exception as exc:
            diagnostic_error = str(exc)
            spec.workdir.mkdir(parents=True, exist_ok=True)
            (spec.workdir / ".nerd-diagnostics-sync-error").write_text(diagnostic_error + "\n", encoding="utf-8")
        message = status.message
        if diagnostic_error:
            message = "%s; diagnostics sync failed: %s" % (message or "FAILED", diagnostic_error)
        _fail(records, handler, task_id, TaskState.FAILED, message)
    elif status.state == AttemptState.UNKNOWN and row["executor_type"] == "local":
        _fail(records, handler, task_id, TaskState.FAILED, status.message)
    return records.latest_attempt_for_task(task_id)


def reconcile(records: TaskRecords, task_id: TaskId, *, handler: Optional[TaskHandler] = None) -> Row:
    """Ask the executor where a task's job is and record what it says."""
    if records.is_parent_task(task_id):
        for child_id in records.child_task_ids(task_id):
            _reconcile_one(records, child_id, handler)
        records.rollup_parent(task_id)
        return records.task_overview(task_id)
    row = _reconcile_one(records, task_id, handler)
    if row["parent_task_id"] is not None:
        records.rollup_parent(row["parent_task_id"])
    return row


# ---------------------------------------------------------------------------
# Collect, cancel, retry
# ---------------------------------------------------------------------------

def _require_durable(row: Row, task_id: TaskId, action: str) -> None:
    if row["executor_type"] in IN_PROCESS:
        raise ValueError("Task %s ran inside nerd, so there is nothing to %s. Run it again to repeat it."
                         % (task_id, action))


def collect(records: TaskRecords, task_id: TaskId, handler: TaskHandler) -> Row:
    """Fetch a finished job's outputs and let ``handler`` record them."""
    if records.is_parent_task(task_id):
        reconcile(records, task_id, handler=handler)
        errors = []
        for child_id in records.child_task_ids(task_id):
            child = records.latest_attempt_for_task(child_id)
            if child["scheduler_state"] == AttemptState.SCHEDULER_COMPLETED.value:
                try:
                    collect(records, child_id, handler)
                except Exception as exc:
                    errors.append("%s: %s" % (child["unit_label"] or child_id, exc))
        records.rollup_parent(task_id)
        overview = records.task_overview(task_id)
        if errors:
            raise RuntimeError("Some work units failed collection: %s" % "; ".join(errors))
        return overview
    row = reconcile(records, task_id, handler=handler)
    _require_durable(row, task_id, "collect")
    state = AttemptState(str(row["scheduler_state"]))
    if state == AttemptState.COMPLETED:
        return row
    if state != AttemptState.SCHEDULER_COMPLETED:
        raise ValueError("Task %s is not ready to collect (attempt state: %s)." % (task_id, state.value))
    key = _attempt_key(row)
    records.transition_attempt(key, AttemptState.COLLECTING)
    spec = job_spec(row)
    progress.mark(spec.workdir, "fetching")
    records.transition_task(task_id, TaskState.COLLECTING, "Fetching results from %s" % row["executor_profile"])
    status = executor_for(profile_for_row(row)).collect(JobHandle(str(row["scheduler_id"])), spec)
    if status.state != AttemptState.SCHEDULER_COMPLETED or status.exit_code not in (None, 0):
        records.transition_attempt(key, AttemptState.SCHEDULER_FAILED, status=status, collected=True)
        _fail(records, handler, task_id, TaskState.FAILED, status.message)
        return records.latest_attempt_for_task(task_id)
    try:
        final_state, message = handler.collect(records, row, spec)
    except Exception as exc:
        progress.mark(spec.workdir, "failed")
        failed = JobStatus(AttemptState.VALIDATION_FAILED, exit_code=status.exit_code, message=str(exc),
                           started_at=status.started_at, finished_at=status.finished_at)
        records.transition_attempt(key, AttemptState.VALIDATION_FAILED, status=failed, collected=True)
        _fail(records, handler, task_id, TaskState.FAILED, "Output validation failed: %s" % exc)
        raise
    progress.settle(spec.workdir)
    complete = JobStatus(AttemptState.COMPLETED, exit_code=status.exit_code,
                         started_at=status.started_at, finished_at=status.finished_at)
    records.transition_attempt(key, AttemptState.COMPLETED, status=complete, collected=True)
    records.transition_task(task_id, TaskState(final_state), message)
    if row["parent_task_id"] is not None:
        records.rollup_parent(row["parent_task_id"])
    return records.latest_attempt_for_task(task_id)


def cancel(records: TaskRecords, task_id: TaskId, *, handler: Optional[TaskHandler] = None) -> Row:
    """Ask the executor to stop a task's job (every unfinished unit of a batch)."""
    if records.is_parent_task(task_id):
        for child_id in records.child_task_ids(task_id):
            row = records.latest_attempt_for_task(child_id)
            if row["task_state"] not in FINISHED_TASK_STATES:
                cancel(records, child_id, handler=handler)
        records.rollup_parent(task_id)
        return records.task_overview(task_id)
    row = records.latest_attempt_for_task(task_id)
    _require_durable(row, task_id, "cancel")
    if row["scheduler_state"] in TERMINAL_ATTEMPT_STATES | {
            AttemptState.SCHEDULER_COMPLETED.value, AttemptState.SCHEDULER_FAILED.value}:
        raise ValueError("Task %s is already in terminal attempt state %s." % (task_id, row["scheduler_state"]))
    key = _attempt_key(row)
    records.transition_attempt(key, AttemptState.CANCEL_REQUESTED)
    executor_for(profile_for_row(row)).cancel(JobHandle(str(row["scheduler_id"])), job_spec(row))
    if row["executor_type"] == "local":
        cancelled = JobStatus(AttemptState.CANCELLED, message="Local process terminated.")
        records.transition_attempt(key, AttemptState.CANCELLED, status=cancelled)
        _fail(records, handler, task_id, TaskState.CANCELLED, cancelled.message)
    else:
        records.transition_task(task_id, TaskState.CANCEL_REQUESTED, "Cancellation requested.")
    return records.latest_attempt_for_task(task_id)


def retry(records: TaskRecords, task_id: TaskId, *, handler: Optional[TaskHandler] = None) -> Row:
    """Submit a failed or cancelled task again, as a new attempt in the same directory."""
    if records.is_parent_task(task_id):
        retried = 0
        for child_id in records.child_task_ids(task_id):
            row = records.latest_attempt_for_task(child_id)
            if row["scheduler_state"] in RETRYABLE_ATTEMPT_STATES:
                retry(records, child_id, handler=handler)
                retried += 1
        if not retried:
            raise ValueError("Task %s has no failed work units to retry." % task_id)
        records.rollup_parent(task_id)
        return records.task_overview(task_id)
    row = records.latest_attempt_for_task(task_id)
    _require_durable(row, task_id, "retry")
    if row["scheduler_state"] not in RETRYABLE_ATTEMPT_STATES:
        raise ValueError("Only failed or cancelled attempts can be retried explicitly.")
    profile = profile_for_row(row)
    spec = job_spec(row)
    if handler is not None:
        spec = handler.prepare_retry(records, row, spec)
    prior_log = spec.workdir / "command.log"
    if prior_log.is_file():
        prior_log.replace(spec.workdir / ("command.attempt-%s.log" % row["try_index"]))
    for name in (".nerd-diagnostics-synced", ".nerd-diagnostics-sync-error", "failure.json"):
        path = spec.workdir / name
        if path.exists():
            path.unlink()
    records.transition_task(task_id, TaskState.PENDING, "Explicit retry requested.")
    return submit_attempt(records, task_id, spec, profile, Path(row["config_path"]), handler=handler)


# ---------------------------------------------------------------------------
# Logs, wait, watch, list
# ---------------------------------------------------------------------------

def _logs_for_row(row: Row, tail: int) -> str:
    log_path = row["log_path"]
    local_path = Path(str(log_path)) if log_path else None
    if local_path is not None and local_path.is_file():
        lines = local_path.read_text(errors="replace").splitlines()
        return "\n".join(lines[-tail:]) if tail > 0 else ""
    if row["executor_type"] in IN_PROCESS:
        # A task that runs no external command (create, NMR fits) records a
        # command.log path that is never written.
        return ("Task %s ran inside nerd and wrote no command log; its messages are in the run log."
                % row["task_id"])
    return executor_for(profile_for_row(row)).logs(JobHandle(str(row["scheduler_id"])), job_spec(row), tail=tail)


def logs(records: TaskRecords, task_id: TaskId, tail: int = 100, unit: Optional[str] = None,
         failed_only: bool = False, *, handler: Optional[TaskHandler] = None) -> str:
    """The last ``tail`` lines of a task's command log (each unit's, for a batch)."""
    reconcile(records, task_id, handler=handler)
    if not records.is_parent_task(task_id):
        return _logs_for_row(records.latest_attempt_for_task(task_id), tail)
    rows = [records.latest_attempt_for_task(child_id) for child_id in records.child_task_ids(task_id)]
    if unit is not None:
        rows = [row for row in rows if str(row["unit_key"]) == unit or str(row["unit_label"]) == unit]
        if not rows:
            raise ValueError("Task %s has no work unit %r." % (task_id, unit))
    if failed_only:
        rows = [row for row in rows if row["task_state"] in {"failed", "cancelled"}]
    sections = []
    for row in rows:
        text = _logs_for_row(row, tail)
        if text or unit is not None or failed_only:
            sections.append("== %s (task %s) ==\n%s" % (row["unit_label"] or row["unit_key"], row["task_id"], text))
    return "\n\n".join(sections)


def wait(records: TaskRecords, task_id: TaskId, *, handler: Optional[TaskHandler] = None,
         collect_outputs: bool = False, poll_interval: float = 1.0,
         sleep: Callable[[float], None] = time.sleep) -> Row:
    """Poll until the task finishes, or (without ``collect_outputs``) awaits collection."""
    if poll_interval <= 0:
        raise ValueError("Poll interval must be greater than zero.")
    while True:
        row = reconcile(records, task_id, handler=handler)
        if row["task_state"] == TaskState.AWAITING_COLLECTION.value:
            if not collect_outputs or handler is None:
                return row
            return collect(records, task_id, handler)
        if records.is_parent_task(task_id) and collect_outputs and handler is not None:
            _collect_ready_children(records, task_id, handler)
            row = records.task_overview(task_id)
        if row["task_state"] in TERMINAL_TASK_STATES:
            return row
        sleep(poll_interval)


def _collect_ready_children(records: TaskRecords, task_id: TaskId, handler: TaskHandler) -> None:
    for child_id in records.child_task_ids(task_id):
        child = records.latest_attempt_for_task(child_id)
        if child["scheduler_state"] == AttemptState.SCHEDULER_COMPLETED.value:
            try:
                collect(records, child_id, handler)
            except Exception:
                pass  # recorded on the child; the batch rollup reports it
    records.rollup_parent(task_id)


def watch(records: TaskRecords, task_id: TaskId, *, handler: Optional[TaskHandler] = None,
          collect_outputs: bool = False, poll_interval: float = 2.0,
          on_update: Optional[Callable[[Any], None]] = None,
          sleep: Callable[[float], None] = time.sleep) -> Row:
    """Watch a task in the foreground; stopping the watch never cancels the job."""
    if poll_interval <= 0:
        raise ValueError("Poll interval must be greater than zero.")
    while True:
        row = reconcile(records, task_id, handler=handler)
        if collect_outputs and handler is not None:
            if records.is_parent_task(task_id):
                _collect_ready_children(records, task_id, handler)
                row = records.task_overview(task_id)
            elif row["task_state"] == TaskState.AWAITING_COLLECTION.value:
                row = collect(records, task_id, handler)
        if on_update is not None:
            on_update(row)
        if not collect_outputs and row["task_state"] == TaskState.AWAITING_COLLECTION.value:
            return row
        if row["task_state"] in TERMINAL_TASK_STATES:
            return row
        sleep(poll_interval)


def list_tasks(records: TaskRecords, *, label: Optional[str] = None, state: Optional[str] = None,
               task_name: Optional[str] = None, limit: int = 50, refresh: bool = True,
               handler: Optional[TaskHandler] = None) -> List[Row]:
    """Root tasks, newest first; unfinished ones are reconciled first unless ``refresh`` is False."""
    if refresh:
        for task_id in records.active_root_task_ids(TERMINAL_TASK_STATES):
            reconcile(records, task_id, handler=handler)
    return records.list_tasks(label=label, state=state, task_name=task_name, limit=limit)


def done(state: Optional[str]) -> bool:
    """True for the states that count as finished with usable results."""
    return str(state or "") in DONE_TASK_STATES


__all__ = [
    "CONTROLLER", "SYNCHRONOUS", "IN_PROCESS", "TERMINAL_TASK_STATES", "TERMINAL_ATTEMPT_STATES",
    "RETRYABLE_ATTEMPT_STATES", "TaskHandler", "this_host", "controller_id", "pid_running",
    "dead_controller", "profile_for_row", "submit_attempt", "reconcile", "collect", "cancel", "retry",
    "logs", "wait", "watch", "list_tasks", "done",
]
