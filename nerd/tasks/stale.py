"""Stale claims: pending or running results whose task can no longer record them.

A task claims its results (``pending``) before its engine runs and records
them after. A launch that finds an identical pending result treats it as a
cache hit, since another task is making it; so a claim whose task died
would block that result forever. :func:`reap_stale_claims` finds such
claims in your results file and marks them ``failed`` with a message,
which the next launch retries in place (a failed result is never a cache
hit). Every 0.3 task calls it before it selects.

A claim is stale when its task:

* is not recorded in your results file, or has already finished (its
  collection or its run ended without recording the result);
* ran inside a nerd process on this computer that is gone (a controller
  attempt, ``<host>:<pid>``);
* ran as a local job started from this computer whose process is gone
  without writing its result file;
* has an attempt that failed, was cancelled or could not be submitted;
* (with ``check_scheduler``) ran on Slurm, and the scheduler now says the
  job failed or was cancelled. A Slurm job that finished is not stale: its
  task awaits collection, which records the results.

What cannot be checked from here (a process on another computer, Slurm
while offline) is left alone. Claims made without a task (``task_id``
NULL, by code calling the steps directly) are left alone too.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from nerd.scheduler import lifecycle
from nerd.scheduler.executors import RESULT_FILE
from nerd.scheduler.models import AttemptState, TaskState
from nerd.steps.stores import Workspace
from nerd.store import results as R
from nerd.tasks.records import StoreTaskRecords

#: Attempt states after which a task's claims cannot be recorded any more.
DEAD_ATTEMPT_STATES = frozenset({
    AttemptState.SCHEDULER_FAILED.value, AttemptState.SUBMISSION_FAILED.value,
    AttemptState.CANCELLED.value, AttemptState.VALIDATION_FAILED.value,
})
SCHEDULED = frozenset({"slurm", "ssh_slurm"})


@dataclass
class Reaped:
    """One claim marked failed, and why."""

    result_id: str
    task_id: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {"result_id": self.result_id, "task_id": self.task_id, "reason": self.reason}


def _local_job_gone(row: Dict[str, Any]) -> Optional[str]:
    """Why a local job is known to be gone, or None (it runs, or it ran elsewhere)."""
    spec = StoreTaskRecords.job_spec(row)
    if spec.provenance.get("controller_host") != lifecycle.this_host():
        return None  # its process is on another computer
    if (Path(spec.workdir) / RESULT_FILE).exists():
        return None  # finished; collection records it
    pid = str(row.get("scheduler_id") or "")
    if not pid.isdigit() or lifecycle.pid_running(int(pid)):
        return None
    return "Its local job (pid %s) ended without a result file." % pid


def _why_dead(records: StoreTaskRecords, task_id: str, check_scheduler: bool) -> Optional[str]:
    if not records.exists(task_id):
        return "Its task %s is not recorded in %s." % (task_id, records.path.name)
    row = records.latest_attempt_for_task(task_id)
    state = str(row["task_state"])
    if state in lifecycle.TERMINAL_TASK_STATES:
        return "Its task %s ended (%s) without recording it." % (task_id, state)
    attempt = str(row["scheduler_state"] or "")
    if attempt in DEAD_ATTEMPT_STATES:
        return "Its task %s's attempt ended %s." % (task_id, attempt)
    executor = str(row["executor_type"] or "")
    if executor == lifecycle.CONTROLLER:
        return lifecycle.dead_controller(row["scheduler_id"])
    if executor == "local" and row["scheduler_id"]:
        return _local_job_gone(row)
    if executor in SCHEDULED and check_scheduler and row["scheduler_id"]:
        # Ask the scheduler; reconcile records a failed or cancelled job on the task.
        try:
            after = lifecycle.reconcile(records, task_id)
        except Exception:
            return None  # offline or unreachable: leave the claim alone
        if str(after["task_state"]) in {TaskState.FAILED.value, TaskState.CANCELLED.value}:
            return "Its task %s's job ended %s: %s" % (task_id, after["task_state"],
                                                      after.get("error") or after.get("task_message") or "")
    return None


def reap_stale_claims(ws: Workspace, *, records: Optional[StoreTaskRecords] = None,
                      check_scheduler: bool = False) -> List[Reaped]:
    """Mark your stale claims failed (see the module docstring); returns what was reaped.

    ``records`` holds your task records (default: your results file).
    ``check_scheduler`` asks Slurm about the tasks of scheduled jobs (over
    SSH for ``ssh_slurm``); without it they are left alone.
    """
    conn = ws.results.connection_of(ws.owner)
    if conn is None:
        return []
    claims = conn.execute(
        "SELECT id, task_id FROM results WHERE owner = ? AND status IN ('pending', 'running') "
        "AND task_id IS NOT NULL ORDER BY task_id, id", (ws.owner,)).fetchall()
    if not claims:
        return []
    if records is None:
        records = StoreTaskRecords(ws.writer.path, "results", ws.owner, ws.project_uuid,
                                   lease_options=ws.writer.lease_options)
    by_task: Dict[str, List[str]] = {}
    for result_id, task_id in claims:
        by_task.setdefault(str(task_id), []).append(str(result_id))
    reaped: List[Reaped] = []
    for task_id, result_ids in by_task.items():
        why = _why_dead(records, task_id, check_scheduler)
        if why is None:
            continue
        message = "Stale claim: %s" % why
        with ws.writer.write() as wconn:
            for result_id in result_ids:
                row = wconn.execute("SELECT status FROM results WHERE id = ?", (result_id,)).fetchone()
                if row is not None and str(row[0]) in ("pending", "running"):
                    R.set_status(wconn, result_id, "failed", message)
                    reaped.append(Reaped(result_id, task_id, why))
        if records.exists(task_id):
            row = records.latest_attempt_for_task(task_id)
            if str(row["task_state"]) not in lifecycle.TERMINAL_TASK_STATES:
                if row["scheduler_attempt_id"] and str(row["scheduler_state"]) not in lifecycle.TERMINAL_ATTEMPT_STATES:
                    records.transition_attempt(row["scheduler_attempt_id"], AttemptState.VALIDATION_FAILED,
                                               message=why)
                records.transition_task(task_id, TaskState.FAILED, why)
                if row["parent_task_id"]:
                    records.rollup_parent(row["parent_task_id"])
    return reaped


__all__ = ["reap_stale_claims", "Reaped", "DEAD_ATTEMPT_STATES"]
