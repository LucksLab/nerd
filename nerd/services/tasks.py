"""Tasks: list, show, follow and manage your durable tasks.

Each function opens a session for ``person`` in the project, calls
:mod:`nerd.tasks.service` (looked up at call time, so tests may replace
its functions) and closes the session. A task is shown as a
:class:`TaskView`: its overview row, the QC checks its ``qc.json``
records, and the summary ``nerd task show --json`` writes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Mapping, Optional

from nerd.errors import NerdUserError
from nerd.reporting.summary import ArtifactReference, QCCheck, TaskIssue, TaskSummary, status_exit_code
from nerd.services.common import ProjectLike, PathLike, open_session

#: JSON schema of :func:`list_tasks` entries (``nerd task list --json``).
TASK_LIST_SCHEMA_VERSION = "2.0"
#: Actions :func:`act` runs before showing the task.
ACTIONS = ("reconcile", "cancel", "retry", "collect", "wait")


def row_value(row: Mapping[str, Any], key: str, default: Any = None) -> Any:
    """``row[key]``, or ``default`` when the key is missing (or the value is None and a default is given)."""
    try:
        value = row[key]
    except (KeyError, IndexError):
        return default
    return default if value is None and default is not None else value


def next_actions(row: Mapping[str, Any]) -> List[str]:
    """The commands that make sense next for a task in this state."""
    task_id = row["task_id"]
    task_state = row["task_state"]
    attempt_state = row_value(row, "scheduler_state")
    actions = ["nerd task logs %s" % task_id]
    if task_state in {"pending", "submitted", "running", "cancel_requested"}:
        actions.extend(["nerd task watch %s" % task_id, "nerd task cancel %s" % task_id])
    elif task_state == "awaiting_collection" or attempt_state == "scheduler_completed":
        actions.extend(["nerd task collect %s" % task_id, "nerd task wait %s --collect" % task_id])
    elif task_state in {"partial_success", "failed_qc", "failed", "cancelled"} or attempt_state in {
        "scheduler_failed", "submission_failed", "cancelled", "validation_failed"
    }:
        actions.append("nerd task retry %s" % task_id)
    return actions


def _seconds_between(start: Any, end: Any) -> Optional[float]:
    if not start or not end:
        return None
    try:
        return round((datetime.fromisoformat(str(end)) - datetime.fromisoformat(str(start))).total_seconds(), 6)
    except (TypeError, ValueError):
        return None


def qc_checks(session: Any, task_id: str) -> List[QCCheck]:
    """The checks a task's ``qc.json`` records (none when it has no qc.json yet)."""
    from nerd.qc import checks_from_payload, load_qc_file
    from nerd.tasks.service import records_for

    try:
        path = records_for(session, task_id).artifacts(task_id).get("qc_json")
    except NerdUserError:
        return []
    return checks_from_payload(load_qc_file(path, task_id))


def task_checks(session: Any, row: Mapping[str, Any]) -> List[QCCheck]:
    """QC checks recorded for a task (or each unit of a batch, the unit named in ``item``)."""
    children = row_value(row, "children") or []
    if not children:
        return qc_checks(session, str(row["task_id"]))
    checks: List[QCCheck] = []
    for child in children:
        unit = str(child.get("unit_label") or child.get("unit_key") or child["task_id"])
        for check in qc_checks(session, str(child["task_id"])):
            check.item = "%s: %s" % (unit, check.item) if check.item else unit
            checks.append(check)
    return checks


def task_summary(row: Mapping[str, Any], store: Optional[str] = None,
                 checks: Optional[List[QCCheck]] = None) -> TaskSummary:
    """The summary of a task overview row (``nerd task show --json``)."""
    attempt_state = str(row_value(row, "scheduler_state", ""))
    task_state = str(row["task_state"])
    status = {"pending": "queued"}.get(task_state, task_state)
    task_message = row_value(row, "task_message")
    error = row_value(row, "error") or task_message
    submitted = row_value(row, "submitted_at") or row_value(row, "task_started_at")
    started = row_value(row, "scheduler_started_at")
    finished = row_value(row, "scheduler_finished_at")
    collected = row_value(row, "collected_at") or row_value(row, "task_ended_at")
    attempt = row_value(row, "try_index")
    metrics = {
        "attempt": int(attempt) if attempt is not None else None,
        "attempt_state": attempt_state,
        "executor": row_value(row, "executor_profile"),
        "executor_type": row_value(row, "executor_type"),
        "scheduler_id": row_value(row, "scheduler_id"),
        "exit_code": row_value(row, "exit_code"),
        "message": task_message,
    }
    timings = {
        "queue_seconds": _seconds_between(submitted, started),
        "execution_seconds": _seconds_between(started, finished),
        "collection_seconds": _seconds_between(finished, collected),
    }
    artifacts = []
    output_dir = row_value(row, "output_dir")
    if output_dir:
        artifacts.append(ArtifactReference("output_directory", str(output_dir)))
    for kind, path in sorted((row_value(row, "artifacts") or {}).items()):
        artifacts.append(ArtifactReference(str(kind), str(path)))
    parent_counts = row_value(row, "counts") or {}
    attempted = int(row_value(row, "total_units", 1) or 1)
    ok = {"completed", "completed_with_warnings", "cached"}
    return TaskSummary(
        status=status, workflow=str(row["task_name"]), task_id=str(row["task_id"]),
        label=row_value(row, "label"), plugin=row_value(row, "tool"),
        version=row_value(row, "tool_version"), started_at=started or submitted,
        ended_at=collected or finished, duration_seconds=_seconds_between(submitted, collected or finished),
        timings=timings,
        counts={"attempted": attempted,
                "succeeded": (sum(int(parent_counts.get(key, 0)) for key in ok)
                              if parent_counts else (1 if status in ok else 0)),
                "failed": (sum(int(parent_counts.get(key, 0)) for key in ("failed", "failed_qc", "cancelled"))
                           if parent_counts else (1 if status in {"failed", "cancelled", "failed_qc"} else 0)),
                "skipped": 0},
        metrics=metrics,
        failures=([TaskIssue("scheduler_error", str(error))]
                  if error and status in {"failed", "cancelled", "failed_qc"} else []),
        checks=list(checks or []),
        artifacts=artifacts, log_path=row_value(row, "log_path"),
        store_path=store or row_value(row, "store"), next_actions=next_actions(row),
    )


@dataclass
class TaskView:
    """A task as shown: its overview ``row`` (see :func:`nerd.tasks.service.show_task`) and QC ``checks``."""

    row: Dict[str, Any]
    checks: List[QCCheck] = field(default_factory=list)

    @property
    def task_id(self) -> str:
        return str(self.row["task_id"])

    @property
    def state(self) -> str:
        return str(self.row["task_state"])

    @property
    def exit_code(self) -> int:
        """0 ok, 1 failed, 2 partial, 3 QC warnings: what ``nerd run`` exits with for this state."""
        return status_exit_code(self.state)

    def summary(self) -> TaskSummary:
        return task_summary(self.row, checks=self.checks)

    def to_dict(self) -> Dict[str, Any]:
        """The task's summary as ``nerd task show --json`` writes it."""
        return self.summary().to_dict()


def list_entry(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A task list row with the keys of ``nerd task list --json``."""
    return {
        "task_id": row["id"], "workflow": row["task_name"], "label": row["label"],
        "status": row["state"], "owner": row["owner"], "attempt": row["try_index"],
        "executor": row["executor_profile"], "scheduler_id": row["scheduler_id"],
        "started_at": row["started_at"], "ended_at": row["ended_at"],
        "completed_units": row["completed_units"], "total_units": row["total_units"],
    }


def list_tasks(project: ProjectLike = None, *, person: Optional[str] = None, label: Optional[str] = None,
               state: Optional[str] = None, step: Optional[str] = None, limit: int = 50,
               refresh: bool = True) -> List[Dict[str, Any]]:
    """Your root tasks, newest first (the owner's list includes create tasks), as :func:`list_entry` rows.

    ``refresh`` asks each executor about unfinished tasks first.
    """
    from nerd.tasks import service

    session = open_session(project, person)
    try:
        rows = service.list_tasks(session, label=label, state=state, task_name=step, limit=limit, refresh=refresh)
    finally:
        session.close()
    return [list_entry(row) for row in rows]


def _view(session: Any, task_id: str) -> TaskView:
    from nerd.tasks import service

    row = service.show_task(session, task_id, refresh=False)
    return TaskView(dict(row), task_checks(session, row))


def show_task(project: ProjectLike = None, task_id: str = "", *, person: Optional[str] = None,
              refresh: bool = True, config_path: Optional[PathLike] = None) -> TaskView:
    """A task (reconciled with its executor first unless ``refresh`` is False)."""
    return act(project, task_id, "reconcile" if refresh else None, person=person, config_path=config_path)


def act(project: ProjectLike, task_id: str, action: Optional[str], *, person: Optional[str] = None,
        config_path: Optional[PathLike] = None, **options: Any) -> TaskView:
    """Run a lifecycle ``action`` on a task (one of :data:`ACTIONS`, or None), then show it.

    ``options`` go to the action: ``wait`` takes ``collect_outputs`` and ``poll_interval``.
    """
    from nerd.tasks import service

    if action is not None and action not in ACTIONS:
        raise ValueError("Unknown task action %r; choose one of %s." % (action, ", ".join(ACTIONS)))
    session = open_session(project, person, config_path=config_path)
    try:
        if action is not None:
            getattr(service, action)(session, task_id, **options)
        return _view(session, task_id)
    finally:
        session.close()


def task_logs(project: ProjectLike, task_id: str, *, person: Optional[str] = None, tail: int = 100,
              unit: Optional[str] = None, failed_only: bool = False) -> str:
    """The last ``tail`` lines of the latest attempt's log (a batch: each unit's, or ``unit``'s)."""
    from nerd.tasks import service

    session = open_session(project, person)
    try:
        return service.logs(session, task_id, tail, unit, failed_only)
    finally:
        session.close()


def watch_task(project: ProjectLike, task_id: str, *, on_update: Callable[[TaskView], None],
               person: Optional[str] = None, collect: bool = False, poll_interval: float = 2.0) -> TaskView:
    """Follow a task until it ends; ``on_update`` gets a view (with checks once it has ended) at each poll."""
    from nerd.scheduler.lifecycle import TERMINAL_TASK_STATES
    from nerd.tasks import service

    session = open_session(project, person)

    def update(row: Mapping[str, Any]) -> None:
        ended = row["task_state"] in TERMINAL_TASK_STATES
        on_update(TaskView(dict(row), task_checks(session, row) if ended else []))

    try:
        row = service.watch(session, task_id, collect_outputs=collect, poll_interval=poll_interval,
                            on_update=update)
        return TaskView(dict(row), [])
    finally:
        session.close()


__all__ = [
    "TASK_LIST_SCHEMA_VERSION", "ACTIONS", "TaskView", "row_value", "next_actions", "qc_checks", "task_checks",
    "task_summary", "list_entry", "list_tasks", "show_task", "act", "task_logs", "watch_task",
]
