"""Where task records live: the interface the task lifecycle writes through.

:mod:`nerd.scheduler.store` keeps tasks, attempts and state transitions in
the 0.2 database, keyed by integers and given a connection on every call.
The 0.3 task layer keeps the same records in a person's results file (or,
for create, in the inputs store), keyed by ``tsk_`` IDs and written under
the store's writer lease (:class:`nerd.tasks.records.StoreTaskRecords`).

:class:`TaskRecords` is the set of operations both need, named as
:mod:`nerd.scheduler.store` already names them but without the connection
argument. :mod:`nerd.scheduler.lifecycle` (reconcile, collect, cancel,
retry, logs, wait, watch, list) is written against it, so the same
executor handling serves either backend. :class:`LegacyTaskRecords`
adapts the 0.2 functions; it changes nothing they do.

Rows are mappings in the shape :func:`nerd.scheduler.store.get_attempt`
returns (``scheduler_attempt_id``, ``task_id``, ``try_index``,
``scheduler_state``, ``task_state``, ``job_spec_json``, ``config_path``,
...). ``scheduler_attempt_id`` is whatever key the backend uses for an
attempt: an integer in 0.2, ``"<task_id>/<try_index>"`` in a store.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Union, runtime_checkable

from .models import AttemptState, JobHandle, JobSpec, JobStatus, TaskState

TaskId = Union[int, str]
AttemptKey = Union[int, str]
Row = Mapping[str, Any]


@runtime_checkable
class TaskRecords(Protocol):
    """Task, attempt and transition records, whatever file they are kept in."""

    def transition_task(self, task_id: TaskId, state: Union[TaskState, str],
                        message: Optional[str] = None) -> None: ...

    def create_attempt(self, task_id: TaskId, profile_name: str, executor_type: str, spec: JobSpec,
                       config_path: Path) -> Row: ...

    def transition_attempt(self, attempt_key: AttemptKey, state: AttemptState, *,
                           message: Optional[str] = None, handle: Optional[JobHandle] = None,
                           status: Optional[JobStatus] = None, collected: bool = False) -> None: ...

    def get_attempt(self, attempt_key: AttemptKey) -> Row: ...

    def latest_attempt_for_task(self, task_id: TaskId) -> Row: ...

    def task_record(self, task_id: TaskId) -> Row: ...

    def attach_child(self, child_id: TaskId, parent_id: TaskId, unit_key: str, unit_label: str,
                     unit_index: int) -> None: ...

    def child_task_ids(self, parent_id: TaskId) -> List[TaskId]: ...

    def is_parent_task(self, task_id: TaskId) -> bool: ...

    def rollup_parent(self, parent_id: TaskId) -> Row: ...

    def task_overview(self, task_id: TaskId) -> Dict[str, Any]: ...

    def record_container_provenance(self, task_id: TaskId, payload: Dict[str, Any]) -> None: ...

    def list_tasks(self, label: Optional[str] = None, state: Optional[str] = None,
                   task_name: Optional[str] = None, limit: int = 50) -> List[Row]: ...

    def active_root_task_ids(self, terminal: Iterable[str]) -> List[TaskId]: ...


def job_spec(row: Row) -> JobSpec:
    """The job spec an attempt row was submitted with."""
    import json

    return JobSpec.from_dict(json.loads(row["job_spec_json"]))


class LegacyTaskRecords:
    """:class:`TaskRecords` over the 0.2 database (:mod:`nerd.scheduler.store`)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def transition_task(self, task_id, state, message=None) -> None:
        from . import store

        store.transition_task(self.conn, int(task_id), TaskState(state), message)

    def create_attempt(self, task_id, profile_name, executor_type, spec, config_path):
        from . import store

        return store.create_attempt(self.conn, int(task_id), profile_name, executor_type, spec, config_path)

    def transition_attempt(self, attempt_key, state, *, message=None, handle=None, status=None,
                           collected=False) -> None:
        from . import store

        store.transition_attempt(self.conn, int(attempt_key), state, message=message, handle=handle,
                                 status=status, collected=collected)

    def get_attempt(self, attempt_key):
        from . import store

        return store.get_attempt(self.conn, int(attempt_key))

    def latest_attempt_for_task(self, task_id):
        from . import store

        return store.latest_attempt_for_task(self.conn, int(task_id))

    def task_record(self, task_id):
        from . import store

        return store.task_record(self.conn, int(task_id))

    def attach_child(self, child_id, parent_id, unit_key, unit_label, unit_index) -> None:
        from . import store

        store.attach_child(self.conn, int(child_id), int(parent_id), unit_key, unit_label, unit_index)

    def child_task_ids(self, parent_id):
        from . import store

        return store.child_task_ids(self.conn, int(parent_id))

    def is_parent_task(self, task_id) -> bool:
        from . import store

        return store.is_parent_task(self.conn, int(task_id))

    def rollup_parent(self, parent_id):
        from . import store

        return store.rollup_parent(self.conn, int(parent_id))

    def task_overview(self, task_id):
        from . import store

        return store.task_overview(self.conn, int(task_id))

    def record_container_provenance(self, task_id, payload) -> None:
        from . import store

        store.record_container_provenance(self.conn, int(task_id), payload)

    def list_tasks(self, label=None, state=None, task_name=None, limit=50):
        from . import store

        return store.list_tasks(self.conn, label=label, state=state, task_name=task_name, limit=limit)

    def active_root_task_ids(self, terminal: Iterable[str]) -> List[int]:
        states: Sequence[str] = sorted(terminal)
        rows = self.conn.execute(
            "SELECT id FROM core_tasks WHERE parent_task_id IS NULL AND state NOT IN (%s) ORDER BY id DESC"
            % ",".join("?" for _ in states), list(states)).fetchall()
        return [int(row[0]) for row in rows]


__all__ = ["TaskRecords", "LegacyTaskRecords", "job_spec", "TaskId", "AttemptKey", "Row"]
