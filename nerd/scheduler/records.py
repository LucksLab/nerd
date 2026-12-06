"""Where task records live: the interface the task lifecycle writes through.

The 0.3 task layer keeps tasks, attempts and state transitions in a
person's results file (or, for create, in the inputs store), keyed by
``tsk_`` IDs and written under the store's writer lease
(:class:`nerd.tasks.records.StoreTaskRecords`).

:class:`TaskRecords` is the set of operations the lifecycle needs.
:mod:`nerd.scheduler.lifecycle` (reconcile, collect, cancel, retry, logs,
wait, watch, list) is written against it, so executor handling (local
process, Slurm, Slurm over SSH) does not know which file it writes to.

Rows are mappings with ``scheduler_attempt_id``, ``task_id``,
``try_index``, ``scheduler_state``, ``task_state``, ``job_spec_json``,
``config_path``, ... ``scheduler_attempt_id`` is whatever key the backend
uses for an attempt: ``"<task_id>/<try_index>"`` in a store.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Union, runtime_checkable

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


__all__ = ["TaskRecords", "job_spec", "TaskId", "AttemptKey", "Row"]
