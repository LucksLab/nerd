"""Task records in a store: ``core_tasks`` and its companions, keyed by ``tsk_`` IDs.

A task is recorded in the file of the person who ran it: their results file
(``.nerd/results/<netid>.sqlite``), or, for create, the experiment's inputs
store, which only the owner writes. The tables are A1's ``core_*`` tables
(see ``docs/design/store-schema.md``): an attempt is keyed by
``(task_id, try_index)``, and a state transition by ``(task_id, seq)``.

Every write takes the store's writer lease and one ``BEGIN IMMEDIATE``
transaction and releases both when it commits, so a task never holds the
lease while its engine or job runs. The file is created on the first write.

:class:`StoreTaskRecords` implements :class:`nerd.scheduler.records.TaskRecords`
for :mod:`nerd.scheduler.lifecycle`. An attempt's key
(``scheduler_attempt_id`` in its rows) is ``"<task_id>/<try_index>"``.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from nerd import ids
from nerd.scheduler.models import (
    DONE_TASK_STATES, FAILED_TASK_STATES, FINISHED_TASK_STATES, AttemptState, JobHandle, JobSpec, JobStatus,
    TaskState,
)
from nerd.scheduler.records import job_spec
from nerd.store import schema
from nerd.store.connect import open_store, transaction
from nerd.store.lease import WriterLease

#: Task states after which ``ended_at`` is set.
ENDED_STATES = frozenset(FINISHED_TASK_STATES | {"cached"})

PathLike = Union[str, os.PathLike]


def attempt_key(task_id: str, try_index: int) -> str:
    """The key of one attempt: ``<task_id>/<try_index>``."""
    return "%s/%d" % (task_id, int(try_index))


def split_attempt_key(key: Any) -> Tuple[str, int]:
    text = str(key)
    task_id, sep, index = text.rpartition("/")
    if not sep or not index.isdigit() or not ids.is_id(task_id, "task"):
        raise ValueError("%r is not an attempt key (<tsk_ ID>/<try index>)." % (key,))
    return task_id, int(index)


def _state(value: Union[TaskState, AttemptState, str]) -> str:
    return value.value if hasattr(value, "value") else str(value)


class StoreWriter:
    """One store file, opened for writing on first use and written under its lease."""

    def __init__(self, path: PathLike, role: str, owner: str, project_uuid: Optional[str], *,
                 lease_options: Optional[Mapping[str, Any]] = None) -> None:
        self.path = Path(path)
        self.role = role
        self.owner = schema.person_id(owner)
        self.project_uuid = project_uuid
        self.lease_options = dict(lease_options or {})
        self._conn: Optional[sqlite3.Connection] = None

    def _open(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = open_store(self.path, self.role, create=True, owner=self.owner,
                                    project_uuid=self.project_uuid)
        return self._conn

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """Hold the lease and one write transaction; yield the connection."""
        with WriterLease(self.path, **self.lease_options):
            conn = self._open()
            with transaction(conn):
                yield conn

    def reader(self) -> Optional[sqlite3.Connection]:
        """The connection for reading, or None while the file does not exist."""
        if self._conn is None:
            if not self.path.exists():
                return None
            # Opening for writing may refresh the store's dictionaries, so it
            # happens under the lease.
            with WriterLease(self.path, **self.lease_options):
                self._open()
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


_ATTEMPT_SQL = """
SELECT sa.task_id || '/' || sa.try_index AS scheduler_attempt_id,
       sa.task_id || '/' || sa.try_index AS attempt_id,
       sa.task_id, sa.try_index, sa.executor_profile, sa.executor_type, sa.state AS scheduler_state,
       sa.scheduler_id, sa.remote_workdir, sa.log_path, sa.exit_code, sa.signal, sa.error, sa.submitted_at,
       sa.started_at AS scheduler_started_at, sa.finished_at AS scheduler_finished_at, sa.collected_at,
       sa.job_spec_json, sa.config_path, t.task_name, t.state AS task_state, t.label, t.output_dir,
       t.message AS task_message, t.started_at AS task_started_at, t.ended_at AS task_ended_at,
       t.tool, t.tool_version, t.parent_task_id, t.unit_key, t.unit_label, t.unit_index, t.owner,
       t.scope_kind, t.scope_id
FROM core_scheduler_attempts sa
JOIN core_tasks t ON t.id = sa.task_id
"""


class StoreTaskRecords:
    """:class:`~nerd.scheduler.records.TaskRecords` in a results or inputs store."""

    def __init__(self, path: PathLike, role: str, owner: str, project_uuid: Optional[str], *,
                 lease_options: Optional[Mapping[str, Any]] = None) -> None:
        self.writer = StoreWriter(path, role, owner, project_uuid, lease_options=lease_options)

    @property
    def path(self) -> Path:
        return self.writer.path

    @property
    def owner(self) -> str:
        return self.writer.owner

    def close(self) -> None:
        self.writer.close()

    # -- reading ---------------------------------------------------------------

    def _read(self) -> sqlite3.Connection:
        conn = self.writer.reader()
        if conn is None:
            raise ValueError("No tasks are recorded in %s yet." % self.path)
        return conn

    def _one(self, sql: str, params: Sequence[Any]) -> Optional[Dict[str, Any]]:
        conn = self.writer.reader()
        if conn is None:
            return None
        row = conn.execute(sql, list(params)).fetchone()
        return dict(row) if row is not None else None

    def exists(self, task_id: str) -> bool:
        return self._one("SELECT id FROM core_tasks WHERE id = ?", (task_id,)) is not None

    def task_record(self, task_id: str) -> Dict[str, Any]:
        row = self._one("SELECT * FROM core_tasks WHERE id = ?", (task_id,))
        if row is None:
            raise ValueError("Task %s does not exist in %s." % (task_id, self.path))
        return row

    def get_attempt(self, attempt_key_: Any) -> Dict[str, Any]:
        task_id, try_index = split_attempt_key(attempt_key_)
        row = self._one(_ATTEMPT_SQL + " WHERE sa.task_id = ? AND sa.try_index = ?", (task_id, try_index))
        if row is None:
            raise ValueError("Scheduler attempt %s does not exist." % attempt_key_)
        return row

    def latest_attempt_for_task(self, task_id: str) -> Dict[str, Any]:
        row = self._one(_ATTEMPT_SQL + " WHERE sa.task_id = ? ORDER BY sa.try_index DESC LIMIT 1", (task_id,))
        if row is not None:
            return row
        return self._attemptless_row(task_id)

    def _attemptless_row(self, task_id: str) -> Dict[str, Any]:
        """A task with no scheduler attempt (a batch parent, or a cache hit), in the attempt-row shape."""
        task = self.task_record(task_id)
        failed = task["state"] in FAILED_TASK_STATES
        return {
            "scheduler_attempt_id": None, "attempt_id": None, "task_id": task["id"], "try_index": None,
            "executor_profile": task["backend"] or "local", "executor_type": "synchronous",
            "scheduler_state": "synchronous", "scheduler_id": None, "remote_workdir": None, "log_path": None,
            "exit_code": None, "signal": None, "error": task["message"] if failed else None,
            "submitted_at": task["started_at"], "scheduler_started_at": task["started_at"],
            "scheduler_finished_at": task["ended_at"], "collected_at": task["ended_at"], "job_spec_json": None,
            "config_path": None, "task_name": task["task_name"], "task_state": task["state"],
            "label": task["label"], "output_dir": task["output_dir"], "task_message": task["message"],
            "task_started_at": task["started_at"], "task_ended_at": task["ended_at"], "tool": task["tool"],
            "tool_version": task["tool_version"], "parent_task_id": task["parent_task_id"],
            "unit_key": task["unit_key"], "unit_label": task["unit_label"], "unit_index": task["unit_index"],
            "owner": task["owner"], "scope_kind": task["scope_kind"], "scope_id": task["scope_id"],
        }

    def child_task_ids(self, parent_id: str) -> List[str]:
        conn = self.writer.reader()
        if conn is None:
            return []
        return [str(r[0]) for r in conn.execute(
            "SELECT id FROM core_tasks WHERE parent_task_id = ? ORDER BY unit_index, id", (parent_id,))]

    def is_parent_task(self, task_id: str) -> bool:
        return self._one("SELECT 1 AS x FROM core_tasks WHERE parent_task_id = ? LIMIT 1", (task_id,)) is not None

    def artifacts(self, task_id: str) -> Dict[str, str]:
        conn = self._read()
        return {("%s:%s" % (r[0], r[1]) if r[1] else str(r[0])): str(r[2]) for r in conn.execute(
            "SELECT kind, key, path FROM core_artifacts WHERE task_id = ? ORDER BY kind, key", (task_id,))}

    def scope_members(self, task_id: str) -> List[Dict[str, Any]]:
        conn = self._read()
        return [dict(r) for r in conn.execute(
            "SELECT member_kind, member_id, member_label, extra_json FROM core_task_scope_members "
            "WHERE task_id = ? ORDER BY member_kind, member_id", (task_id,))]

    def transitions(self, task_id: str) -> List[Dict[str, Any]]:
        conn = self._read()
        return [dict(r) for r in conn.execute(
            "SELECT seq, entity_kind, try_index, from_state, to_state, message, created_at "
            "FROM core_state_transitions WHERE task_id = ? ORDER BY seq", (task_id,))]

    def active_root_task_ids(self, terminal: Iterable[str]) -> List[str]:
        conn = self.writer.reader()
        if conn is None:
            return []
        states = sorted(terminal)
        return [str(r[0]) for r in conn.execute(
            "SELECT id FROM core_tasks WHERE parent_task_id IS NULL AND state NOT IN (%s) ORDER BY id DESC"
            % ",".join("?" for _ in states), states)]

    def list_tasks(self, label: Optional[str] = None, state: Optional[str] = None,
                   task_name: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        if limit < 1:
            raise ValueError("Task list limit must be at least 1.")
        conn = self.writer.reader()
        if conn is None:
            return []
        sql = """
            SELECT t.id, t.task_name, t.label, t.state, t.backend, t.started_at, t.ended_at, t.owner,
                   sa.try_index, sa.executor_profile, sa.scheduler_id, sa.state AS attempt_state,
                   (SELECT COUNT(*) FROM core_tasks c WHERE c.parent_task_id = t.id) AS total_units,
                   (SELECT COUNT(*) FROM core_tasks c WHERE c.parent_task_id = t.id
                        AND c.state IN ('completed', 'completed_with_warnings')) AS completed_units,
                   (SELECT COUNT(*) FROM core_tasks c WHERE c.parent_task_id = t.id
                        AND c.state IN ('failed', 'failed_qc')) AS failed_units
            FROM core_tasks t
            LEFT JOIN core_scheduler_attempts sa ON sa.task_id = t.id AND sa.try_index = (
                SELECT MAX(s2.try_index) FROM core_scheduler_attempts s2 WHERE s2.task_id = t.id)
        """
        filters, params = ["t.parent_task_id IS NULL"], []  # type: List[str], List[Any]
        for column, value in (("t.label", label), ("t.state", state), ("t.task_name", task_name)):
            if value:
                filters.append("%s = ?" % column)
                params.append(value)
        # IDs are UUIDv7, so their order is creation order.
        sql += " WHERE " + " AND ".join(filters) + " ORDER BY t.id DESC LIMIT ?"
        params.append(int(limit))
        return [dict(r) for r in conn.execute(sql, params)]

    # -- writing ---------------------------------------------------------------

    @staticmethod
    def _transition(conn: sqlite3.Connection, task_id: str, entity_kind: str, try_index: Optional[int],
                    from_state: Optional[str], to_state: str, message: Optional[str]) -> None:
        seq = conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM core_state_transitions WHERE task_id = ?",
                           (task_id,)).fetchone()[0]
        conn.execute(
            "INSERT INTO core_state_transitions (task_id, seq, entity_kind, try_index, from_state, to_state, "
            "message, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (task_id, int(seq), entity_kind, try_index, from_state, to_state, message, schema.utc_now()))

    def begin_task(self, *, task_name: str, scope_kind: str, output_dir: PathLike, label: str,
                   scope_id: Optional[str] = None, backend: str = "local", cache_key: Optional[str] = None,
                   tool: Optional[str] = None, tool_version: Optional[str] = None,
                   config_hash: Optional[str] = None, parent_task_id: Optional[str] = None,
                   unit_key: Optional[str] = None, unit_label: Optional[str] = None,
                   unit_index: Optional[int] = None, state: Union[TaskState, str] = TaskState.PENDING,
                   message: Optional[str] = None, task_id: Optional[str] = None) -> str:
        """Record a new task; returns its ``tsk_`` ID (``task_id`` when the caller chose it).

        A caller chooses the ID to name a task before it exists, e.g. the web
        API, which answers with the ID while the task starts in another thread.
        """
        if task_id is not None and not ids.is_id(task_id, "task"):
            raise ValueError("%r is not a task ID." % task_id)
        task_id = task_id or ids.new_id("task")
        state_text = _state(state)
        now = schema.utc_now()
        with self.writer.write() as conn:
            conn.execute(
                "INSERT INTO core_tasks (id, owner, parent_task_id, unit_key, unit_label, unit_index, task_name, "
                "scope_kind, scope_id, output_dir, label, backend, cache_key, tool, tool_version, config_hash, "
                "started_at, ended_at, state, message) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "?, ?, ?, ?)",
                (task_id, self.owner, parent_task_id, unit_key, unit_label, unit_index, task_name, scope_kind,
                 scope_id, str(output_dir), label, backend, cache_key, tool, tool_version, config_hash, now,
                 now if state_text in ENDED_STATES else None, state_text, message))
            self._transition(conn, task_id, "task", None, None, state_text, message)
        return task_id

    def transition_task(self, task_id: str, state: Union[TaskState, str], message: Optional[str] = None) -> None:
        state_text = _state(state)
        with self.writer.write() as conn:
            row = conn.execute("SELECT state FROM core_tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                raise ValueError("Task %s does not exist in %s." % (task_id, self.path))
            ended = schema.utc_now() if state_text in ENDED_STATES else None
            conn.execute("UPDATE core_tasks SET state = ?, message = ?, ended_at = ? WHERE id = ?",
                         (state_text, message, ended, task_id))
            self._transition(conn, task_id, "task", None, str(row[0]), state_text, message)

    def create_attempt(self, task_id: str, profile_name: str, executor_type: str, spec: JobSpec,
                       config_path: PathLike) -> Dict[str, Any]:
        log_path = str(Path(spec.workdir) / "command.log")
        now = schema.utc_now()
        with self.writer.write() as conn:
            try_index = int(conn.execute(
                "SELECT COALESCE(MAX(try_index), 0) + 1 FROM core_task_attempts WHERE task_id = ?",
                (task_id,)).fetchone()[0])
            conn.execute(
                "INSERT INTO core_task_attempts (task_id, try_index, command, resources_json, log_path, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (task_id, try_index, spec.command, json.dumps(spec.resources or {}, sort_keys=True), log_path, now))
            conn.execute(
                "INSERT INTO core_scheduler_attempts (task_id, try_index, executor_profile, executor_type, state, "
                "remote_workdir, log_path, job_spec_json, config_path, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (task_id, try_index, profile_name, executor_type, AttemptState.PENDING.value, spec.remote_workdir,
                 log_path, json.dumps(spec.to_dict(), sort_keys=True), str(config_path), now, now))
            self._transition(conn, task_id, "attempt", try_index, None, AttemptState.PENDING.value, None)
        return self.get_attempt(attempt_key(task_id, try_index))

    def transition_attempt(self, attempt_key_: Any, state: AttemptState, *, message: Optional[str] = None,
                           handle: Optional[JobHandle] = None, status: Optional[JobStatus] = None,
                           collected: bool = False) -> None:
        task_id, try_index = split_attempt_key(attempt_key_)
        row = self.get_attempt(attempt_key_)
        now = schema.utc_now()
        values: Dict[str, Any] = {"state": _state(state), "updated_at": now}
        if handle is not None:
            values["scheduler_id"] = handle.scheduler_id
        if status is not None:
            values.update({
                "exit_code": status.exit_code, "signal": status.signal, "error": status.message,
                "started_at": status.started_at or row["scheduler_started_at"],
                "finished_at": status.finished_at or row["scheduler_finished_at"],
            })
        if state == AttemptState.QUEUED and not row["submitted_at"]:
            values["submitted_at"] = now
        if state == AttemptState.RUNNING and not row["scheduler_started_at"]:
            values["started_at"] = now
        if state in {AttemptState.SCHEDULER_COMPLETED, AttemptState.SCHEDULER_FAILED,
                     AttemptState.SUBMISSION_FAILED, AttemptState.CANCELLED} and not row["scheduler_finished_at"]:
            values["finished_at"] = now
        if collected:
            values["collected_at"] = now
        with self.writer.write() as conn:
            conn.execute("UPDATE core_scheduler_attempts SET %s WHERE task_id = ? AND try_index = ?"
                         % ", ".join("%s = ?" % key for key in values),
                         list(values.values()) + [task_id, try_index])
            if status is not None and status.exit_code is not None:
                conn.execute("UPDATE core_task_attempts SET exit_code = ? WHERE task_id = ? AND try_index = ?",
                             (status.exit_code, task_id, try_index))
            self._transition(conn, task_id, "attempt", try_index, str(row["scheduler_state"]), _state(state),
                             message or (status.message if status else None))

    def set_stderr_tail(self, task_id: str, try_index: int, text: Optional[str]) -> None:
        with self.writer.write() as conn:
            conn.execute("UPDATE core_task_attempts SET stderr_tail = ? WHERE task_id = ? AND try_index = ?",
                         (text, task_id, int(try_index)))

    def attach_child(self, child_id: str, parent_id: str, unit_key: str, unit_label: str, unit_index: int) -> None:
        with self.writer.write() as conn:
            conn.execute("UPDATE core_tasks SET parent_task_id = ?, unit_key = ?, unit_label = ?, unit_index = ? "
                         "WHERE id = ?", (parent_id, unit_key, unit_label, unit_index, child_id))

    def record_scope_members(self, task_id: str, members: Iterable[Tuple[str, str, Optional[str],
                                                                       Optional[Mapping[str, Any]]]]) -> None:
        """``(member_kind, member_id, member_label, extra)`` rows; a repeated member keeps the first."""
        rows = [(task_id, str(kind), str(member_id), label, json.dumps(dict(extra), sort_keys=True) if extra else None)
                for kind, member_id, label, extra in members]
        if not rows:
            return
        with self.writer.write() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO core_task_scope_members (task_id, member_kind, member_id, member_label, "
                "extra_json) VALUES (?, ?, ?, ?, ?)", rows)

    def record_artifact(self, task_id: str, kind: str, path: PathLike, key: str = "") -> None:
        with self.writer.write() as conn:
            conn.execute(
                "INSERT INTO core_artifacts (task_id, kind, key, path, created_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(task_id, kind, key) DO UPDATE SET path = excluded.path, created_at = excluded.created_at",
                (task_id, kind, key or "", str(path), schema.utc_now()))

    def record_container_provenance(self, task_id: str, payload: Dict[str, Any]) -> None:
        runtime = payload.get("runtime") or {}
        with self.writer.write() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO core_container_provenance (task_id, oci_reference, oci_digest, sif_path, "
                "sif_checksum, runtime, runtime_version, tool_version, command, execution_host, executor_profile, "
                "executor_type, recorded_at, provenance_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (task_id, payload.get("oci_reference") or "", payload.get("oci_digest"), payload.get("sif_path"),
                 payload.get("sif_checksum"), runtime.get("command"), runtime.get("version"),
                 payload.get("shapemapper_version"), payload.get("command"), payload.get("execution_host"),
                 payload.get("executor_profile"), payload.get("executor_type"),
                 payload.get("recorded_at") or schema.utc_now(), json.dumps(payload, sort_keys=True)))

    # -- batches ---------------------------------------------------------------

    def rollup_parent(self, parent_id: str) -> Dict[str, Any]:
        """Set a batch's state from its units' states (0.2's rule, unchanged)."""
        conn = self._read()
        # A unit whose results were all cache hits ("cached") is done, like a completed one.
        states = [TaskState.COMPLETED.value if str(r[0]) == "cached" else str(r[0]) for r in conn.execute(
            "SELECT state FROM core_tasks WHERE parent_task_id = ?", (parent_id,))]
        if not states:
            return self.task_record(parent_id)
        successes = sum(state in DONE_TASK_STATES for state in states)
        failures = sum(state in FAILED_TASK_STATES for state in states)
        if all(state == TaskState.COMPLETED.value for state in states):
            state = TaskState.COMPLETED
        elif all(item in FINISHED_TASK_STATES for item in states):
            if failures == len(states):
                qc_only = all(item == TaskState.FAILED_QC.value for item in states)
                state = TaskState.FAILED_QC if qc_only else TaskState.FAILED
            elif failures or TaskState.PARTIAL_SUCCESS.value in states:
                state = TaskState.PARTIAL_SUCCESS
            elif TaskState.COMPLETED_WITH_WARNINGS.value in states:
                state = TaskState.COMPLETED_WITH_WARNINGS
            else:
                state = TaskState.COMPLETED
        elif any(item in {TaskState.RUNNING.value, TaskState.COLLECTING.value} for item in states):
            state = TaskState.RUNNING
        elif any(item == TaskState.AWAITING_COLLECTION.value for item in states):
            state = TaskState.AWAITING_COLLECTION
        elif any(item == TaskState.CANCEL_REQUESTED.value for item in states):
            state = TaskState.CANCEL_REQUESTED
        else:
            state = TaskState.SUBMITTED
        message = "%s/%s completed; %s failed" % (successes, len(states), failures)
        current = self.task_record(parent_id)
        if str(current["state"]) != state.value or str(current["message"] or "") != message:
            self.transition_task(parent_id, state, message)
        return self.task_record(parent_id)

    def task_overview(self, task_id: str) -> Dict[str, Any]:
        child_ids = self.child_task_ids(task_id)
        if not child_ids:
            return dict(self.latest_attempt_for_task(task_id))
        self.rollup_parent(task_id)
        task = self.task_record(task_id)
        children = [dict(self.latest_attempt_for_task(child_id)) for child_id in child_ids]
        counts: Dict[str, int] = {}
        for child in children:
            counts[str(child["task_state"])] = counts.get(str(child["task_state"]), 0) + 1
        first = children[0]
        return {
            "is_parent": True, "task_id": task_id, "task_name": task["task_name"], "task_state": task["state"],
            "task_message": task["message"], "label": task["label"], "output_dir": task["output_dir"],
            "task_started_at": task["started_at"], "task_ended_at": task["ended_at"], "tool": task["tool"],
            "tool_version": task["tool_version"], "try_index": None, "scheduler_attempt_id": None,
            "scheduler_state": "batch", "executor_profile": first.get("executor_profile"),
            "executor_type": first.get("executor_type"), "scheduler_id": None, "exit_code": None,
            "error": task["message"] if task["state"] in {"failed", "partial_success", "failed_qc"} else None,
            "submitted_at": task["started_at"], "scheduler_started_at": None, "scheduler_finished_at": None,
            "collected_at": task["ended_at"], "log_path": None, "remote_workdir": None, "parent_task_id": None,
            "unit_key": None, "unit_label": None, "owner": task["owner"], "children": children, "counts": counts,
            "total_units": len(children),
        }

    job_spec = staticmethod(job_spec)


__all__ = ["StoreTaskRecords", "StoreWriter", "attempt_key", "split_attempt_key", "ENDED_STATES"]
