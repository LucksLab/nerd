"""Tasks as the web UI shows them, their logs, a result's run log, and the live event stream.

Everything here only reads: the experiment's stores are opened read-only
(``mode=ro``), so listing tasks or following the event stream never takes
a writer's lease, never makes a journal and never changes a synced folder.
Tasks are everyone's: each person's tasks live in their results file, and
the list merges the files as the read layer does.

**Task items** keep the field names of ``fixtures/tasks.json`` (``id``,
``step``, ``owner``, ``executor``, ``state``, ``scope``, ``result_count``,
``message``, ``created_at``) and add ``experiment``, ``label``,
``ended_at``, ``subjects`` (the IDs it runs on), ``results`` (the results
it made), ``progress`` (0 to 1) and ``units`` (a batch's work units).
``state`` is nerd's task state (pending, submitted, running,
awaiting_collection, collecting, completed, completed_with_warnings,
partial_success, failed, failed_qc, cancelled).

**The event stream** (:class:`Tracker`) polls the store files' size and
modification time; only a file that changed is opened (read-only) and
read by each *watcher*. A file that cannot be read at that moment (Dropbox
replacing it, a writer committing) is read again at the next poll. A
watcher is ``watcher(conn, store, memory) -> messages``: ``conn`` is a
read-only connection to one changed file, ``store`` says which file, and
``memory`` is the watcher's own dict for that file in this stream, so it
can tell what is new. The first read of the files that exist when the
stream starts only fills the memories. :data:`WATCHERS` has the task and
result watchers; B3b adds its ``events`` and ``staged_exclusions``
watchers with :func:`add_watcher` (a table a file does not have yet is
skipped).
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

#: The steps whose tasks the UI lists (create tasks are the owner's imports).
STEPS = ("mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit")
#: Task states after which a task never changes again.
ENDED = ("completed", "completed_with_warnings", "partial_success", "failed", "failed_qc", "cancelled", "cached")
#: Result statuses that are a made result (``failed`` and the in-progress ones are not).
MADE = ("completed", "completed_with_warnings", "failed_qc")
_log = logging.getLogger("nerd.web.live")
#: Subject kinds, in words, for a task's scope.
_PLURAL = {"sample": "samples", "reaction_group": "reaction groups", "nmr_reaction": "NMR reactions",
           "derived_sample": "derived samples"}


def _marks(values: Sequence[Any]) -> str:
    return ", ".join("?" for _ in values)


def _plain_time(value: Any) -> Optional[str]:
    return str(value) if value else None


def connect_ro(path: Path, *, timeout: float = 2.0) -> sqlite3.Connection:
    """A read-only connection to one store file (no journal, no lease)."""
    conn = sqlite3.connect("file:%s?mode=ro" % Path(path).resolve().as_posix(), uri=True, timeout=timeout,
                           check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Task items
# ---------------------------------------------------------------------------

def _scope(members: Sequence[sqlite3.Row], row: Mapping[str, Any]) -> str:
    labels = [str(m["member_label"] or m["member_id"]) for m in members]
    if not labels:
        return str(row["scope_id"] or row["label"] or "")
    if len(labels) <= 3:
        return ", ".join(labels)
    kinds = {str(m["member_kind"]) for m in members}
    kind = kinds.pop() if len(kinds) == 1 else None
    return "%d %s" % (len(labels), _PLURAL.get(kind, "subjects") if kind else "subjects")


def task_item(conn: sqlite3.Connection, row: Mapping[str, Any], experiment: Optional[str]) -> Dict[str, Any]:
    """One task as the UI lists it, from a connection that has the task tables and ``results``.

    ``conn`` is a project reader (everyone's files) or one results file.
    """
    task_id = str(row["id"])
    children = [str(r[0]) for r in conn.execute(
        "SELECT id FROM core_tasks WHERE parent_task_id = ? ORDER BY unit_index, id", (task_id,))]
    every = [task_id] + children
    members = [m for m in conn.execute(
        "SELECT member_kind, member_id, member_label, extra_json FROM core_task_scope_members WHERE task_id = ? "
        "ORDER BY member_label, member_id", (task_id,))
        if not (m["extra_json"] and "skipped" in json.loads(m["extra_json"] or "{}"))]
    results = conn.execute(
        "SELECT id, status FROM results WHERE task_id IN (%s) ORDER BY created_at, id" % _marks(every),
        every).fetchall()
    made = [str(r["id"]) for r in results if r["status"] in MADE]
    finished = sum(1 for r in results if r["status"] not in ("pending", "running"))
    state = str(row["state"])
    total = len(members) or len(results)
    if total:
        progress = min(1.0, finished / float(total))
    else:
        progress = 1.0 if state in ENDED else 0.0
    return {
        "id": task_id, "experiment": experiment, "step": str(row["task_name"]), "owner": row["owner"],
        "executor": str(row["backend"]), "state": state, "scope": _scope(members, row),
        "subjects": [str(m["member_id"]) for m in members] or ([str(row["scope_id"])] if row["scope_id"] else []),
        "result_count": len(made), "results": made,
        "progress": progress, "message": str(row["message"] or ""), "label": str(row["label"]),
        "created_at": _plain_time(row["started_at"]), "ended_at": _plain_time(row["ended_at"]),
        "units": len(children) or None,
        "stages": _stages(conn, every, state),
    }


def _stages(conn: sqlite3.Connection, task_ids: Sequence[str], state: str) -> Optional[List[Dict[str, Any]]]:
    """Each sample's stage in a submitted job (``nerd.scheduler.progress``, in its run directory), or None."""
    from nerd.scheduler import progress

    try:
        dirs = [str(r[0]) for r in conn.execute(
            "SELECT path FROM core_artifacts WHERE kind = 'run_dir' AND task_id IN (%s)" % _marks(task_ids),
            list(task_ids))]
    except sqlite3.Error:
        return None
    found_units: List[Mapping[str, Any]] = []
    for path in dirs:
        found = progress.read(Path(path))
        if found is not None:
            found_units.extend(found["units"])
    if not found_units:
        return None
    units = [{"label": str(u.get("label")), "subject": str(u.get("subject") or ""),
              "stage": str(u.get("stage")), "since": u.get("since")} for u in found_units]
    if state in ("completed", "completed_with_warnings", "failed_qc"):
        units = [{**u, "stage": "done" if u["stage"] not in ("failed", "not_run") else u["stage"]} for u in units]
    # A sample whose result failed says why (ShapeMapper's error lines, or that it did not run).
    try:
        failed = {str(r[0]): str(r[1] or "") for r in conn.execute(
            "SELECT subject_id, message FROM results WHERE status = 'failed' AND task_id IN (%s)"
            % _marks(task_ids), list(task_ids))}
    except sqlite3.Error:
        failed = {}
    for unit in units:
        if unit["subject"] in failed:
            unit["message"] = failed[unit["subject"]]
            if unit["stage"] not in ("failed", "not_run"):
                unit["stage"] = "failed"
    return units


def _steps_clause() -> str:
    return "task_name IN (%s)" % ", ".join("'%s'" % step for step in STEPS)


def list_tasks(root: Path, experiment: Optional[str], *, owner: Optional[str] = None,
               state: Optional[str] = None, step: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    """Everyone's step tasks in the experiment, newest first (a batch's work units are in its ``units``)."""
    from nerd.read import open_project_reader
    from nerd.store.schema import person_id

    where = ["parent_task_id IS NULL", _steps_clause()]
    params: List[Any] = []
    if owner:
        where.append("owner = ?")
        params.append(person_id(owner))
    if state:
        where.append("state = ?")
        params.append(state)
    if step:
        where.append("task_name = ?")
        params.append(step)
    conn = open_project_reader(root)
    try:
        rows = conn.execute("SELECT * FROM core_tasks WHERE %s ORDER BY started_at DESC, id DESC LIMIT ?"
                            % " AND ".join(where), params + [int(limit)]).fetchall()
        return [task_item(conn, row, experiment) for row in rows]
    finally:
        conn.close()


def _detail(conn: sqlite3.Connection, row: Mapping[str, Any], experiment: Optional[str]) -> Dict[str, Any]:
    item = task_item(conn, row, experiment)
    task_id = item["id"]
    item["unit_tasks"] = [
        {"id": str(r["id"]), "label": r["unit_label"] or r["unit_key"], "state": str(r["state"]),
         "message": str(r["message"] or "")}
        for r in conn.execute("SELECT * FROM core_tasks WHERE parent_task_id = ? ORDER BY unit_index, id",
                              (task_id,))]
    item["transitions"] = [
        {"at": _plain_time(r["created_at"]), "entity": str(r["entity_kind"]), "state": str(r["to_state"]),
         "message": str(r["message"] or "")}
        for r in conn.execute("SELECT * FROM core_state_transitions WHERE task_id = ? ORDER BY seq", (task_id,))]
    item["artifacts"] = {str(r["kind"]) + (":%s" % r["key"] if r["key"] else ""): str(r["path"])
                         for r in conn.execute("SELECT kind, key, path FROM core_artifacts WHERE task_id = ? "
                                               "ORDER BY kind, key", (task_id,))}
    item["run_dir"] = item["artifacts"].get("run_dir")
    item["output_dir"] = str(row["output_dir"])
    return item


@dataclass
class Found:
    """Where a task or result lives: the experiment's folder and ID."""

    root: Path
    experiment: str


def _experiments() -> Dict[str, Path]:
    from nerd.api.deps import known_experiments

    return known_experiments()


def _find(table: str, ident: str, what: str) -> Found:
    """The opened experiment whose stores hold ``ident`` in ``table`` (read-only), or NotFoundError."""
    from nerd.api.deps import NotFoundError
    from nerd.read import open_project_reader

    for experiment, root in _experiments().items():
        try:
            conn = open_project_reader(root)
        except Exception:  # an experiment that cannot be read here holds nothing we can show
            continue
        try:
            if conn.execute("SELECT 1 FROM %s WHERE id = ?" % table, (ident,)).fetchone() is not None:
                return Found(root, experiment)
        finally:
            conn.close()
    raise NotFoundError("No open experiment has the %s %s." % (what, ident),
                        hint="Open its experiment first (Home, or `nerd experiment open PATH`).")


def find_task(task_id: str) -> Found:
    return _find("core_tasks", task_id, "task")


def find_result(result_id: str) -> Found:
    return _find("results", result_id, "result")


def cancel_task(task_id: str, *, person: str) -> Dict[str, Any]:
    """Stop the person's own submitted task (``nerd task cancel``); the task as listed afterwards.

    Its job is cancelled at the executor (``scancel`` on Quest). What a
    mut_count job finished before it stopped is recorded when nerd next
    looks at it; the samples it did not reach are recorded as not run.
    """
    from nerd.errors import NerdUserError
    from nerd.services import tasks

    found = find_task(task_id)
    conn = open_project_reader_for(found.root)
    try:
        row = conn.execute("SELECT owner, state FROM core_tasks WHERE id = ?", (task_id,)).fetchone()
    finally:
        conn.close()
    if row["owner"] and str(row["owner"]) not in (person, "ppl_%s" % person):
        raise NerdUserError("Task %s is %s's; only they can cancel it." % (task_id, row["owner"]),
                            hint="Ask them, or run `nerd task cancel %s` as them." % task_id)
    if str(row["state"]) in ENDED:
        raise NerdUserError("Task %s has already ended (%s)." % (task_id, row["state"]),
                            hint="There is nothing left to cancel.")
    try:
        tasks.act(found.root, task_id, "cancel", person=person)
        tasks.act(found.root, task_id, "reconcile", person=person)
    except ValueError as exc:
        raise NerdUserError(str(exc), hint="`nerd task show %s` says where it is." % task_id) from exc
    conn = open_project_reader_for(found.root)
    try:
        task = conn.execute("SELECT * FROM core_tasks WHERE id = ?", (task_id,)).fetchone()
        return task_item(conn, task, found.experiment)
    finally:
        conn.close()


def open_project_reader_for(root: Path):
    from nerd.read import open_project_reader

    return open_project_reader(root)


def show_task(task_id: str, *, refresh: bool = False, person: Optional[str] = None) -> Dict[str, Any]:
    """One task with its work units, state changes and artifacts (``refreshed`` says whether it was reconciled).

    ``refresh`` asks the executor first, as ``nerd task show`` does, which
    records what it says: only for the person's own task (anyone else's
    file is theirs to write). Without it nothing is written.
    """
    from nerd.read import open_project_reader
    from nerd.settings.services import current_person
    from nerd.store.schema import person_id

    found = find_task(task_id)
    who = person or current_person()
    refreshed = False
    conn = open_project_reader(found.root)
    try:
        row = conn.execute("SELECT * FROM core_tasks WHERE id = ?", (task_id,)).fetchone()
        mine = row is not None and row["owner"] == person_id(who)
    finally:
        conn.close()
    if refresh and mine and str(row["state"]) not in ENDED:
        from nerd.services import tasks

        tasks.show_task(found.root, task_id, person=who)
        refreshed = True
    conn = open_project_reader(found.root)
    try:
        row = conn.execute("SELECT * FROM core_tasks WHERE id = ?", (task_id,)).fetchone()
        item = _detail(conn, row, found.experiment)
    finally:
        conn.close()
    item["refreshed"] = refreshed
    return item


# ---------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------

def _tail(path: Path, lines: int) -> str:
    text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(text[-lines:] if lines > 0 else text)


#: A running remote job's command log so far (``nerd.scheduler.progress.LOG_FILE``).
PROGRESS_LOG = ".nerd-command-tail.log"


def task_logs(task_id: str, *, tail: int = 200) -> str:
    """A task's logs as text: each job's command log (a batch: each unit's), then the web run's log.

    Read from the files only; a remote job's log that has not been fetched
    yet says so (``nerd task logs ID`` fetches it).
    """
    from nerd.read import open_project_reader
    from nerd.services.launch import run_log_path

    found = find_task(task_id)
    conn = open_project_reader(found.root)
    try:
        row = conn.execute("SELECT * FROM core_tasks WHERE id = ?", (task_id,)).fetchone()
        units = [row] + conn.execute("SELECT * FROM core_tasks WHERE parent_task_id = ? ORDER BY unit_index, id",
                                     (task_id,)).fetchall()
        attempts, run_dirs = {}, {}
        for unit in units:
            attempts[str(unit["id"])] = conn.execute(
                "SELECT * FROM core_scheduler_attempts WHERE task_id = ? ORDER BY try_index DESC LIMIT 1",
                (unit["id"],)).fetchone()
            found_dir = conn.execute("SELECT path FROM core_artifacts WHERE task_id = ? AND kind = 'run_dir'",
                                     (unit["id"],)).fetchone()
            run_dirs[str(unit["id"])] = Path(str(found_dir[0])) if found_dir is not None else None
    finally:
        conn.close()
    sections: List[str] = []
    for unit in units:
        attempt = attempts[str(unit["id"])]
        heading = "== %s: command log ==" % (unit["unit_label"] or unit["unit_key"] or unit["id"])
        candidates = [Path(str(attempt["log_path"]))] if attempt is not None and attempt["log_path"] else []
        if run_dirs[str(unit["id"])] is not None:
            # A job run inside nerd (mut_count on a local executor) writes command.log in its run directory.
            candidates.append(run_dirs[str(unit["id"])] / "command.log")
            # A remote job's log so far, copied while nerd follows it (nerd.scheduler.progress).
            candidates.append(run_dirs[str(unit["id"])] / PROGRESS_LOG)
        log_path = next((path for path in candidates if path.is_file()), None)
        if log_path is not None:
            sections.append("%s\n%s" % (heading, _tail(log_path, tail)))
        elif attempt is not None and attempt["executor_type"] not in ("local", "controller", "synchronous"):
            sections.append("%s\nThe job's log is on %s; `nerd task logs %s` fetches it."
                            % (heading, attempt["executor_profile"], unit["id"]))
    run_log = run_log_path(Path(str(row["output_dir"])), task_id)
    if run_log.is_file():
        sections.append("== nerd ==\n%s" % _tail(run_log, tail))
    if not sections:
        return "Task %s wrote no log here (it ran inside nerd, and not from the web UI)." % task_id
    return "\n\n".join(sections) + "\n"


def result_log(result_id: str) -> Tuple[str, Optional[Path]]:
    """(the raw run log of a result, its path): ShapeMapper's log for mut_count, else its task's logs (S6)."""
    from nerd.api.deps import NotFoundError
    from nerd.pipeline.plugins.mutcount.outputs import find_shapemapper_log
    from nerd.read import open_project_reader

    found = find_result(result_id)
    conn = open_project_reader(found.root)
    try:
        row = conn.execute("SELECT step, task_id FROM results WHERE id = ?", (result_id,)).fetchone()
        details = conn.execute("SELECT output_dir FROM mut_count_details WHERE result_id = ?",
                               (result_id,)).fetchone()
    finally:
        conn.close()
    if row["step"] == "mut_count" and details is not None and details["output_dir"]:
        sample_dir = Path(str(details["output_dir"]))
        path = find_shapemapper_log(sample_dir.parent.parent, sample_dir, sample_dir.name)
        if path is not None and path.is_file():
            return path.read_text(encoding="utf-8", errors="replace"), path
    if row["task_id"]:
        try:
            return task_logs(str(row["task_id"]), tail=0), None
        except NotFoundError:
            pass
    raise NotFoundError("Result %s has no run log in this folder." % result_id,
                        hint="The log stays with the run directory that made it; it may be on another computer.")


# ---------------------------------------------------------------------------
# The event stream
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StoreRef:
    """The store file a watcher is reading: its path, role (inputs or results) and the experiment."""

    path: Path
    role: str
    experiment: Optional[str]


Watcher = Callable[[sqlite3.Connection, StoreRef, Dict[str, Any]], Iterable[Dict[str, Any]]]


def _no_table(exc: sqlite3.Error) -> bool:
    return isinstance(exc, sqlite3.OperationalError) and "no such table" in str(exc)


def watch_tasks(conn: sqlite3.Connection, store: StoreRef, memory: Dict[str, Any]) -> List[Dict[str, Any]]:
    """``{type: task, task}`` for each step task that is new or whose state, message or progress changed."""
    if store.role != "results":
        return []
    seen: Dict[str, Any] = memory.setdefault("tasks", {})
    rows = conn.execute("SELECT * FROM core_tasks WHERE parent_task_id IS NULL AND %s" % _steps_clause()).fetchall()
    counts = {str(r[0]): int(r[1]) for r in conn.execute(
        "SELECT coalesce(t.parent_task_id, t.id), count(r.id) FROM results r JOIN core_tasks t ON t.id = r.task_id "
        "WHERE r.status NOT IN ('pending', 'running') GROUP BY 1")}
    messages = []
    for row in rows:
        key = str(row["id"])
        signature = (str(row["state"]), str(row["message"] or ""), counts.get(key, 0))
        if seen.get(key) != signature:
            seen[key] = signature
            messages.append({"type": "task", "task": task_item(conn, row, store.experiment)})
    return messages


def result_summary(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A result's header with the fixtures' field names (``results.json`` without ``payload``)."""
    return {
        "id": str(row["id"]), "step": str(row["step"]),
        "subject": {"kind": str(row["subject_kind"]), "id": str(row["subject_id"])},
        "owner": str(row["owner"]), "version": int(row["version"]), "task": row["task_id"],
        "status": str(row["status"]), "qc": {"status": str(row["status"])}, "pick": row["pick"],
        "message": str(row["message"] or ""), "created_at": _plain_time(row["created_at"]),
    }


def watch_results(conn: sqlite3.Connection, store: StoreRef, memory: Dict[str, Any]) -> List[Dict[str, Any]]:
    """``{type: result, result}`` for each result that is new or whose status or pick changed."""
    if store.role != "results":
        return []
    seen: Dict[str, Any] = memory.setdefault("results", {})
    messages = []
    for row in conn.execute("SELECT * FROM results ORDER BY created_at, id"):
        key = str(row["id"])
        signature = (str(row["status"]), row["pick"], row["picked_at"])
        if seen.get(key) != signature:
            seen[key] = signature
            messages.append({"type": "result", "result": result_summary(row)})
    return messages


def watch_inputs(conn: sqlite3.Connection, store: StoreRef, memory: Dict[str, Any]) -> List[Dict[str, Any]]:
    """``{type: tree}`` when the inputs store changes (an import added samples, groups or reactions)."""
    if store.role != "inputs":
        return []
    counts = tuple(int(conn.execute("SELECT count(*) FROM %s" % table).fetchone()[0])
                   for table in ("samples", "reaction_groups", "reaction_group_members", "nmr_reactions"))
    if memory.get("counts") == counts:
        return []
    memory["counts"] = counts
    return [{"type": "tree"}]


WATCHERS: List[Watcher] = [watch_tasks, watch_results, watch_inputs]


def add_watcher(watcher: Watcher) -> Watcher:
    """Add a watcher to every stream started afterwards (B3b: history events, staged exclusions)."""
    if watcher not in WATCHERS:
        WATCHERS.append(watcher)
    return watcher


#: A results file's name: a NetID and .sqlite (a sync copy's name has spaces or brackets).
_RESULTS_NAME = re.compile(r"[A-Za-z0-9_.-]+\.sqlite")


def _signature(path: Path) -> Optional[Tuple[int, int]]:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


class Tracker:
    """What one event stream has seen of an experiment's store files; :meth:`poll` returns what is new.

    Result and task messages are followed by one ``{type: tree}`` per
    poll, since progress may have changed.
    """

    def __init__(self, root: Path, experiment: Optional[str], *, watchers: Optional[Sequence[Watcher]] = None):
        self.root = Path(root)
        self.experiment = experiment
        self.watchers = list(watchers) if watchers is not None else list(WATCHERS)
        self.seen: Dict[Path, Optional[Tuple[int, int]]] = {}
        self.memory: Dict[Tuple[int, Path], Dict[str, Any]] = {}
        self.baseline: Optional[Set[Path]] = None
        self.read: Set[Path] = set()

    def files(self) -> List[StoreRef]:
        from nerd.read.files import inputs_path, results_dir

        found = [StoreRef(inputs_path(self.root), "inputs", self.experiment)]
        folder = results_dir(self.root)
        if folder.is_dir():
            # <netid>.sqlite only: the read layer skips sync copies ("ekc (conflicted copy).sqlite") too.
            found += [StoreRef(path, "results", self.experiment) for path in sorted(folder.glob("*.sqlite"))
                      if _RESULTS_NAME.fullmatch(path.name)]
        return found

    def _read(self, store: StoreRef) -> Optional[List[Dict[str, Any]]]:
        try:
            conn = connect_ro(store.path, timeout=1.0)
        except sqlite3.Error:
            return None
        messages: List[Dict[str, Any]] = []
        try:
            for index, watcher in enumerate(self.watchers):
                memory = self.memory.setdefault((index, store.path), {})
                try:
                    messages.extend(watcher(conn, store, memory))
                except sqlite3.Error as exc:
                    if _no_table(exc):
                        continue
                    _log.debug("Reading %s again later: %s", store.path, exc)
                    return None
        except Exception as exc:  # a watcher's bug must not end the stream
            _log.warning("Event stream: cannot read %s: %s", store.path, exc, exc_info=True)
            return None
        finally:
            conn.close()
        return messages

    def poll(self) -> List[Dict[str, Any]]:
        files = self.files()
        first = self.baseline is None
        if first:
            self.baseline = {store.path for store in files}
        messages: List[Dict[str, Any]] = []
        for store in files:
            signature = _signature(store.path)
            if signature is None or self.seen.get(store.path) == signature:
                continue
            found = self._read(store)
            if found is None:
                continue  # mid-sync or locked: read again at the next poll
            self.seen[store.path] = signature
            silent = store.path in self.baseline and store.path not in self.read
            self.read.add(store.path)
            if not silent:
                messages.extend(found)
        if any(m.get("type") in ("task", "result") for m in messages) and not any(
                m.get("type") == "tree" for m in messages):
            messages.append({"type": "tree"})
        return messages


def sse(message: Mapping[str, Any], *, event_id: Optional[int] = None) -> str:
    """One Server-Sent Events message (no ``event:`` name, so ``EventSource.onmessage`` gets it)."""
    head = "id: %d\n" % event_id if event_id is not None else ""
    return "%sdata: %s\n\n" % (head, json.dumps(message, separators=(",", ":"), default=str))


__all__ = ["STEPS", "task_item", "list_tasks", "show_task", "task_logs", "result_log", "find_task", "find_result",
           "Found", "StoreRef", "Watcher", "WATCHERS", "add_watcher", "watch_tasks", "watch_results",
           "watch_inputs", "result_summary", "Tracker", "sse", "connect_ro"]
