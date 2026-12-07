"""Check that every reference between a project's files resolves.

Within one store, SQLite's foreign keys keep references whole. Between
stores they cannot: a result in ``smf.sqlite`` uses samples from the inputs
store and counts from ``ekc.sqlite``, so those references are plain IDs
(``result_uses.used_id``, ``results.subject_id``, ``results.task_id``).
:func:`check_references` reads every file of the project (read-only) and
reports each reference that names nothing in any of them:

* ``dangling_use`` (error): a ``result_uses`` row whose sample, derived
  sample, reaction group, NMR reaction or result is in no file.
* ``dangling_subject`` (error): a result whose subject is in no file
  (series keys are not IDs and are not checked).
* ``dangling_task`` (error): a ``results.task_id`` or
  ``nmr_trace_files.task_id`` with no ``core_tasks`` row in any file.
* ``duplicate_result`` (error): one result ID in two results files.
* ``unknown_person`` (warning): a ``done_by`` or ``added_by`` that names
  no person, or names two (A2's rule: people.id, NetID, or a unique name).
* ``skipped_file`` (info): a file in the results folder that is not read,
  such as a sync conflict copy.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from nerd.read.files import PathLike, StoreFile, project_files
from nerd.read.views import q

ERROR, WARNING, INFO = "error", "warning", "info"
_USED_TABLES = {"sample": "samples", "derived_sample": "derived_samples", "reaction_group": "reaction_groups",
                "nmr_reaction": "nmr_reactions"}
_ADDED_BY_TABLES = ("constructs", "buffers", "additives", "probes")


@dataclass(frozen=True)
class ReferenceIssue:
    """One reference that does not resolve."""

    severity: str
    code: str
    message: str
    hint: str
    file: Optional[str] = None
    table: Optional[str] = None
    column: Optional[str] = None
    row: Optional[str] = None
    ref_kind: Optional[str] = None
    ref_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def line(self) -> str:
        where = "%s %s" % (Path(self.file).name, self.table) if self.file and self.table else (self.file or "")
        return "%s: %s%s" % (self.severity, self.message, " (%s)" % where if where else "")


@dataclass
class CheckReport:
    """Everything :func:`check_references` found."""

    project_root: Path
    files: List[StoreFile] = field(default_factory=list)
    issues: List[ReferenceIssue] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)

    @property
    def errors(self) -> List[ReferenceIssue]:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def warnings(self) -> List[ReferenceIssue]:
        return [i for i in self.issues if i.severity == WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_root": str(self.project_root), "ok": self.ok,
            "files": [f.to_dict() for f in self.files],
            "n_errors": len(self.errors), "n_warnings": len(self.warnings),
            "counts": dict(self.counts),
            "issues": [i.to_dict() for i in self.issues],
        }


def _open(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect("%s?mode=ro" % Path(path).resolve().as_uri(), uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def _ids(conn: sqlite3.Connection, table: str) -> Set[str]:
    return {str(row[0]) for row in conn.execute("SELECT id FROM %s" % q(table))}


@dataclass
class _Known:
    """IDs found in any file of the project."""

    inputs: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    results: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))  # id -> files
    tasks: Set[str] = field(default_factory=set)
    people: Dict[str, Tuple[str, str, Optional[str]]] = field(default_factory=dict)  # id -> (id, netid, name)

    def person(self, value: str) -> Optional[str]:
        """people.id that ``value`` names by A2's rule, or None when it names nobody or several."""
        text = str(value or "").strip()
        found = {pid for pid, netid, name in self.people.values()
                 if pid == text or netid == text.lower() or (name and name.lower() == text.lower())}
        return found.pop() if len(found) == 1 else None


def _gather(files: Iterable[StoreFile]) -> _Known:
    known = _Known()
    for store in files:
        conn = _open(store.path)
        try:
            for kind, table in _USED_TABLES.items():
                known.inputs[kind] |= _ids(conn, table)
            for (rid,) in conn.execute("SELECT id FROM results"):
                known.results[str(rid)].append(str(store.path))
            known.tasks |= _ids(conn, "core_tasks")
            for pid, netid, name in conn.execute("SELECT id, netid, name FROM people"):
                known.people.setdefault(str(pid), (str(pid), str(netid), name))
        finally:
            conn.close()
    return known


def _check_results_file(store: StoreFile, known: _Known, issues: List[ReferenceIssue]) -> None:
    conn = _open(store.path)
    path = str(store.path)
    try:
        for result_id, used_kind, used_id, role in conn.execute(
                "SELECT result_id, used_kind, used_id, role FROM result_uses ORDER BY result_id, used_kind, used_id"):
            found = used_id in known.results if used_kind == "result" else used_id in known.inputs.get(used_kind, ())
            if not found:
                issues.append(ReferenceIssue(
                    ERROR, "dangling_use",
                    "Result %s uses %s %s (role %r), which is in no file of the experiment."
                    % (result_id, used_kind, used_id, role),
                    "The %s was deleted or its file is missing; restore it, or rerun the step on what "
                    "exists now." % used_kind.replace("_", " "),
                    file=path, table="result_uses", column="used_id", row=result_id,
                    ref_kind=used_kind, ref_id=used_id))
        for result_id, kind, subject, task_id in conn.execute(
                "SELECT id, subject_kind, subject_id, task_id FROM results ORDER BY id"):
            if kind in _USED_TABLES and subject not in known.inputs.get(kind, ()):
                issues.append(ReferenceIssue(
                    ERROR, "dangling_subject",
                    "Result %s is about %s %s, which is in no file of the experiment." % (result_id, kind, subject),
                    "Restore the experiment's inputs store, or drop the result.",
                    file=path, table="results", column="subject_id", row=result_id, ref_kind=kind,
                    ref_id=subject))
            if task_id is not None and task_id not in known.tasks:
                issues.append(ReferenceIssue(
                    ERROR, "dangling_task",
                    "Result %s names task %s, which is in no file of the experiment." % (result_id, task_id),
                    "The task's record is missing; its result still stands, but its logs and attempts are gone.",
                    file=path, table="results", column="task_id", row=result_id, ref_kind="task",
                    ref_id=task_id))
    finally:
        conn.close()


def _check_inputs_file(store: StoreFile, known: _Known, issues: List[ReferenceIssue]) -> None:
    conn = _open(store.path)
    path = str(store.path)
    try:
        unknown: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        for sample_id, name, done_by in conn.execute("SELECT id, sample_name, done_by FROM samples ORDER BY id"):
            if known.person(done_by) is None:
                unknown[("samples", str(done_by))].append(str(name))
        for table in _ADDED_BY_TABLES:
            for row_id, added_by in conn.execute(
                    "SELECT id, added_by FROM %s WHERE added_by IS NOT NULL AND added_by <> ''" % q(table)):
                if known.person(added_by) is None:
                    unknown[(table, str(added_by))].append(str(row_id))
        for (table, who), rows in sorted(unknown.items()):
            column = "done_by" if table == "samples" else "added_by"
            issues.append(ReferenceIssue(
                WARNING, "unknown_person",
                "%s %r names no single person (%d row%s, e.g. %s)." % (
                    column, who, len(rows), "" if len(rows) == 1 else "s", rows[0]),
                "Add the person to the lab's people.yaml, or write their NetID.",
                file=path, table=table, column=column, row=rows[0], ref_kind="person", ref_id=who))
        for reaction_id, role, task_id in conn.execute(
                "SELECT nmr_reaction_id, role, task_id FROM nmr_trace_files WHERE task_id IS NOT NULL"):
            if task_id not in known.tasks:
                issues.append(ReferenceIssue(
                    ERROR, "dangling_task",
                    "NMR trace %s of %s names task %s, which is in no file of the experiment."
                    % (role, reaction_id, task_id),
                    "The task's record is missing; reimport the NMR traces to record them again.",
                    file=path, table="nmr_trace_files", column="task_id", row=reaction_id, ref_kind="task",
                    ref_id=task_id))
    finally:
        conn.close()


def check_files(files: Iterable[StoreFile], *, project_root: Optional[PathLike] = None) -> CheckReport:
    """Check references across ``files`` (inputs, results and saved stores)."""
    files = list(files)
    known = _gather(files)
    issues: List[ReferenceIssue] = []
    for result_id, paths in sorted(known.results.items()):
        # A saved store may hold a copy of a working result; two working files may not.
        results_files = [f for f in files if str(f.path) in set(paths) and f.role == "results"]
        if len(results_files) > 1:
            issues.append(ReferenceIssue(
                ERROR, "duplicate_result",
                "Result %s is in %d results files: %s." % (result_id, len(results_files),
                                                          ", ".join(f.path.name for f in results_files)),
                "Each result lives in its owner's file; remove the copy from the other file.",
                file=str(results_files[1].path), table="results", column="id", row=result_id,
                ref_kind="result", ref_id=result_id))
    for store in files:
        if store.role in ("results", "saved"):
            _check_results_file(store, known, issues)
        if store.role in ("inputs", "saved"):
            _check_inputs_file(store, known, issues)
    counts = {
        "files": len(files), "results": len(known.results), "tasks": len(known.tasks),
        "people": len(known.people), **{"%ss" % kind: len(ids) for kind, ids in known.inputs.items()},
    }
    root = Path(project_root).resolve() if project_root is not None else Path(files[0].path).parent
    return CheckReport(project_root=root, files=files, issues=issues, counts=counts)


def check_references(project_root: PathLike, *, owners: Optional[Iterable[str]] = None) -> CheckReport:
    """Check every cross-file reference of the project at ``project_root``; nothing is written."""
    found = project_files(project_root, owners=owners)
    report = check_files(found.files, project_root=found.root)
    for skipped in found.skipped:
        report.issues.append(ReferenceIssue(
            INFO, "skipped_file", "%s is not read: %s" % (skipped.path.name, skipped.reason),
            "Delete it once you have checked it holds nothing the real file lacks.", file=str(skipped.path)))
    return report


__all__ = ["ReferenceIssue", "CheckReport", "check_references", "check_files", "ERROR", "WARNING", "INFO"]
