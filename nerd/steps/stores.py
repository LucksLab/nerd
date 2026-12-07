"""Where a project's stores live, and how the steps open them.

A project keeps the owner's inputs in ``.nerd/inputs.sqlite`` and each
person's results in ``.nerd/results/<netid>.sqlite``. A step:

* reads the inputs file read-only;
* reads every results file read-only (:class:`ResultsFiles`), because a
  step may use anyone's results, such as a timecourse fit of someone
  else's mut_count result;
* writes only the person's own results file (:class:`ResultsWriter`),
  holding the writer lease just for the length of each write transaction,
  so a detached worker and the CLI on one computer do not block each other.

This is the small reader the steps need. A4 builds the full cross-file
views (ATTACH and UNION ALL) on top.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple, Union

from nerd import ids
from nerd.store import results as R
from nerd.store import schema
from nerd.store.connect import open_store, read_meta, transaction
from nerd.store.errors import StoreError
from nerd.store.lease import WriterLease
from nerd.utils.logging import get_logger

log = get_logger(__name__)

PathLike = Union[str, os.PathLike]

NERD_DIR = ".nerd"
INPUTS_FILE = "inputs.sqlite"
RESULTS_DIR = "results"


def inputs_path(project: PathLike) -> Path:
    """``<project>/.nerd/inputs.sqlite``."""
    return Path(project) / NERD_DIR / INPUTS_FILE


def results_dir(project: PathLike) -> Path:
    """``<project>/.nerd/results``: one results file per person."""
    return Path(project) / NERD_DIR / RESULTS_DIR


def netid_of(person: str) -> str:
    """The NetID part of a NetID or people.id (``ekc`` or ``ppl_ekc`` -> ``ekc``)."""
    return schema.person_id(person)[len(ids.PREFIXES["person"]) + 1:]


def results_path(project: PathLike, person: str) -> Path:
    """``<project>/.nerd/results/<netid>.sqlite`` for a NetID or people.id."""
    return results_dir(project) / ("%s.sqlite" % netid_of(person))


def open_inputs(path: PathLike, *, project_uuid: Optional[str] = None) -> sqlite3.Connection:
    """The project's inputs store, read-only."""
    return open_store(path, "inputs", read_only=True, project_uuid=project_uuid)


@dataclass(frozen=True)
class Found:
    """A result and the file it was read from."""

    result: R.Result
    conn: sqlite3.Connection
    path: Path

    @property
    def id(self) -> str:
        return self.result.id


class ResultsFiles:
    """Every results file of one project, opened read-only.

    Files are found by listing the results folder, again on each lookup, so
    a file created after this object (your first result, or a colleague's
    file that Dropbox just synced) is read too. A file is used only when
    its name matches its owner (``<netid>.sqlite``): Dropbox's "conflicted
    copy" files and stray copies are skipped with a warning, because their
    results would otherwise appear twice.
    """

    def __init__(self, directory: PathLike, *, project_uuid: Optional[str] = None) -> None:
        self.directory = Path(directory)
        self.project_uuid = project_uuid
        self._open: Dict[Path, Tuple[str, sqlite3.Connection]] = {}
        self._skipped: set = set()

    def _scan(self) -> None:
        if not self.directory.is_dir():
            return
        for path in sorted(self.directory.glob("*.sqlite")):
            if path in self._open or path in self._skipped:
                continue
            try:
                conn = open_store(path, "results", read_only=True, project_uuid=self.project_uuid)
            except StoreError as exc:
                log.warning("Skipping %s: %s", path, exc)
                self._skipped.add(path)
                continue
            owner = str(read_meta(conn).get("owner") or "")
            if path.name != "%s.sqlite" % netid_of(owner or "unknown"):
                log.warning("Skipping %s: it belongs to %s, whose results file is %s.sqlite; "
                            "it is probably a sync copy.", path, owner, netid_of(owner or "unknown"))
                conn.close()
                self._skipped.add(path)
                continue
            self._open[path] = (owner, conn)

    def files(self) -> List[Tuple[str, Path, sqlite3.Connection]]:
        """(owner, path, connection) of every results file, in path order."""
        self._scan()
        return [(owner, path, conn) for path, (owner, conn) in sorted(self._open.items())]

    def connection_of(self, owner: str) -> Optional[sqlite3.Connection]:
        """The read-only connection to ``owner``'s results file, or None."""
        who = schema.person_id(owner)
        for file_owner, _, conn in self.files():
            if file_owner == who:
                return conn
        return None

    def get(self, result_id: str) -> Optional[Found]:
        """The result with this ID, from whichever file holds it."""
        for _, path, conn in self.files():
            result = R.get_result(conn, result_id)
            if result is not None:
                return Found(result, conn, path)
        return None

    def latest(
        self,
        step: str,
        subject_kind: str,
        subject_id: str,
        *,
        owner: Optional[str] = None,
        statuses: Optional[Iterable[str]] = schema.USABLE_STATUSES,
    ) -> Optional[Found]:
        """The most recent usable result of ``step`` on a subject, from anyone.

        With ``owner``, that person's highest version. Without, the newest
        by ``created_at`` across every file; equal times (the same
        millisecond in two files) go to the larger result ID, so the choice
        is the same on every computer.
        """
        best: Optional[Found] = None
        for file_owner, path, conn in self.files():
            if owner is not None and file_owner != schema.person_id(owner):
                continue
            result = R.latest(conn, step, subject_kind, subject_id, owner=owner, statuses=statuses)
            if result is None:
                continue
            if best is None or (result.created_at, result.id) > (best.result.created_at, best.result.id):
                best = Found(result, conn, path)
        return best

    def identical(
        self,
        owner: str,
        step: str,
        subject_kind: str,
        subject_id: str,
        settings: Mapping[str, Any],
        uses: Iterable[R.UseLike],
    ) -> Optional[R.Result]:
        """``owner``'s result that recording these settings and uses would return as a cache hit."""
        conn = self.connection_of(owner)
        if conn is None:
            return None
        row = conn.execute(
            "SELECT id FROM results WHERE owner = ? AND step = ? AND subject_kind = ? AND subject_id = ? "
            "AND settings_hash = ? AND uses_hash = ? AND status <> 'failed' "
            "ORDER BY version DESC LIMIT 1",
            (schema.person_id(owner), step, subject_kind, subject_id,
             R.settings_hash(settings), R.uses_hash(uses)),
        ).fetchone()
        return R.get_result(conn, str(row[0])) if row is not None else None

    def close(self) -> None:
        for _, conn in self._open.values():
            conn.close()
        self._open.clear()


class ResultsWriter:
    """One person's results file, written under the writer lease.

    The file is created on the first write. :meth:`write` takes the lease,
    begins one ``BEGIN IMMEDIATE`` transaction, and releases the lease when
    the transaction commits or rolls back; nothing holds the lease between
    writes, so selecting and running engines never block another writer.
    """

    def __init__(self, path: PathLike, owner: str, project_uuid: Optional[str], *,
                 lease_options: Optional[Mapping[str, Any]] = None) -> None:
        self.path = Path(path)
        self.owner = schema.person_id(owner)
        self.project_uuid = project_uuid
        self.lease_options = dict(lease_options or {})
        self._conn: Optional[sqlite3.Connection] = None

    def _connection(self) -> sqlite3.Connection:
        # Opening for writing may create the file or refresh its dictionaries,
        # so it happens under the lease too.
        if self._conn is None:
            if not self.project_uuid:
                raise StoreError("Cannot create %s without the experiment's UUID; open the experiment "
                                 "through its inputs store." % self.path)
            self._conn = open_store(self.path, "results", create=True, owner=self.owner,
                                    project_uuid=self.project_uuid)
        return self._conn

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """Hold the lease and one write transaction; yield the connection."""
        with WriterLease(self.path, **self.lease_options):
            conn = self._connection()
            with transaction(conn):
                yield conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


class Workspace:
    """What the steps read and write in one project, for one person.

    * ``inputs``: the owner's inputs store, read-only;
    * ``results``: every results file, read-only (:class:`ResultsFiles`);
    * ``writer``: this person's results file (:class:`ResultsWriter`);
    * ``owner``: this person's people.id, the owner of every result recorded.

    ``project_uuid`` defaults to the one recorded in the inputs store.
    """

    def __init__(self, project: PathLike, person: str, *, project_uuid: Optional[str] = None,
                 lease_options: Optional[Mapping[str, Any]] = None) -> None:
        self.project = Path(project)
        self.owner = schema.person_id(person)
        self.inputs = open_inputs(inputs_path(self.project), project_uuid=project_uuid)
        self.project_uuid = project_uuid or read_meta(self.inputs).get("experiment_id")
        self.results = ResultsFiles(results_dir(self.project), project_uuid=self.project_uuid)
        self.writer = ResultsWriter(results_path(self.project, person), self.owner, self.project_uuid,
                                    lease_options=lease_options)

    def close(self) -> None:
        self.writer.close()
        self.results.close()
        self.inputs.close()

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


__all__ = [
    "NERD_DIR", "INPUTS_FILE", "RESULTS_DIR", "inputs_path", "results_dir", "results_path", "netid_of",
    "open_inputs", "Found", "ResultsFiles", "ResultsWriter", "Workspace",
]
