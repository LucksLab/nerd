"""One read-only SQLite connection over every store of a project.

:func:`open_project_reader` lists the project's stores
(:func:`nerd.read.files.project_files`) and returns a
:class:`ProjectReader`: a :class:`sqlite3.Connection` whose TEMP views
(:mod:`nerd.read.views`) join the inputs store and everyone's results.

Two ways to see many files, chosen by SQLite's runtime ATTACH limit
(``SQLITE_LIMIT_ATTACHED``, 10 by default):

* **attached**: the connection's main database is in memory and every store
  is attached read-only (``mode=ro``) as its own schema. Nothing is copied.
* **merged**: when there are more files than the limit, their rows are
  copied into one temporary database, in memory or (``merge_dir``) a file
  removed on close. Copying attaches one store at a time, or reads it
  through its own connection when the limit allows no attachment at all.

The views are generated from the same :class:`~nerd.read.views.Layout`
either way, so both give the same rows. A reader never writes a store:
each is opened with ``mode=ro``, a read-only connection makes no journal,
and once the views exist the connection is set ``query_only``.
"""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from nerd.read.files import INPUT_ROLES, RESULT_ROLES, PathLike, SkippedFile, StoreFile, project_files
from nerd.read.views import Arm, Layout, build_views, q
from nerd.store import dictionary, schema
from nerd.store.connect import BUSY_TIMEOUT_MS
from nerd.store.errors import StoreError

ATTACHED = "attached"
MERGED = "merged"
#: SQLite's compile-time default for SQLITE_LIMIT_ATTACHED.
DEFAULT_ATTACH_LIMIT = 10


class ProjectReader(sqlite3.Connection):
    """A read-only connection over a project's stores, with the read views.

    Attributes set by :func:`open_reader`: ``project_root``, ``files``
    (the :class:`~nerd.read.files.StoreFile` records read), ``skipped``,
    ``mode`` (``attached`` or ``merged``), ``attach_limit``, ``layout`` and
    ``merge_path`` (the merged database file, or None).
    """

    project_root: Optional[Path] = None
    files: Tuple[StoreFile, ...] = ()
    skipped: Tuple[SkippedFile, ...] = ()
    mode: str = ATTACHED
    attach_limit: int = DEFAULT_ATTACH_LIMIT
    layout: Optional[Layout] = None
    merge_path: Optional[Path] = None

    @property
    def project_uuid(self) -> Optional[str]:
        return next((f.project_uuid for f in self.files if f.project_uuid), None)

    @property
    def owners(self) -> List[str]:
        """people.id of everyone whose results are read, sorted."""
        return sorted({f.owner for f in self.files if f.role in RESULT_ROLES and f.owner})

    def close(self) -> None:
        super().close()
        path, self.merge_path = self.merge_path, None
        if path is not None:
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


def _uri(path: Path) -> str:
    return "%s?mode=ro" % Path(path).resolve().as_uri()


def _schema_names(files: Sequence[StoreFile]) -> List[str]:
    """A schema name per file: inputs, results_<netid>, saved_<n>; unique and SQL-safe."""
    names: List[str] = []
    for index, store in enumerate(files):
        if store.role == "inputs":
            base = "inputs"
        elif store.role == "results":
            base = "results_" + re.sub(r"\W", "_", schema.person_id(store.owner or "unknown")[len("ppl_"):])
        else:
            base = "%s_%d" % (re.sub(r"\W", "_", store.role), index)
        name, n = base, 2
        while name in names:
            name, n = "%s_%d" % (base, n), n + 1
        names.append(name)
    return names


def _check_files(files: Sequence[StoreFile]) -> None:
    if not any(f.role in INPUT_ROLES for f in files):
        raise StoreError("A reader needs an inputs store; none was given.",
                         hint="Open an experiment with open_project_reader, or pass its inputs store first.")
    projects = {f.project_uuid for f in files if f.project_uuid}
    if len(projects) > 1:
        raise StoreError("These stores belong to different experiments (%s)." % ", ".join(sorted(projects)),
                         hint="Read one experiment at a time.")
    for store in files:
        if store.role not in INPUT_ROLES + RESULT_ROLES:
            raise StoreError("A reader cannot read a %r store (%s)." % (store.role, store.path),
                             hint="Pass inputs, results or saved stores.")


def _ordered(files: Sequence[StoreFile]) -> List[StoreFile]:
    """Inputs first, then results files, then saved files: the first-wins order for shared rows."""
    rank = {"inputs": 0, "results": 1, "saved": 2}
    return sorted(files, key=lambda f: (rank.get(f.role, 9), str(f.path)))


# ---------------------------------------------------------------------------
# Attached
# ---------------------------------------------------------------------------

def _attach_all(conn: ProjectReader, files: Sequence[StoreFile]) -> Tuple[Layout, List[str]]:
    names = _schema_names(files)
    for store, name in zip(files, names):
        conn.execute("ATTACH DATABASE ? AS %s" % q(name), (_uri(store.path),))
    inputs = tuple(n for f, n in zip(files, names) if f.role in INPUT_ROLES)
    results = tuple(Arm(n, f.role) for f, n in zip(files, names) if f.role in RESULT_ROLES)
    if not results:
        # Nobody has results yet: the inputs store's empty results tables stand in, so
        # every view still has one arm.
        results = (Arm(inputs[0], "results"),)
    # A file written before a schema-1 table existed reads as having no rows in it.
    missing = tuple((n, table) for n in names for table in schema.missing_tables(conn, n))
    return Layout(inputs=inputs, results=results, tasks=tuple(names), missing=missing), names


# ---------------------------------------------------------------------------
# Merged
# ---------------------------------------------------------------------------

_SHARED_GROUPS = (schema.REGISTRY, schema.INPUTS, schema.TASKS)


def _copy_tables(store: StoreFile, missing: Sequence[str] = ()) -> List[Tuple[str, bool]]:
    """(table, first_wins) to copy from a store: shared rows keep the first copy, results rows all.

    ``missing`` are tables the file lacks (written before they existed); nothing is copied from them.
    """
    tables = []
    for name, group, _ in schema.TABLES:
        if name in missing:
            continue
        if group in _SHARED_GROUPS and (store.role in INPUT_ROLES or group == schema.TASKS):
            tables.append((name, True))
        elif group == schema.RESULTS and store.role in RESULT_ROLES:
            tables.append((name, False))
    return tables


class _Transaction:
    """BEGIN ... COMMIT on an autocommit connection (ATTACH cannot run inside a transaction)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def __enter__(self) -> sqlite3.Connection:
        self.conn.execute("BEGIN")
        return self.conn

    def __exit__(self, kind, *_) -> bool:
        self.conn.execute("COMMIT" if kind is None else "ROLLBACK")
        return False


def _copy_attached(conn: sqlite3.Connection, store: StoreFile, target: str, inputs_target: str) -> None:
    conn.execute("ATTACH DATABASE ? AS nerd_src", (_uri(store.path),))
    try:
        with _Transaction(conn):
            for table, first_wins in _copy_tables(store, schema.missing_tables(conn, "nerd_src")):
                into = inputs_target if first_wins else target
                conn.execute("INSERT %s INTO %s.%s SELECT * FROM nerd_src.%s" % (
                    "OR IGNORE" if first_wins else "", q(into), q(table), q(table)))
    finally:
        conn.execute("DETACH DATABASE nerd_src")


def _copy_rows(conn: sqlite3.Connection, store: StoreFile, target: str, inputs_target: str) -> None:
    """Copy through a separate connection: for a build of SQLite that may attach nothing."""
    source = sqlite3.connect(_uri(store.path), uri=True)
    try:
        source.execute("PRAGMA query_only = ON")
        with _Transaction(conn):
            _copy_cursor_rows(conn, source, store, target, inputs_target)
    finally:
        source.close()


def _copy_cursor_rows(conn: sqlite3.Connection, source: sqlite3.Connection, store: StoreFile, target: str,
                      inputs_target: str) -> None:
    for table, first_wins in _copy_tables(store, schema.missing_tables(source)):
        into = inputs_target if first_wins else target
        cursor = source.execute("SELECT * FROM %s" % q(table))
        width = len(cursor.description)
        sql = "INSERT %s INTO %s.%s VALUES (%s)" % (
            "OR IGNORE" if first_wins else "", q(into), q(table), ", ".join("?" * width))
        while True:
            rows = cursor.fetchmany(5000)
            if not rows:
                break
            conn.executemany(sql, rows)


def _merge_all(conn: ProjectReader, files: Sequence[StoreFile], limit: int) -> Tuple[Layout, List[str]]:
    # Results from saved stores keep their own schema, so each row still says where it came from.
    has_saved = any(f.role == "saved" for f in files)
    targets = ["main"] + (["saved"] if has_saved else [])
    if has_saved:
        if limit < 1:
            raise StoreError("This SQLite allows no attached databases, which reading saved results needs.",
                             hint="Read the experiment without its saved results, or use a SQLite build "
                                  "with SQLITE_MAX_ATTACHED of at least 1.")
        conn.execute("ATTACH DATABASE ':memory:' AS saved")
    with _Transaction(conn):
        for target in targets:
            _create_store_tables(conn, target)
    copy = _copy_attached if limit > len(targets) - 1 else _copy_rows
    names = []
    for store in files:
        target = "saved" if store.role == "saved" else "main"
        try:
            copy(conn, store, target, "main")
        except sqlite3.IntegrityError as exc:
            raise StoreError("%s repeats a result already read from another file (%s)." % (store.path, exc),
                             hint="Run nerd.read.check.check_references on the experiment to find the duplicate.") \
                from exc
        names.append(target)
    with _Transaction(conn):
        dictionary.write(conn)
    results = [Arm("main", "results")] + ([Arm("saved", "saved")] if has_saved else [])
    return Layout(inputs=("main",), results=tuple(results), tasks=("main",)), names


def _create_store_tables(conn: sqlite3.Connection, target: str) -> None:
    if target == "main":
        schema.create_tables(conn)
        return
    for name, _, sql in schema.TABLES:
        conn.execute(re.sub(r"CREATE TABLE\s+(\w+)", r"CREATE TABLE %s.\1" % q(target), sql, count=1))


# ---------------------------------------------------------------------------
# Opening
# ---------------------------------------------------------------------------

def open_reader(
    files: Iterable[StoreFile],
    *,
    project_root: Optional[PathLike] = None,
    skipped: Iterable[SkippedFile] = (),
    attach_limit: Optional[int] = None,
    merge_dir: Optional[PathLike] = None,
) -> ProjectReader:
    """A :class:`ProjectReader` over ``files`` (inputs, results and saved stores).

    ``attach_limit`` lowers SQLite's ATTACH limit for this connection (tests
    use it to force the merged path); ``merge_dir`` puts the merged
    database, when one is needed, in a file there instead of in memory.
    """
    files = _ordered(list(files))
    _check_files(files)
    merge_path: Optional[Path] = None
    probe = sqlite3.connect(":memory:")
    try:
        limit = probe.getlimit(sqlite3.SQLITE_LIMIT_ATTACHED)
        if attach_limit is not None:
            probe.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, max(0, int(attach_limit)))
            limit = probe.getlimit(sqlite3.SQLITE_LIMIT_ATTACHED)
    finally:
        probe.close()
    mode = ATTACHED if len(files) <= limit else MERGED

    target = ":memory:"
    if mode == MERGED and merge_dir is not None:
        handle, name = tempfile.mkstemp(prefix="nerd-read-", suffix=".sqlite", dir=str(merge_dir))
        os.close(handle)
        merge_path = Path(name)
        target = name
    conn = sqlite3.connect(target, uri=True, check_same_thread=False, factory=ProjectReader)
    try:
        conn.merge_path = merge_path
        # Autocommit: the merge brackets its own transactions, between ATTACHes.
        conn.isolation_level = None
        conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, limit)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = %d" % BUSY_TIMEOUT_MS)
        conn.execute("PRAGMA temp_store = MEMORY")
        if mode == ATTACHED:
            layout, names = _attach_all(conn, files)
        else:
            # The merged copy is thrown away on close: nothing to journal or sync.
            conn.execute("PRAGMA journal_mode = OFF")
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute("PRAGMA foreign_keys = OFF")
            layout, names = _merge_all(conn, files, limit)
        conn.execute("CREATE TEMP TABLE nerd_files (schema_name TEXT, role TEXT, owner TEXT, path TEXT, "
                      "experiment_id TEXT)")
        conn.executemany("INSERT INTO temp.nerd_files VALUES (?, ?, ?, ?, ?)",
                         [(n, f.role, f.owner, str(f.path), f.project_uuid) for f, n in zip(files, names)])
        build_views(conn, layout)
        # Views first: query_only refuses CREATE TEMP VIEW too.
        conn.execute("PRAGMA query_only = ON")
    except BaseException:
        conn.close()
        raise
    conn.project_root = Path(project_root).resolve() if project_root is not None else None
    conn.files = tuple(files)
    conn.skipped = tuple(skipped)
    conn.mode = mode
    conn.attach_limit = limit
    conn.layout = layout
    return conn


def open_project_reader(
    project_root: PathLike,
    *,
    owners: Optional[Iterable[str]] = None,
    attach_limit: Optional[int] = None,
    merge_dir: Optional[PathLike] = None,
) -> ProjectReader:
    """A read-only connection over the project's inputs store and every person's results.

    ``owners`` (NetIDs or people IDs) reads only those people's results
    files. Files a reader skips (sync copies, other projects' files) are in
    ``reader.skipped`` with a reason. Use it as a context manager, or call
    ``close()``; nothing is written to the project either way.
    """
    found = project_files(project_root, owners=owners)
    return open_reader(found.files, project_root=found.root, skipped=found.skipped,
                       attach_limit=attach_limit, merge_dir=merge_dir)


def describe_files(conn: ProjectReader) -> List[Dict[str, Optional[str]]]:
    """The files a reader reads, with the schema each is in."""
    return [dict(row) for row in conn.execute(
        "SELECT schema_name, role, owner, path, experiment_id FROM temp.nerd_files ORDER BY rowid")]


__all__ = ["ProjectReader", "open_reader", "open_project_reader", "describe_files", "ATTACHED", "MERGED",
           "DEFAULT_ATTACH_LIMIT"]
