"""Open nerd stores, which live in folders that Dropbox syncs.

Rules for a synced folder:

* ``journal_mode=DELETE``, never WAL. WAL keeps recent writes in ``-wal`` and
  ``-shm`` side files, and Dropbox can upload the main file without them; a
  rollback journal exists only during a write and leaves one self-contained
  file behind.
* A new store is built under a temporary name and renamed into place, so
  Dropbox never uploads a half-built file.
* Readers open with ``mode=ro`` and ``query_only``; they never write.
* One writer per file. SQLite locks do not cross computers, so writers also
  hold a :class:`nerd.store.lease.WriterLease`.

nerd 0.3 does not read or migrate 0.2 project databases. A file is
recognized as a store by its ``application_id`` before it is opened, so a
0.2 database is refused without being opened for writing.

``nerd_meta`` keys: ``role``, ``schema_version``, ``nerd_version``,
``experiment_id``, ``owner`` (a people.id), ``created_at``,
``derived_fingerprint`` (dictionary and role guards in code, so an unchanged
store is not rewritten), and for saved stores ``sealed`` and ``sealed_at``.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Union

from nerd.store import dictionary, roles, schema
from nerd.store.errors import LegacyDatabaseError, RoleError, StoreError, legacy_database_error

BUSY_TIMEOUT_MS = 5000
_SQLITE_MAGIC = b"SQLite format 3\x00"

# Tables only the 0.2 layout has.
LEGACY_TABLES = (
    "meta_constructs", "meta_buffers", "sequencing_samples", "probe_reactions",
    "probe_fmod_runs", "probe_tc_fit_runs", "tempgrad_fit_runs", "nmr_fit_runs",
)

PathLike = Union[str, os.PathLike]


def nerd_version() -> str:
    from nerd import __version__

    return str(__version__)


def derived_fingerprint(role: str) -> str:
    """Hash of the code-defined parts of a store: dictionaries and role guards."""
    digest = hashlib.sha256(dictionary.fingerprint().encode("utf-8"))
    for name, sql in roles.guard_triggers(role):
        digest.update(name.encode("utf-8"))
        digest.update(sql.encode("utf-8"))
    return digest.hexdigest()


def read_meta(conn: sqlite3.Connection) -> Dict[str, Optional[str]]:
    """``nerd_meta`` as a dict; empty when the table does not exist."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'nerd_meta'"
    ).fetchone()
    if not exists:
        return {}
    return {str(row[0]): row[1] for row in conn.execute("SELECT key, value FROM nerd_meta")}


def _header(path: Path) -> bytes:
    try:
        with path.open("rb") as handle:
            return handle.read(100)
    except FileNotFoundError:
        return b""


def _application_id(header: bytes) -> Optional[int]:
    if len(header) < 72 or not header.startswith(_SQLITE_MAGIC):
        return None
    return int.from_bytes(header[68:72], "big")


def _connect(path: Path, read_only: bool) -> sqlite3.Connection:
    if read_only:
        conn = sqlite3.connect("%s?mode=ro" % path.resolve().as_uri(), uri=True, check_same_thread=False)
    else:
        conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = %d" % BUSY_TIMEOUT_MS)
    conn.execute("PRAGMA foreign_keys = ON")
    if read_only:
        conn.execute("PRAGMA query_only = ON")
    else:
        conn.execute("PRAGMA journal_mode = DELETE")
    return conn


def _refuse_foreign_file(path: Path, header: bytes) -> None:
    """Explain why a file without the store application_id is not a store."""
    if not header.startswith(_SQLITE_MAGIC):
        raise StoreError("%s is not a nerd store (not an SQLite database); check the path." % path)
    try:
        # immutable=1: a 0.2 database is in WAL mode, and even a mode=ro open
        # would leave -wal and -shm files beside it for Dropbox to sync.
        conn = sqlite3.connect("%s?mode=ro&immutable=1" % path.resolve().as_uri(), uri=True)
        try:
            tables = {str(row[0]) for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'")}
            meta = read_meta(conn)
        finally:
            conn.close()
    except sqlite3.Error:
        tables, meta = set(), {}
    if _legacy_tables(tables, meta):
        raise legacy_database_error(path)
    raise StoreError("%s is an SQLite file but not a nerd store; check the path." % path)


def _legacy_tables(tables: set, meta: Dict[str, Any]) -> bool:
    return bool(tables & set(LEGACY_TABLES)) or ("nerd_meta" in tables and not meta.get("role"))


def is_legacy_database(path: PathLike) -> bool:
    """True when ``path`` is a nerd 0.2 database (read without leaving -wal or -shm files)."""
    path = Path(path)
    try:
        with path.open("rb") as handle:
            if not handle.read(16).startswith(_SQLITE_MAGIC):
                return False
        conn = sqlite3.connect("%s?mode=ro&immutable=1" % path.resolve().as_uri(), uri=True)
        try:
            tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            meta = read_meta(conn) if "nerd_meta" in tables else {}
        finally:
            conn.close()
    except (OSError, sqlite3.Error):
        return False
    return _legacy_tables(tables, meta)


def refuse_legacy_project(root: PathLike, database: Optional[PathLike] = None) -> None:
    """Raise :class:`LegacyDatabaseError` for a 0.2 project: a 0.2 database and no inputs store.

    ``database`` is the experiment's ``[paths].database`` (default ``.nerd/nerd.sqlite``).
    """
    root = Path(root)
    if (root / ".nerd" / "inputs.sqlite").exists():
        return
    for candidate in dict.fromkeys([Path(database) if database else None, root / ".nerd" / "nerd.sqlite"]):
        if candidate is not None and candidate.is_file() and is_legacy_database(candidate):
            raise legacy_database_error(candidate)


def _upsert_meta(conn: sqlite3.Connection, key: str, value: Optional[str]) -> None:
    conn.execute(
        "INSERT INTO nerd_meta (key, value, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        (key, value, schema.utc_now()),
    )


def _create(path: Path, role: str, owner: Optional[str], project_uuid: Optional[str]) -> None:
    if not owner or not project_uuid:
        raise StoreError("Creating %s %s store needs an owner and an experiment ID." % (roles.article(role), role))
    owner_id = schema.person_id(owner)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(".%s.%d.creating" % (path.name, os.getpid()))
    temp.unlink(missing_ok=True)
    conn = sqlite3.connect(str(temp))
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA application_id = %d" % schema.APPLICATION_ID)
        conn.execute("PRAGMA user_version = %d" % schema.SCHEMA_VERSION)
        conn.execute("BEGIN IMMEDIATE")
        schema.create_tables(conn)
        dictionary.write(conn)
        values = {
            "role": role,
            "schema_version": str(schema.SCHEMA_VERSION),
            "nerd_version": nerd_version(),
            "experiment_id": str(project_uuid),
            "owner": owner_id,
            "created_at": schema.utc_now(),
            "derived_fingerprint": derived_fingerprint(role),
        }
        if role == "saved":
            values["sealed"] = "0"
        for key, value in values.items():
            _upsert_meta(conn, key, value)
        roles.install_guards(conn, role)
        conn.commit()
    except BaseException:
        conn.close()
        temp.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(temp, path)


def _refresh_derived(conn: sqlite3.Connection, role: str, meta: Dict[str, Optional[str]]) -> None:
    """Rewrite the dictionaries and role guards when the code that defines them changed.

    Tables added to schema version 1 since the store was made (0.3.0 is not
    released yet) are created first, empty, so the guards and payload
    queries find them.
    """
    fingerprint = derived_fingerprint(role)
    current = (
        meta.get("derived_fingerprint") == fingerprint
        and meta.get("nerd_version") == nerd_version()
        and roles.guards_installed(conn, role)
        and not schema.missing_tables(conn)
    )
    if current:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        schema.create_missing_tables(conn)
        dictionary.write(conn)
        roles.install_guards(conn, role)
        _upsert_meta(conn, "nerd_version", nerd_version())
        _upsert_meta(conn, "derived_fingerprint", fingerprint)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _verify(
    conn: sqlite3.Connection,
    path: Path,
    role: str,
    owner: Optional[str],
    project_uuid: Optional[str],
    read_only: bool,
) -> None:
    meta = read_meta(conn)
    stored_role = meta.get("role")
    if not stored_role:
        raise StoreError("%s has no role in nerd_meta, so it is damaged; restore it from Dropbox's "
                         "file history." % path)
    if stored_role != role:
        raise RoleError("%s is %s %s store, not %s %s store; open it as %s." % (
            path, roles.article(stored_role), stored_role, roles.article(role), role, stored_role))
    version = int(meta.get("schema_version") or 0)
    if version > schema.SCHEMA_VERSION:
        raise StoreError("%s uses store schema %d, newer than this nerd (%d); upgrade nerd." % (
            path, version, schema.SCHEMA_VERSION))
    if version < schema.SCHEMA_VERSION:
        raise StoreError("%s uses store schema %d, which this nerd (%d) cannot read; re-create it." % (
            path, version, schema.SCHEMA_VERSION))
    if project_uuid is not None and meta.get("experiment_id") != str(project_uuid):
        raise StoreError("%s belongs to experiment %s, not %s; check that it is in the right experiment folder."
                         % (path, meta.get("experiment_id"), project_uuid))
    if read_only:
        return
    if owner is not None and schema.person_id(owner) != meta.get("owner"):
        raise RoleError("%s belongs to %s, so %s cannot write it; open it read-only." % (
            path, meta.get("owner"), schema.person_id(owner)))
    if role == "saved" and roles.is_sealed(conn):
        raise RoleError("%s is sealed and is never written again; open it read-only." % path)
    _refresh_derived(conn, role, meta)


def open_store(
    path: PathLike,
    role: str,
    *,
    create: bool = False,
    owner: Optional[str] = None,
    project_uuid: Optional[str] = None,
    read_only: bool = False,
) -> sqlite3.Connection:
    """Open the store at ``path`` and check it has ``role``.

    Args:
        path: The store file.
        role: ``inputs``, ``results`` or ``saved``.
        create: Create the store when the file is missing (or empty).
            ``owner`` and ``project_uuid`` (the experiment ID) are required then.
        owner: NetID or people.id. Recorded when creating; when writing an
            existing store it must match the recorded owner.
        project_uuid: The experiment ID (``exp_...``), recorded as
            ``experiment_id`` when creating; otherwise, when given, it must
            match the recorded one.
        read_only: Open with ``mode=ro``; nothing is written, not even the
            dictionary refresh.

    Raises:
        LegacyDatabaseError: the file is a nerd 0.2 database.
        RoleError: the file has another role, belongs to someone else, or is
            a sealed saved store opened for writing.
        StoreError: anything else that makes the file unusable.
    """
    roles.check_role(role)
    path = Path(path)
    if create and read_only:
        raise StoreError("Cannot create %s read-only; drop read_only or create." % path)
    header = _header(path)
    if not header:
        if not create:
            raise StoreError("No nerd store at %s; check the path, or create the experiment first." % path)
        _create(path, role, owner, project_uuid)
        header = _header(path)
    if _application_id(header) != schema.APPLICATION_ID:
        _refuse_foreign_file(path, header)
    conn = _connect(path, read_only)
    try:
        _verify(conn, path, role, owner, project_uuid, read_only)
    except BaseException:
        conn.close()
        raise
    return conn


def store_role(conn: sqlite3.Connection) -> Optional[str]:
    return read_meta(conn).get("role")


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """One short write transaction (``BEGIN IMMEDIATE``), or join the caller's.

    ``with conn:`` alone does not begin a transaction in Python's sqlite3, so
    a result header and its payload written under it would commit separately.
    Write them under this instead::

        with transaction(conn):
            result_id, version, cached = new_result(conn, ...)
            conn.executemany("INSERT INTO mut_count_values ...", rows)
    """
    if conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


__all__ = [
    "open_store", "read_meta", "store_role", "transaction", "derived_fingerprint",
    "LEGACY_TABLES", "BUSY_TIMEOUT_MS", "is_legacy_database", "refuse_legacy_project",
]
