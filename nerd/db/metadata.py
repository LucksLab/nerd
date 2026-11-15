"""Database self-description: the ``nerd_meta`` table and derived objects.

``nerd_meta`` keys:

* ``schema_version``: the ``PRAGMA user_version`` reached, as text.
* ``nerd_version``: the nerd release that last initialized the database.
* ``db_uuid``: a random UUID written once, when the table is first filled.
* ``created_at``: UTC time the metadata was first written. For a database that
  predates versioning this is the upgrade time, not the original creation.
* ``project_id`` / ``project_name``: the ``[project] name`` of the
  ``.nerd/project.toml`` whose database this is. The project file has a single
  name, so both keys hold it.
* ``owner``: the project owner when the project file provides one, else NULL.
* ``derived_fingerprint``: hash of the views, best-fit triggers and
  dictionaries in code, so an unchanged database is not rewritten on every
  open.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from nerd.db import best_fit, dictionary
from nerd.db.schema import DROPPED_VIEWS, TRIGGER_DEFINITIONS, VIEW_DEFINITIONS
from nerd.db.views import VIEW_DICTIONARY
from nerd.utils.logging import get_logger

log = get_logger(__name__)

PROJECT_KEYS = ("project_id", "project_name", "owner")


def nerd_version() -> str:
    from nerd import __version__

    return str(__version__)


def derived_fingerprint() -> str:
    digest = hashlib.sha256(dictionary.fingerprint().encode("utf-8"))
    for name, sql in list(VIEW_DEFINITIONS) + list(TRIGGER_DEFINITIONS):
        digest.update(name.encode("utf-8"))
        digest.update(sql.encode("utf-8"))
    digest.update(json.dumps(list(DROPPED_VIEWS)).encode("utf-8"))
    digest.update(json.dumps(list(view_dictionary_rows()), ensure_ascii=False).encode("utf-8"))
    for part in best_fit.fingerprint_parts():
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def view_dictionary_rows():
    """``meta_dictionary`` rows for the view columns."""
    for view, columns in VIEW_DICTIONARY.items():
        for column, (meaning, units) in columns.items():
            yield view, column, meaning, units, None


def database_file(conn: sqlite3.Connection) -> Optional[Path]:
    """Path of the main database file, or None for an in-memory database."""
    for row in conn.execute("PRAGMA database_list"):
        if row[1] == "main":
            return Path(row[2]) if row[2] else None
    return None


def project_for_database(conn: sqlite3.Connection) -> Optional[Any]:
    """Return the ProjectConfig whose ``paths.database`` is this file, if any."""
    path = database_file(conn)
    if path is None:
        return None
    try:
        from nerd.project import discover_project

        project = discover_project(path.parent)
    except Exception as exc:  # noqa: BLE001 - metadata is best effort
        log.debug("No project metadata for %s: %s", path, exc)
        return None
    if project is None:
        return None
    try:
        if Path(project.database).resolve() != path.resolve():
            return None
    except OSError:
        return None
    return project


def project_values(project: Optional[Any]) -> Dict[str, Optional[str]]:
    name = getattr(project, "name", None)
    owner = getattr(project, "owner", None)
    return {
        "project_id": None if name is None else str(name),
        "project_name": None if name is None else str(name),
        "owner": None if owner in (None, "") else str(owner),
    }


def read_meta(conn: sqlite3.Connection) -> Dict[str, Optional[str]]:
    """Return ``nerd_meta`` as a dict, or an empty dict when the table is absent."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'nerd_meta'"
    ).fetchone()
    if not exists:
        return {}
    return {str(row[0]): row[1] for row in conn.execute("SELECT key, value FROM nerd_meta")}


def needs_refresh(conn: sqlite3.Connection, project: Optional[Any], schema_version: int) -> bool:
    meta = read_meta(conn)
    if not meta:
        return True
    expected = {
        "schema_version": str(schema_version),
        "nerd_version": nerd_version(),
        "derived_fingerprint": derived_fingerprint(),
    }
    if any(meta.get(key) != value for key, value in expected.items()):
        return True
    if not meta.get("db_uuid") or not meta.get("created_at"):
        return True
    if any(key not in meta for key in PROJECT_KEYS):
        return True
    if project is not None:
        return any(meta.get(k) != v for k, v in project_values(project).items())
    return False


def _upsert(conn: sqlite3.Connection, key: str, value: Optional[str]) -> None:
    conn.execute(
        "INSERT INTO nerd_meta (key, value, updated_at) VALUES (?, ?, datetime('now')) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        (key, value),
    )


def _insert_missing(conn: sqlite3.Connection, key: str, value: Optional[str]) -> None:
    conn.execute(
        "INSERT INTO nerd_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO NOTHING",
        (key, value),
    )


def refresh(conn: sqlite3.Connection, project: Optional[Any], schema_version: int) -> None:
    """Rewrite derived objects and ``nerd_meta`` inside the caller's transaction.

    Derived objects are the views (old names in ``DROPPED_VIEWS`` are removed),
    the best-fit triggers, the stored ``is_best`` flags (recomputed in case the
    rule changed) and the two dictionary tables.
    """
    for view_name in DROPPED_VIEWS:
        conn.execute("DROP VIEW IF EXISTS %s" % view_name)
    for view_name, view_sql in VIEW_DEFINITIONS:
        conn.execute("DROP VIEW IF EXISTS %s" % view_name)
        conn.execute(view_sql)
    for trigger_name, trigger_sql in TRIGGER_DEFINITIONS:
        conn.execute("DROP TRIGGER IF EXISTS %s" % trigger_name)
        conn.execute(trigger_sql)
    conn.execute(best_fit.recompute_sql())

    conn.execute("DELETE FROM meta_dictionary")
    conn.executemany(
        "INSERT INTO meta_dictionary (table_name, column_name, meaning, units, allowed_values) "
        "VALUES (?, ?, ?, ?, ?)",
        list(dictionary.table_rows()) + list(view_dictionary_rows()),
    )
    conn.execute("DELETE FROM meta_param_dictionary")
    conn.executemany(
        "INSERT INTO meta_param_dictionary (domain, param_name, meaning, units, log_base) "
        "VALUES (?, ?, ?, ?, ?)",
        list(dictionary.param_rows()),
    )

    _insert_missing(conn, "db_uuid", str(uuid.uuid4()))
    _insert_missing(conn, "created_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    _upsert(conn, "schema_version", str(schema_version))
    _upsert(conn, "nerd_version", nerd_version())
    _upsert(conn, "derived_fingerprint", derived_fingerprint())
    values = project_values(project)
    for key in PROJECT_KEYS:
        if project is not None:
            _upsert(conn, key, values[key])
        else:
            # Opened by path without a project: keep what an earlier open recorded.
            _insert_missing(conn, key, None)
