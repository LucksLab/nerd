"""Numbered schema migrations tracked with ``PRAGMA user_version``.

Each migration is a ``(version, description, apply)`` entry. ``apply`` receives
a connection that is already inside a write transaction; it must not commit.
Migrations run in order, and the runner sets ``user_version`` after each one.

Rules for adding a migration:

* Append a new module ``vNNNN_<name>.py`` and add it to ``MIGRATIONS``.
* Never edit an applied migration or the frozen version-1 DDL in
  ``v0001_schema.py``; express every table or column change as a new step,
  and mirror it in the live DDL in ``nerd/db/schema.py``.
* Views, the best-fit triggers and the dictionary tables are derived objects.
  ``nerd.db.api.init_schema`` rebuilds them from code when the code changes,
  so editing a view, ``nerd/db/best_fit.py`` or ``nerd/db/dictionary.py``
  needs no migration.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Callable, List, Tuple

from . import v0001_baseline, v0002_metadata, v0003_best_fit


@dataclass(frozen=True)
class Migration:
    version: int
    description: str
    apply: Callable[[sqlite3.Connection], None]


MIGRATIONS: Tuple[Migration, ...] = (
    Migration(1, v0001_baseline.DESCRIPTION, v0001_baseline.apply),
    Migration(2, v0002_metadata.DESCRIPTION, v0002_metadata.apply),
    Migration(3, v0003_best_fit.DESCRIPTION, v0003_best_fit.apply),
)

LATEST_VERSION: int = MIGRATIONS[-1].version


class SchemaVersionError(RuntimeError):
    """Raised when a database is newer than this installation understands."""


def schema_version(conn: sqlite3.Connection) -> int:
    """Return the database's ``PRAGMA user_version``."""
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def has_user_tables(conn: sqlite3.Connection) -> bool:
    """True when the database already holds at least one table."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' LIMIT 1"
    ).fetchone()
    return row is not None


def pending_migrations(current: int) -> List[Migration]:
    """Return the migrations that a database at ``current`` still needs."""
    if current > LATEST_VERSION:
        raise SchemaVersionError(
            "Database schema version %s is newer than this nerd supports (%s). "
            "Upgrade nerd before opening this database." % (current, LATEST_VERSION)
        )
    return [m for m in MIGRATIONS if m.version > current]


def apply_migrations(conn: sqlite3.Connection, migrations: List[Migration]) -> None:
    """Apply ``migrations`` in order inside the caller's open transaction."""
    for migration in migrations:
        migration.apply(conn)
        conn.execute("PRAGMA user_version = %d" % int(migration.version))
