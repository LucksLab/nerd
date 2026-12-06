"""Which tables each store role may write, enforced by triggers.

* ``inputs`` (``.nerd/inputs.sqlite``, the experiment owner's): registry copies,
  inputs and the owner's ``create`` tasks. Result tables stay empty.
* ``results`` (``.nerd/results/<netid>.sqlite``, one person's): that person's
  results, their payload, picks and tasks. Registry and input tables stay
  empty; results point at inputs by ID.
* ``saved`` (``<lab>/saved/<netid>/<result_id>.sqlite``): one saved result
  plus what it uses. Every table is writable while ``nerd lab save`` builds
  the file; :func:`seal` then makes every table read-only for good.

Every role may write the ``meta`` tables (``nerd_meta`` and the
dictionaries) until a saved store is sealed.

The guards are BEFORE triggers that ``RAISE(ABORT, ...)``, which sqlite3
reports as :class:`sqlite3.IntegrityError` with the message below. They
catch mistakes; anyone can drop a trigger, so they are not access control.
"""

from __future__ import annotations

import sqlite3
from typing import Dict, FrozenSet, List, Tuple

from nerd.store import schema
from nerd.store.errors import RoleError, StoreError

GUARD_PREFIX = "nerd_guard_"
SEAL_PREFIX = "nerd_seal_"
_OPERATIONS = ("INSERT", "UPDATE", "DELETE")

WRITABLE: Dict[str, FrozenSet[str]] = {
    "inputs": frozenset(schema.tables_in(schema.META, schema.REGISTRY, schema.INPUTS, schema.TASKS)),
    "results": frozenset(schema.tables_in(schema.META, schema.RESULTS, schema.TASKS)),
    "saved": frozenset(schema.TABLE_NAMES),
}

# Why a table is read-only in a role; the trigger message names both.
_WHY: Dict[Tuple[str, str], str] = {
    ("inputs", schema.RESULTS): (
        "results belong in each person's .nerd/results/<netid>.sqlite"
    ),
    ("results", schema.REGISTRY): (
        "registry copies belong in the experiment owner's .nerd/inputs.sqlite"
    ),
    ("results", schema.INPUTS): (
        "inputs belong in the experiment owner's .nerd/inputs.sqlite"
    ),
}


def check_role(role: str) -> str:
    if role not in schema.ROLES:
        raise RoleError("Unknown store role %r; use one of: %s." % (role, ", ".join(schema.ROLES)))
    return role


def writable_tables(role: str) -> FrozenSet[str]:
    """Tables a store of ``role`` may write (before sealing, for ``saved``)."""
    return WRITABLE[check_role(role)]


def read_only_tables(role: str) -> Tuple[str, ...]:
    allowed = writable_tables(role)
    return tuple(name for name in schema.TABLE_NAMES if name not in allowed)


def _sql_text(text: str) -> str:
    return "'%s'" % text.replace("'", "''")


def article(role: str) -> str:
    """'a' or 'an' before a role name."""
    return "an" if role[0] in "aeiou" else "a"


def _trigger(prefix: str, table: str, operation: str, message: str) -> Tuple[str, str]:
    name = "%s%s_%s" % (prefix, table, operation.lower())
    sql = "CREATE TRIGGER %s BEFORE %s ON %s BEGIN SELECT RAISE(ABORT, %s); END" % (
        name, operation, table, _sql_text(message),
    )
    return name, sql


def guard_triggers(role: str) -> List[Tuple[str, str]]:
    """(name, CREATE TRIGGER) for every write the role does not allow."""
    triggers = []
    for table in read_only_tables(role):
        why = _WHY[(role, schema.TABLE_GROUPS[table])]
        message = "nerd: %s cannot be written in %s %s store; %s." % (table, article(role), role, why)
        for operation in _OPERATIONS:
            triggers.append(_trigger(GUARD_PREFIX, table, operation, message))
    return triggers


def seal_triggers() -> List[Tuple[str, str]]:
    """(name, CREATE TRIGGER) that make every table of a saved store read-only."""
    triggers = []
    for table in schema.TABLE_NAMES:
        message = ("nerd: %s cannot be written in a saved store; it is sealed and saved results are "
                   "never edited. Save a new version from your results file instead." % table)
        for operation in _OPERATIONS:
            triggers.append(_trigger(SEAL_PREFIX, table, operation, message))
    return triggers


def _existing_triggers(conn: sqlite3.Connection, prefix: str) -> List[str]:
    return [
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE ? ESCAPE '\\'",
            (prefix.replace("_", "\\_") + "%",),
        )
    ]


def install_guards(conn: sqlite3.Connection, role: str) -> None:
    """Replace the role guards inside the caller's transaction."""
    for name in _existing_triggers(conn, GUARD_PREFIX):
        conn.execute("DROP TRIGGER %s" % name)
    for _, sql in guard_triggers(role):
        conn.execute(sql)


def guards_installed(conn: sqlite3.Connection, role: str) -> bool:
    expected = {name for name, _ in guard_triggers(role)}
    return expected == set(_existing_triggers(conn, GUARD_PREFIX))


def is_sealed(conn: sqlite3.Connection) -> bool:
    row = conn.execute("SELECT value FROM nerd_meta WHERE key = 'sealed'").fetchone()
    return row is not None and str(row[0]) == "1"


def seal(conn: sqlite3.Connection) -> None:
    """Make a saved store read-only: set ``sealed`` and add a refusing trigger on every table.

    Sealing is the last write, so an open transaction is committed first.
    Foreign keys are then checked, so a sealed file is never missing a row
    it refers to. Sealing an already sealed store does nothing.
    """
    row = conn.execute("SELECT value FROM nerd_meta WHERE key = 'role'").fetchone()
    role = None if row is None else str(row[0])
    if role != "saved":
        raise RoleError("Only a saved store can be sealed; this one is %s %s store."
                        % (article(role or "unknown"), role or "unknown"))
    if is_sealed(conn):
        return
    if conn.in_transaction:
        conn.commit()
    problems = conn.execute("PRAGMA foreign_key_check").fetchall()
    if problems:
        tables = sorted({str(p[0]) for p in problems})
        raise StoreError("Cannot seal: %d row(s) in %s refer to rows that are not in the file; "
                         "copy the missing rows before sealing." % (len(problems), ", ".join(tables)))
    conn.execute("BEGIN IMMEDIATE")
    try:
        now = schema.utc_now()
        for key, value in (("sealed", "1"), ("sealed_at", now)):
            conn.execute(
                "INSERT INTO nerd_meta (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (key, value, now),
            )
        for _, sql in seal_triggers():
            conn.execute(sql)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
