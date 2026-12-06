"""Staged drops and the review history, in a person's results file (B3b).

* ``staged_exclusions``: a sample (a time point) or one point (sample, site,
  valtype) that the owner wants left out of the next fit of a reaction group.
  A refit turns them into the timecourse ``exclude`` and ``outliers`` of a new
  version. While the refit runs, its rows carry its ``task_id``
  (:func:`claim_staged`); when its result is usable they are deleted
  (:func:`clear_claimed`), and otherwise they wait for the next refit again
  (:func:`release_staged`).
* ``events``: what a person did to their results (accept, unaccept, reject,
  stage_drop, unstage_drop, refit, save). The table is append-only: triggers
  refuse UPDATE and DELETE.

Both tables live in the results role, so a person writes only their own rows;
:func:`delete_staged` also checks the owner, so a mistaken call names the
person who staged the drop.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, List, Mapping, Optional

from nerd import ids
from nerd.errors import NotOwnerError
from nerd.store import schema
from nerd.store.connect import transaction
from nerd.store.errors import StoreError

STAGED_KINDS = ("sample", "point")

_STAGED_COLUMNS = "id, owner, group_id, kind, sample_id, site, valtype, reason, created_at, task_id"
_EVENT_COLUMNS = "id, owner, at, kind, subject_kind, subject_id, result_id, detail_json"


def _staged_row(row) -> Dict[str, Any]:
    keys = _STAGED_COLUMNS.split(", ")
    return dict(zip(keys, row))


def _event_row(row) -> Dict[str, Any]:
    keys = _EVENT_COLUMNS.split(", ")
    out = dict(zip(keys, row))
    try:
        out["detail"] = json.loads(out.pop("detail_json") or "{}")
    except ValueError:
        out["detail"] = {}
    return out


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def add_event(
    conn: sqlite3.Connection,
    *,
    owner: str,
    kind: str,
    subject_kind: Optional[str] = None,
    subject_id: Optional[str] = None,
    result_id: Optional[str] = None,
    detail: Optional[Mapping[str, Any]] = None,
) -> str:
    """Append one history event; joins the caller's transaction. Returns its ID."""
    if kind not in schema.EVENT_KINDS:
        raise StoreError("Unknown event kind %r; use one of: %s." % (kind, ", ".join(schema.EVENT_KINDS)))
    event_id = ids.new_id("event")
    text = json.dumps(dict(detail or {}), sort_keys=True, ensure_ascii=False, allow_nan=False)
    with transaction(conn):
        conn.execute(
            "INSERT INTO events (id, owner, at, kind, subject_kind, subject_id, result_id, detail_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (event_id, schema.person_id(owner), schema.utc_now(), kind, subject_kind, subject_id,
             result_id, text),
        )
    return event_id


def list_events(conn: sqlite3.Connection, *, table: str = "events") -> List[Dict[str, Any]]:
    """Every event in ``table`` (a store table or a reader's view), newest first."""
    rows = conn.execute("SELECT %s FROM %s ORDER BY at DESC, id DESC" % (_EVENT_COLUMNS, table)).fetchall()
    return [_event_row(row) for row in rows]


# ---------------------------------------------------------------------------
# Staged drops
# ---------------------------------------------------------------------------

def _check_staged(kind: str, site: Optional[int], valtype: Optional[str]) -> None:
    if kind not in STAGED_KINDS:
        raise StoreError("A staged drop is a sample or a point; got %r." % (kind,))
    if kind == "point" and (site is None or not valtype):
        raise StoreError("A staged point needs a site and a valtype.")
    if kind == "sample" and (site is not None or valtype):
        raise StoreError("A staged sample drops the whole time point, so it takes no site or valtype.")


def find_staged(
    conn: sqlite3.Connection, *, owner: str, group_id: str, kind: str, sample_id: str,
    site: Optional[int] = None, valtype: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """The owner's staged row that drops the same thing, or None."""
    row = conn.execute(
        "SELECT %s FROM staged_exclusions WHERE owner = ? AND group_id = ? AND kind = ? AND sample_id = ? "
        "AND site IS ? AND valtype IS ?" % _STAGED_COLUMNS,
        (schema.person_id(owner), group_id, kind, sample_id, site, valtype),
    ).fetchone()
    return _staged_row(row) if row else None


def add_staged(
    conn: sqlite3.Connection,
    *,
    owner: str,
    group_id: str,
    kind: str,
    sample_id: str,
    site: Optional[int] = None,
    valtype: Optional[str] = None,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Stage one drop and return its row, with ``created`` False when the same drop was already staged.

    Joins the caller's transaction.
    """
    _check_staged(kind, site, valtype)
    if not ids.is_id(group_id, "reaction_group"):
        raise StoreError("%r is not a reaction group ID (expected grp_...)." % (group_id,))
    if not ids.is_id(sample_id, "sample"):
        raise StoreError("%r is not a sample ID (expected smp_...)." % (sample_id,))
    owner_id = schema.person_id(owner)
    with transaction(conn):
        existing = find_staged(conn, owner=owner_id, group_id=group_id, kind=kind, sample_id=sample_id,
                               site=site, valtype=valtype)
        if existing is not None:
            existing["created"] = False
            return existing
        staged_id = ids.new_id("staged_exclusion")
        conn.execute(
            "INSERT INTO staged_exclusions (id, owner, group_id, kind, sample_id, site, valtype, reason, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (staged_id, owner_id, group_id, kind, sample_id, site, valtype, reason, schema.utc_now()),
        )
    row = get_staged(conn, staged_id)
    assert row is not None
    row["created"] = True
    return row


def get_staged(conn: sqlite3.Connection, staged_id: str) -> Optional[Dict[str, Any]]:
    row = conn.execute("SELECT %s FROM staged_exclusions WHERE id = ?" % _STAGED_COLUMNS,
                       (staged_id,)).fetchone()
    return _staged_row(row) if row else None


def list_staged(
    conn: sqlite3.Connection,
    *,
    owner: Optional[str] = None,
    group_id: Optional[str] = None,
    waiting: Optional[bool] = None,
    task_id: Optional[str] = None,
    table: str = "staged_exclusions",
) -> List[Dict[str, Any]]:
    """Staged rows, oldest first, optionally for one owner or group.

    ``waiting`` True keeps the rows no refit is using, False the rows one is;
    ``task_id`` keeps the rows that refit is using.
    """
    where, params = [], []
    if owner is not None:
        where.append("owner = ?")
        params.append(schema.person_id(owner))
    if group_id is not None:
        where.append("group_id = ?")
        params.append(group_id)
    if waiting is not None:
        where.append("task_id IS NULL" if waiting else "task_id IS NOT NULL")
    if task_id is not None:
        where.append("task_id = ?")
        params.append(task_id)
    sql = "SELECT %s FROM %s" % (_STAGED_COLUMNS, table)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY created_at, id"
    return [_staged_row(row) for row in conn.execute(sql, params)]


def delete_staged(conn: sqlite3.Connection, staged_id: str, *, by: str) -> Dict[str, Any]:
    """Remove one staged row, only by its owner; return the removed row. Joins the caller's transaction."""
    who = schema.person_id(by)
    with transaction(conn):
        row = get_staged(conn, staged_id)
        if row is None:
            raise StoreError("No staged drop %s in this results file." % staged_id)
        if row["owner"] != who:
            raise NotOwnerError("Only %s can unstage %s, not %s." % (row["owner"], staged_id, who))
        if row["task_id"]:
            raise StoreError("Refit %s is using staged drop %s; it can be unstaged when that refit ends."
                             % (row["task_id"], staged_id))
        conn.execute("DELETE FROM staged_exclusions WHERE id = ?", (staged_id,))
    return row


def clear_staged(conn: sqlite3.Connection, staged_ids: List[str], *, by: str) -> int:
    """Remove the owner's staged rows with these IDs (after a refit used them); return how many."""
    who = schema.person_id(by)
    removed = 0
    with transaction(conn):
        for staged_id in staged_ids:
            cursor = conn.execute("DELETE FROM staged_exclusions WHERE id = ? AND owner = ?", (staged_id, who))
            removed += cursor.rowcount
    return removed


def claim_staged(conn: sqlite3.Connection, staged_ids: List[str], task_id: str, *, by: str) -> List[str]:
    """Mark the owner's waiting rows with these IDs as used by refit ``task_id``; return the IDs marked."""
    who = schema.person_id(by)
    claimed = []
    with transaction(conn):
        for staged_id in staged_ids:
            cursor = conn.execute("UPDATE staged_exclusions SET task_id = ? WHERE id = ? AND owner = ? "
                                  "AND task_id IS NULL", (task_id, staged_id, who))
            if cursor.rowcount:
                claimed.append(staged_id)
    return claimed


def release_staged(conn: sqlite3.Connection, task_id: str, *, by: str) -> int:
    """The refit ``task_id`` made nothing usable: its rows wait for the next refit again. Returns how many."""
    with transaction(conn):
        cursor = conn.execute("UPDATE staged_exclusions SET task_id = NULL WHERE task_id = ? AND owner = ?",
                              (task_id, schema.person_id(by)))
    return cursor.rowcount


def clear_claimed(conn: sqlite3.Connection, task_id: str, *, by: str) -> List[str]:
    """The refit ``task_id`` made a usable result: delete the rows it used. Returns their IDs."""
    who = schema.person_id(by)
    with transaction(conn):
        gone = [str(row[0]) for row in conn.execute(
            "SELECT id FROM staged_exclusions WHERE task_id = ? AND owner = ? ORDER BY created_at, id",
            (task_id, who))]
        conn.execute("DELETE FROM staged_exclusions WHERE task_id = ? AND owner = ?", (task_id, who))
    return gone


__all__ = [
    "STAGED_KINDS", "add_event", "list_events", "add_staged", "find_staged", "get_staged", "list_staged",
    "delete_staged", "clear_staged", "claim_staged", "release_staged", "clear_claimed",
]
