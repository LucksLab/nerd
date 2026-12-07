"""The result header shared by every step: versions, cache hits, uses and picks.

A result is the output of one step on one subject: mut_count on a sample,
timecourse on a reaction group, tempgrad on a temperature series, or
nmr_kinetic_fit on an NMR reaction. Its *lineage* is (owner, step,
subject_kind, subject_id).

Versions and the cache, decided by :func:`new_result`:

* Same lineage, same settings and same uses: a cache hit. The existing
  result is returned and no version is made. A result whose status is
  ``failed`` is the exception: it is reset and retried in place (same ID and
  version, payload cleared), because a failure is not an answer worth keeping.
* Different settings or different uses: version max + 1 within the lineage.
* ``force=True`` always makes a new version, for re-running a step whose
  settings did not change (for example after a tool upgrade). Earlier
  versions may already be saved to the lab, so they are never rewritten.

The settings hash is SHA-256 of canonical JSON (sorted keys, no whitespace);
the uses hash is SHA-256 of the sorted (kind, id, role) triples in the same
form. Uses that differ only in order hash the same.

``result_uses.role`` conventions: ``''`` for the subject itself, ``counts``
for the mut_count results a timecourse fits, ``point:<T> C`` for each
temperature point of a tempgrad series, ``excluded`` for a sample left out on
purpose. Other roles are allowed; they are part of the uses hash.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from nerd import ids
from nerd.store import schema
from nerd.store.connect import transaction
from nerd.store.errors import PickError, StoreError


@dataclass(frozen=True, order=True)
class Use:
    """One thing a result uses: an input or another result."""

    kind: str
    id: str
    role: str = ""


@dataclass(frozen=True)
class Result:
    id: str
    step: str
    subject_kind: str
    subject_id: str
    owner: str
    version: int
    settings: Dict[str, Any]
    settings_hash: str
    uses_hash: str
    task_id: Optional[str]
    status: str
    message: Optional[str]
    pick: Optional[str]
    picked_at: Optional[str]
    created_at: str
    uses: Tuple[Use, ...] = field(default_factory=tuple)

    @property
    def lineage(self) -> Tuple[str, str, str, str]:
        return (self.owner, self.step, self.subject_kind, self.subject_id)


UseLike = Union[Use, Mapping[str, Any], Sequence[str]]


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def canonical_json(value: Any) -> str:
    """JSON with sorted keys and no whitespace; NaN and infinity are refused."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise StoreError("Settings must be plain JSON (no NaN, infinity or objects): %s." % exc) from None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#: Top-level settings keys kept in settings_json but left out of settings_hash:
#: ``notes`` holds a person's words (why a refit dropped a point), which
#: describe a version without changing what was computed (D3).
UNHASHED_SETTINGS: Tuple[str, ...] = ("notes",)


def hashed_settings(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The settings ``settings_hash`` covers: all of them but :data:`UNHASHED_SETTINGS`."""
    return {key: value for key, value in dict(settings).items() if key not in UNHASHED_SETTINGS}


def settings_hash(settings: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of the settings, without :data:`UNHASHED_SETTINGS`."""
    return _sha256(canonical_json(hashed_settings(settings)))


def normalize_uses(uses: Iterable[UseLike]) -> List[Use]:
    """Uses as sorted :class:`Use` records, after checking each kind and ID."""
    normalized: List[Use] = []
    for item in uses or ():
        if isinstance(item, Use):
            use = item
        elif isinstance(item, Mapping):
            use = Use(str(item.get("kind") or ""), str(item.get("id") or ""), str(item.get("role") or ""))
        else:
            parts = list(item)
            if len(parts) not in (2, 3):
                raise StoreError("A use is (kind, id) or (kind, id, role); got %r." % (item,))
            use = Use(str(parts[0]), str(parts[1]), str(parts[2]) if len(parts) == 3 else "")
        if use.kind not in schema.USED_KINDS:
            raise StoreError("Unknown used kind %r; use one of: %s." % (use.kind, ", ".join(schema.USED_KINDS)))
        _check_reference(use.kind, use.id, "used")
        normalized.append(use)
    normalized.sort()
    seen = set()
    for use in normalized:
        if use in seen:
            raise StoreError("Uses list %s %s%s twice; list each use once." % (
                use.kind, use.id, " (%s)" % use.role if use.role else ""))
        seen.add(use)
    return normalized


def uses_hash(uses: Iterable[UseLike]) -> str:
    return _sha256(canonical_json([[u.kind, u.id, u.role] for u in normalize_uses(uses)]))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _check_reference(kind: str, value: str, what: str) -> None:
    expected = schema.REFERENCE_ID_KINDS.get(kind)
    if expected is None:
        if not str(value or "").strip():
            raise StoreError("A %s %s needs a non-empty ID." % (what, kind))
        return
    if not ids.is_id(value, expected):
        raise StoreError("%r is not a %s ID (expected %s_...)." % (value, kind, ids.PREFIXES[expected]))


def _check_subject(step: str, subject_kind: str, subject_id: str) -> None:
    if step not in schema.STEP_SUBJECTS:
        raise StoreError("Unknown step %r; use one of: %s." % (step, ", ".join(schema.STEPS)))
    allowed = schema.STEP_SUBJECTS[step]
    if subject_kind not in allowed:
        raise StoreError("A %s result covers a %s, not a %s." % (step, " or ".join(allowed), subject_kind))
    _check_reference(subject_kind, subject_id, "subject")


def _check_status(status: str) -> None:
    if status not in schema.RESULT_STATUSES:
        raise StoreError("Unknown result status %r; use one of: %s." % (status, ", ".join(schema.RESULT_STATUSES)))


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _clear_payload(conn: sqlite3.Connection, result_id: str) -> None:
    for table in schema.PAYLOAD_TABLES:
        conn.execute("DELETE FROM %s WHERE result_id = ?" % table, (result_id,))


def new_result(
    conn: sqlite3.Connection,
    *,
    step: str,
    subject_kind: str,
    subject_id: str,
    owner: str,
    settings: Mapping[str, Any],
    uses: Iterable[UseLike],
    task_id: Optional[str] = None,
    force: bool = False,
) -> Tuple[str, int, bool]:
    """Record a result header and its uses; return ``(result_id, version, cached)``.

    See the module docstring for the version and cache rules. A new or
    retried result has status ``pending``; the caller writes its payload and
    then calls :func:`set_status`. Under :func:`nerd.store.connect.transaction`
    this joins the caller's transaction, so header and payload commit together.
    """
    _check_subject(step, subject_kind, subject_id)
    owner_id = schema.person_id(owner)
    if task_id is not None and not ids.is_id(task_id, "task"):
        raise StoreError("%r is not a task ID (expected tsk_...)." % (task_id,))
    settings_text = canonical_json(dict(settings))
    s_hash = settings_hash(settings)
    use_rows = normalize_uses(uses)
    u_hash = _sha256(canonical_json([[u.kind, u.id, u.role] for u in use_rows]))
    lineage = (owner_id, step, subject_kind, subject_id)

    with transaction(conn):
        if not force:
            match = conn.execute(
                "SELECT id, version, status FROM results "
                "WHERE owner = ? AND step = ? AND subject_kind = ? AND subject_id = ? "
                "AND settings_hash = ? AND uses_hash = ? ORDER BY version DESC LIMIT 1",
                lineage + (s_hash, u_hash),
            ).fetchone()
            if match is not None:
                result_id, version = str(match[0]), int(match[1])
                if match[2] != "failed":
                    return result_id, version, True
                _clear_payload(conn, result_id)
                conn.execute(
                    "UPDATE results SET status = 'pending', message = NULL, task_id = ?, "
                    "pick = NULL, picked_at = NULL WHERE id = ?",
                    (task_id, result_id),
                )
                return result_id, version, False
        row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) FROM results "
            "WHERE owner = ? AND step = ? AND subject_kind = ? AND subject_id = ?",
            lineage,
        ).fetchone()
        version = int(row[0]) + 1
        result_id = ids.new_id("result")
        conn.execute(
            "INSERT INTO results (id, step, subject_kind, subject_id, owner, version, settings_json, "
            "settings_hash, uses_hash, task_id, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
            (result_id, step, subject_kind, subject_id, owner_id, version, settings_text,
             s_hash, u_hash, task_id, schema.utc_now()),
        )
        conn.executemany(
            "INSERT INTO result_uses (result_id, used_kind, used_id, role) VALUES (?, ?, ?, ?)",
            [(result_id, u.kind, u.id, u.role) for u in use_rows],
        )
    return result_id, version, False


def set_status(conn: sqlite3.Connection, result_id: str, status: str, message: Optional[str] = None) -> None:
    """Set a result's status (and message, cleared when None)."""
    _check_status(status)
    with transaction(conn):
        cursor = conn.execute(
            "UPDATE results SET status = ?, message = ? WHERE id = ?", (status, message, result_id))
        if cursor.rowcount == 0:
            raise StoreError("No result %s in this store." % result_id)


def set_pick(conn: sqlite3.Connection, result_id: str, pick: Optional[str], *, by: str) -> None:
    """Mark a result ``picked`` or ``rejected``, or clear the mark with None.

    Only the result's owner may do this; anyone else gets :class:`PickError`.
    """
    if pick is not None and pick not in schema.PICKS:
        raise StoreError("A pick is picked, rejected or None; got %r." % (pick,))
    who = schema.person_id(by)
    with transaction(conn):
        row = conn.execute("SELECT owner FROM results WHERE id = ?", (result_id,)).fetchone()
        if row is None:
            raise StoreError("No result %s in this store." % result_id)
        if str(row[0]) != who:
            raise PickError("Only %s can pick or reject %s, not %s; pick your own results instead."
                            % (row[0], result_id, who))
        conn.execute(
            "UPDATE results SET pick = ?, picked_at = ? WHERE id = ?",
            (pick, None if pick is None else schema.utc_now(), result_id),
        )


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

_COLUMNS = (
    "id, step, subject_kind, subject_id, owner, version, settings_json, settings_hash, uses_hash, "
    "task_id, status, message, pick, picked_at, created_at"
)


def _uses_for(conn: sqlite3.Connection, result_ids: Sequence[str]) -> Dict[str, Tuple[Use, ...]]:
    found: Dict[str, List[Use]] = {rid: [] for rid in result_ids}
    for start in range(0, len(result_ids), 500):
        chunk = list(result_ids[start:start + 500])
        rows = conn.execute(
            "SELECT result_id, used_kind, used_id, role FROM result_uses WHERE result_id IN (%s)"
            % ",".join("?" for _ in chunk),
            chunk,
        )
        for row in rows:
            found[str(row[0])].append(Use(str(row[1]), str(row[2]), str(row[3])))
    return {rid: tuple(sorted(uses)) for rid, uses in found.items()}


def _build(rows: Sequence[Any], conn: sqlite3.Connection) -> List[Result]:
    uses = _uses_for(conn, [str(row[0]) for row in rows])
    return [
        Result(
            id=str(row[0]), step=str(row[1]), subject_kind=str(row[2]), subject_id=str(row[3]),
            owner=str(row[4]), version=int(row[5]), settings=json.loads(row[6]),
            settings_hash=str(row[7]), uses_hash=str(row[8]), task_id=row[9], status=str(row[10]),
            message=row[11], pick=row[12], picked_at=row[13], created_at=str(row[14]),
            uses=uses[str(row[0])],
        )
        for row in rows
    ]


def get_result(conn: sqlite3.Connection, result_id: str) -> Optional[Result]:
    """The result with ``result_id`` and its uses, or None."""
    row = conn.execute("SELECT %s FROM results WHERE id = ?" % _COLUMNS, (result_id,)).fetchone()
    return _build([row], conn)[0] if row is not None else None


def _in(column: str, values: Union[str, Iterable[str]], where: List[str], params: List[Any]) -> None:
    items = [values] if isinstance(values, str) else list(values)
    where.append("%s IN (%s)" % (column, ",".join("?" for _ in items) or "NULL"))
    params.extend(items)


def list_results(
    conn: sqlite3.Connection,
    *,
    step: Optional[str] = None,
    subject_kind: Optional[str] = None,
    subject_id: Optional[str] = None,
    owner: Optional[str] = None,
    status: Union[None, str, Iterable[str]] = None,
    pick: Union[None, str, Iterable[str]] = None,
) -> List[Result]:
    """Results matching every filter given, ordered by step, subject, owner and version.

    ``status`` and ``pick`` take one value or several; ``pick="none"`` matches
    unmarked results.
    """
    where: List[str] = []
    params: List[Any] = []
    for column, value in (("step", step), ("subject_kind", subject_kind), ("subject_id", subject_id)):
        if value is not None:
            where.append("%s = ?" % column)
            params.append(value)
    if owner is not None:
        where.append("owner = ?")
        params.append(schema.person_id(owner))
    if status is not None:
        _in("status", status, where, params)
    if pick is not None:
        picks = [pick] if isinstance(pick, str) else list(pick)
        marked = [p for p in picks if p != "none"]
        clauses = []
        if marked:
            clauses.append("pick IN (%s)" % ",".join("?" for _ in marked))
            params.extend(marked)
        if "none" in picks:
            clauses.append("pick IS NULL")
        where.append("(%s)" % " OR ".join(clauses))
    sql = "SELECT %s FROM results" % _COLUMNS
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY step, subject_kind, subject_id, owner, version"
    return _build(conn.execute(sql, params).fetchall(), conn)


def latest(
    conn: sqlite3.Connection,
    step: str,
    subject_kind: str,
    subject_id: str,
    owner: Optional[str] = None,
    *,
    statuses: Optional[Iterable[str]] = schema.USABLE_STATUSES,
) -> Optional[Result]:
    """The most recent result of ``step`` on a subject, or None.

    With ``owner``, that person's highest version; without, the newest result
    by anyone. Only ``statuses`` count (by default completed results, with or
    without warnings); pass ``statuses=None`` to consider every result.
    """
    where = ["step = ?", "subject_kind = ?", "subject_id = ?"]
    params: List[Any] = [step, subject_kind, subject_id]
    if owner is not None:
        where.append("owner = ?")
        params.append(schema.person_id(owner))
    if statuses is not None:
        _in("status", statuses, where, params)
    # UUIDv7 IDs are random within a millisecond, so ties on created_at fall
    # back to insertion order within this file.
    order = "version DESC" if owner is not None else "created_at DESC, rowid DESC"
    row = conn.execute(
        "SELECT %s FROM results WHERE %s ORDER BY %s LIMIT 1" % (_COLUMNS, " AND ".join(where), order),
        params,
    ).fetchone()
    return _build([row], conn)[0] if row is not None else None


__all__ = [
    "Use", "Result", "canonical_json", "settings_hash", "uses_hash", "normalize_uses",
    "new_result", "set_status", "set_pick", "get_result", "list_results", "latest",
]
