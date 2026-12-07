"""Shared parts of the steps: what a step selects, and how a result is recorded.

Every step has two halves:

* **select** reads the inputs store and the results files (all read-only),
  resolves the subjects and the results each one uses, and returns one
  :class:`Unit` per result it would make, carrying the engine-ready input;
* **record** writes one result per unit through :func:`record`: header,
  uses, payload, QC rows and finally the status, in one transaction under
  the writer lease.

Versions and cache hits are :func:`nerd.store.results.new_result`'s: the
same settings and uses give the existing result back (``cached``), and
``force`` makes a new version anyway. Select already marks a unit whose
result would be a cache hit (:attr:`Unit.existing`), so a caller can skip
running the engine for it.

A task may :func:`claim` its units before running (pending headers, so a
second launch is a cache hit instead of a duplicate). :func:`record` with
the same ``task_id`` then fills the claimed result instead of making
another version.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from nerd import ids, qc
from nerd.errors import SelectionError
from nerd.specs.base import suggest
from nerd.store import results as R
from nerd.store import schema
from nerd.store.dictionary import param_units
from nerd.steps.stores import Found, Workspace


# ---------------------------------------------------------------------------
# What select returns
# ---------------------------------------------------------------------------

@dataclass
class Unit:
    """One result a step would record.

    ``settings`` and ``uses`` are exactly what :func:`record` hashes, so two
    units with equal settings and uses record the same result. ``data`` is
    the step's engine-ready input. ``existing`` is your identical result
    when there is one (recording would be a cache hit unless forced).
    """

    step: str
    subject_kind: str
    subject_id: str
    label: str
    settings: Dict[str, Any]
    uses: Tuple[R.Use, ...]
    data: Any = None
    existing: Optional[R.Result] = None
    notes: List[str] = field(default_factory=list)

    def uses_with_role(self, role: str) -> List[R.Use]:
        return [use for use in self.uses if use.role == role]


@dataclass(frozen=True)
class Recorded:
    """What :func:`record` wrote (or found)."""

    result_id: str
    version: int
    cached: bool
    status: str
    message: Optional[str] = None


def mark_existing(ws: Workspace, unit: Unit) -> Unit:
    """Set ``unit.existing`` to your identical result, if any."""
    unit.existing = ws.results.identical(
        ws.owner, unit.step, unit.subject_kind, unit.subject_id, unit.settings, unit.uses)
    return unit


# ---------------------------------------------------------------------------
# Reading inputs
# ---------------------------------------------------------------------------

def _listing(values: Iterable[str], limit: int = 8) -> str:
    items = sorted({str(v) for v in values})
    shown = ", ".join(items[:limit])
    return shown + (", ..." if len(items) > limit else "") if items else "none"


def resolve_groups(inputs: sqlite3.Connection, refs: Iterable[str], *,
                   varies: Optional[str] = None) -> List[sqlite3.Row]:
    """Reaction groups by label or ``grp_`` ID, in the order given (duplicates dropped)."""
    found: Dict[str, sqlite3.Row] = {}
    for ref in refs:
        text = str(ref).strip()
        column = "id" if ids.is_id(text, "reaction_group") else "label"
        row = inputs.execute("SELECT * FROM reaction_groups WHERE %s = ?" % column, (text,)).fetchone()
        if row is None:
            labels = [r[0] for r in inputs.execute("SELECT label FROM reaction_groups")]
            raise SelectionError("No reaction group %r in the inputs.%s" % (text, suggest(text, labels)),
                                 hint="Known groups: %s." % _listing(labels))
        if varies is not None and row["varies"] != varies:
            raise SelectionError(
                "Reaction group %s varies %s, not %s." % (row["label"], row["varies"], varies),
                hint="Choose groups that vary %s." % varies)
        found.setdefault(str(row["id"]), row)
    return list(found.values())


def resolve_samples(inputs: sqlite3.Connection, refs: Iterable[str]) -> List[sqlite3.Row]:
    """Samples by name or ``smp_`` ID, in the order given (duplicates dropped)."""
    found: Dict[str, sqlite3.Row] = {}
    for ref in refs:
        text = str(ref).strip()
        if ids.is_id(text, "sample"):
            rows = inputs.execute("SELECT * FROM samples WHERE id = ?", (text,)).fetchall()
        else:
            rows = inputs.execute("SELECT * FROM samples WHERE sample_name = ? ORDER BY id", (text,)).fetchall()
        if not rows:
            names = [r[0] for r in inputs.execute("SELECT sample_name FROM samples")]
            raise SelectionError("No sample %r in the inputs.%s" % (text, suggest(text, names)),
                                 hint="Use a sample name or smp_ ID from 'nerd samples list'.")
        if len(rows) > 1:
            raise SelectionError(
                "Sample name %r matches %d samples (in different sequencing runs)." % (text, len(rows)),
                hint="Use one of their IDs instead: %s." % ", ".join(str(r["id"]) for r in rows))
        found.setdefault(str(rows[0]["id"]), rows[0])
    return list(found.values())


def group_samples(inputs: sqlite3.Connection, group_id: str) -> List[sqlite3.Row]:
    """A group's member samples, ordered by reaction time, then ID."""
    return inputs.execute(
        "SELECT s.* FROM reaction_group_members m JOIN samples s ON s.id = m.sample_id "
        "WHERE m.group_id = ? ORDER BY s.reaction_time_s, s.id",
        (group_id,),
    ).fetchall()


def nucleotides(inputs: sqlite3.Connection, construct_id: str) -> List[Dict[str, Any]]:
    """A construct's nucleotides in sequence order: site, base, base_region."""
    rows = inputs.execute(
        "SELECT site, base, base_region FROM nucleotides WHERE construct_id = ? ORDER BY site",
        (construct_id,),
    ).fetchall()
    return [{"site": int(r["site"]), "base": str(r["base"]), "base_region": str(r["base_region"])}
            for r in rows]


def sample_additives(inputs: sqlite3.Connection, sample_id: str) -> Tuple[Tuple[str, float, str], ...]:
    """(additive_id, concentration, unit) of a sample, sorted by additive."""
    return tuple(
        (str(r[0]), float(r[1]), str(r[2]))
        for r in inputs.execute(
            "SELECT additive_id, concentration, unit FROM sample_additives WHERE sample_id = ? "
            "ORDER BY additive_id", (sample_id,))
    )


def members_by_ref(members: Sequence[sqlite3.Row], refs: Iterable[str], *, what: str,
                   where: str) -> Dict[str, sqlite3.Row]:
    """Members named by sample name or ID; every name must be a member."""
    by_id = {str(row["id"]): row for row in members}
    by_name: Dict[str, List[sqlite3.Row]] = {}
    for row in members:
        by_name.setdefault(str(row["sample_name"]), []).append(row)
    chosen: Dict[str, sqlite3.Row] = {}
    for ref in refs:
        text = str(ref).strip()
        if text in by_id:
            chosen[text] = by_id[text]
            continue
        rows = by_name.get(text) or []
        if len(rows) == 1:
            chosen[str(rows[0]["id"])] = rows[0]
            continue
        if len(rows) > 1:
            raise SelectionError("%s names sample %r, which matches %d samples in %s." % (
                what, text, len(rows), where), hint="Use the sample's smp_ ID instead.")
        raise SelectionError("%s names sample %r, which is not in %s.%s" % (
            what, text, where, suggest(text, by_name)),
            hint="Its samples are: %s." % _listing(by_name))
    return chosen


# ---------------------------------------------------------------------------
# Choosing the results a step uses
# ---------------------------------------------------------------------------

def choose_result(
    ws: Workspace,
    step: str,
    subject_kind: str,
    subject_id: str,
    *,
    label: str,
    override: Optional[str] = None,
    owner: Optional[str] = None,
    hint: str,
) -> Found:
    """The result of ``step`` a downstream step uses for one subject.

    ``override`` names a result ID; it must be a usable result of ``step``
    on this subject. Otherwise the most recent usable result from anyone
    (or from ``owner``) across every results file.
    """
    if override:
        found = ws.results.get(str(override).strip())
        if found is None:
            raise SelectionError("Result %s (chosen for %s) is not in any results file of this experiment."
                                 % (override, label), hint="Check the ID with 'nerd results list'.")
        result = found.result
        if (result.step, result.subject_kind, result.subject_id) != (step, subject_kind, subject_id):
            raise SelectionError("Result %s is a %s result on %s %s, not a %s result on %s." % (
                result.id, result.step, result.subject_kind, result.subject_id, step, label),
                hint="Choose a %s result of %s." % (step, label))
        if result.status not in schema.USABLE_STATUSES:
            raise SelectionError("Result %s (chosen for %s) is %s, so it cannot be used." % (
                result.id, label, result.status), hint="Choose a completed result, or re-run it.")
        return found
    found = ws.results.latest(step, subject_kind, subject_id, owner=owner)
    if found is None:
        raise SelectionError("%s has no completed %s result%s." % (
            label, step, " by %s" % schema.person_id(owner) if owner else ""), hint=hint)
    return found


def normalize_overrides(value: Optional[Mapping[str, str]]) -> Dict[str, str]:
    return {str(k).strip(): str(v).strip() for k, v in (value or {}).items() if str(v).strip()}


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def entries_from_mapping(data: Optional[Mapping[str, Any]], *, prefix: str = "") -> List[Dict[str, Any]]:
    """Tall parameter entries, as the 0.2 tasks wrote them.

    Finite numbers are numeric; mappings and lists are JSON text; anything
    else (including NaN) is text; None is left out.
    """
    entries: List[Dict[str, Any]] = []
    for key, value in (data or {}).items():
        if value is None:
            continue
        name = "%s%s" % (prefix, key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            entries.append({"param_name": name, "param_numeric": float(value)})
        elif isinstance(value, (dict, list, tuple)):
            entries.append({"param_name": name, "param_text": json.dumps(value, sort_keys=True)})
        else:
            entries.append({"param_name": name, "param_text": str(value)})
    return entries


def insert_params(conn: sqlite3.Connection, table: str, result_id: str, fit_index: int,
                  entries: Iterable[Mapping[str, Any]], domain: Optional[str]) -> None:
    """Write tall parameter rows; a repeated name keeps the last value, as in 0.2.

    Units come from the entry, else from the parameter dictionary of ``domain``.
    """
    rows = []
    for entry in entries:
        name = entry.get("param_name")
        if not name:
            continue
        units = entry.get("units")
        if units is None:
            units = param_units(domain, str(name))
        rows.append((result_id, fit_index, str(name), entry.get("param_numeric"),
                     entry.get("param_text"), units))
    conn.executemany(
        "INSERT INTO %s (result_id, fit_index, param_name, param_numeric, param_text, units) "
        "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(result_id, fit_index, param_name) DO UPDATE SET "
        "param_numeric = excluded.param_numeric, param_text = excluded.param_text, "
        "units = excluded.units" % table,
        rows,
    )


def write_qc(conn: sqlite3.Connection, result_id: str, checks: Sequence[Any]) -> None:
    """One ``result_qc`` row per evaluated check.

    The key is (check, item); a check repeated for one item gets ``#2``,
    ``#3``, ... appended to its item rather than overwriting the first.
    """
    seen: Dict[Tuple[str, str], int] = {}
    rows = []
    for check in checks:
        item = str(check.item or "")
        count = seen.get((check.name, item), 0) + 1
        seen[(check.name, item)] = count
        if count > 1:
            item = "%s #%d" % (item, count)
        observed = check.observed
        numeric: Optional[float] = None
        text: Optional[str] = None
        if isinstance(observed, bool):
            numeric = float(observed)
        elif isinstance(observed, (int, float)):
            numeric = float(observed) if math.isfinite(float(observed)) else None
        elif observed is not None:
            text = observed if isinstance(observed, str) else json.dumps(observed, sort_keys=True)
        threshold = check.threshold or {}
        rows.append((result_id, check.name, item, check.status, numeric, text, check.comparator,
                     threshold.get("warn"), threshold.get("fail"), check.message))
    conn.executemany(
        "INSERT INTO result_qc (result_id, check_name, item, status, observed_numeric, observed_text, "
        "comparator, warn, fail, message) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def _clear_payload(conn: sqlite3.Connection, result_id: str) -> None:
    for table in schema.PAYLOAD_TABLES:
        conn.execute("DELETE FROM %s WHERE result_id = ?" % table, (result_id,))


def _header(conn: sqlite3.Connection, owner: str, unit: Unit, task_id: Optional[str],
            force: bool) -> Tuple[str, int, bool]:
    """(result_id, version, cached): this task's own claim first, else new_result's answer."""
    if task_id is not None:
        row = conn.execute(
            "SELECT id, version FROM results WHERE owner = ? AND step = ? AND subject_kind = ? "
            "AND subject_id = ? AND settings_hash = ? AND uses_hash = ? AND task_id = ? "
            "AND status IN ('pending', 'running') ORDER BY version DESC LIMIT 1",
            (owner, unit.step, unit.subject_kind, unit.subject_id, R.settings_hash(unit.settings),
             R.uses_hash(unit.uses), task_id),
        ).fetchone()
        if row is not None:
            return str(row[0]), int(row[1]), False
    return R.new_result(
        conn, step=unit.step, subject_kind=unit.subject_kind, subject_id=unit.subject_id,
        owner=owner, settings=unit.settings, uses=unit.uses, task_id=task_id, force=force,
    )


def claim(ws: Workspace, units: Iterable[Unit], *, task_id: Optional[str] = None,
          force: bool = False) -> List[Recorded]:
    """Record pending headers for units before their engine runs.

    A unit whose result already exists is a cache hit (``cached=True``,
    whatever its status). Pass the same ``task_id`` to :func:`record` so it
    fills these results instead of versioning them again.
    """
    claimed = []
    for unit in units:
        with ws.writer.write() as conn:
            result_id, version, cached = _header(conn, ws.owner, unit, task_id, force)
            row = conn.execute("SELECT status, message FROM results WHERE id = ?", (result_id,)).fetchone()
        claimed.append(Recorded(result_id, version, cached, str(row[0]), row[1]))
    return claimed


def record(
    ws: Workspace,
    unit: Unit,
    *,
    workflow: str,
    payload: Optional[Callable[[sqlite3.Connection, str], None]] = None,
    observations: Sequence[Mapping[str, Any]] = (),
    thresholds: Optional[Mapping[str, Mapping[str, float]]] = None,
    failure: Optional[str] = None,
    message: Optional[str] = None,
    task_id: Optional[str] = None,
    force: bool = False,
) -> Recorded:
    """Write one result in one transaction, holding the writer lease only meanwhile.

    Order: header and uses (``new_result``), payload, QC rows, then the
    status. ``failure`` records a failed result with that message and no
    payload (a later identical run retries it in place). Otherwise the
    observations are evaluated against ``thresholds`` for ``workflow``'s QC
    catalog, and the status is ``completed``, ``completed_with_warnings``
    or ``failed_qc``. A cache hit writes nothing and returns the existing
    result.
    """
    with ws.writer.write() as conn:
        result_id, version, cached = _header(conn, ws.owner, unit, task_id, force)
        if cached:
            row = conn.execute("SELECT status, message FROM results WHERE id = ?", (result_id,)).fetchone()
            return Recorded(result_id, version, True, str(row[0]), row[1])
        _clear_payload(conn, result_id)
        if failure is not None:
            R.set_status(conn, result_id, "failed", failure)
            return Recorded(result_id, version, False, "failed", failure)
        if payload is not None:
            payload(conn, result_id)
        checks = qc.evaluate(workflow, list(observations), thresholds or {})
        write_qc(conn, result_id, checks)
        status = qc.combine_status("completed", checks)
        R.set_status(conn, result_id, status, message)
    return Recorded(result_id, version, False, status, message)


def threshold_param(thresholds: Optional[Mapping[str, Mapping[str, float]]], check: str,
                    key: str) -> Optional[float]:
    """A check parameter such as ``r2_floor_fraction.floor``, or None."""
    value = ((thresholds or {}).get(check) or {}).get(key)
    return float(value) if value is not None else None


def fmt_number(value: float) -> str:
    """A number as nerd writes it in keys and roles: up to 6 significant digits."""
    text = format(float(value), ".6g")
    return "0" if text == "-0" else text


def point_role(temperature_c: float) -> str:
    """The ``result_uses.role`` of a tempgrad point: ``point:37 C``."""
    return "point:%s C" % fmt_number(temperature_c)


__all__ = [
    "Unit", "Recorded", "mark_existing", "resolve_groups", "resolve_samples", "group_samples",
    "nucleotides", "sample_additives", "members_by_ref", "choose_result", "normalize_overrides",
    "entries_from_mapping", "insert_params", "write_qc", "claim", "record", "threshold_param",
    "fmt_number", "point_role",
]
