"""Probe results read through the canonical views.

Every reader of probe time-course rates (``nerd export``, the web UI) goes
through :func:`site_rates`, which reads ``v_probe_site_rates`` (the stored
best fit per site) and completes the few values the view leaves to Python.
"""

from __future__ import annotations

import math
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence

from nerd.db import best_fit
from nerd.db.migrations import LATEST_VERSION, schema_version
from nerd.db.views import probe_site_fits_sql

# core_tasks.state values that count as a finished task when recovering fits
# that predate task provenance.
COMPLETED_TASK_STATES = ("completed", "completed_with_warnings")

ROUND_COLUMNS = ["best_fit_kind", "best_round", "reached_constrained", "round_note"]


class QueryError(ValueError):
    """A query could not be answered from this database."""


def require_current_schema(conn: sqlite3.Connection) -> None:
    """Refuse a database whose schema predates the views this module reads."""
    version = schema_version(conn)
    if version < LATEST_VERSION:
        raise QueryError(
            "Database schema version %s is older than this nerd's (%s); "
            "run `nerd db migrate` first." % (version, LATEST_VERSION)
        )


def _finite(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _exp(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    try:
        return _finite(math.exp(value))
    except OverflowError:
        return None


def _log(value: Optional[float]) -> Optional[float]:
    return math.log(value) if value is not None and value > 0 else None


def complete_rates(row: Dict[str, Any]) -> Dict[str, Any]:
    """Fill values the view cannot compute without SQL math functions.

    Linear and log forms are derived from each other where only one is
    stored, and legacy (pre-0.2) rows get ln_kobs_err = hypot(ln_kappa_err,
    ln_kdeg_err). Non-finite numbers become None.
    """
    out = dict(row)
    numeric = (
        "kobs_per_s", "kobs_err_per_s", "ln_kobs", "ln_kobs_err",
        "kdeg_per_s", "kdeg_err_per_s", "ln_kdeg", "ln_kdeg_err",
        "kappa", "kappa_err", "ln_kappa", "ln_kappa_err", "fmod0", "ln_fmod0", "r2", "chisq",
    )
    for key in numeric:
        if key in out:
            out[key] = _finite(out[key])

    def fill(linear: str, log_name: str) -> None:
        if out.get(linear) is None:
            out[linear] = _exp(out.get(log_name))
        if out.get(log_name) is None:
            out[log_name] = _log(out.get(linear))

    fill("kdeg_per_s", "ln_kdeg")
    fill("kappa", "ln_kappa")
    fill("fmod0", "ln_fmod0")
    legacy = out.get("rate_parameterization") == "legacy_kappa_as_kobs"
    if legacy:
        if out.get("kobs_per_s") is None and out["kappa"] is not None and out["kdeg_per_s"] is not None:
            out["kobs_per_s"] = _finite(out["kappa"] * out["kdeg_per_s"])
        if out.get("ln_kobs_err") is None and out.get("ln_kappa_err") is not None:
            out["ln_kobs_err"] = math.hypot(out["ln_kappa_err"], out.get("ln_kdeg_err") or 0.0)
    fill("kobs_per_s", "ln_kobs")

    def error(linear_err: str, value: str, log_err: str) -> None:
        if out.get(linear_err) is None and out.get(value) is not None and out.get(log_err) is not None:
            out[linear_err] = abs(out[value] * out[log_err])

    error("kobs_err_per_s", "kobs_per_s", "ln_kobs_err")
    error("kdeg_err_per_s", "kdeg_per_s", "ln_kdeg_err")
    error("kappa_err", "kappa", "ln_kappa_err")
    return out


def _placeholders(values: Sequence[Any]) -> str:
    return ",".join("?" for _ in values)


def site_rates(
    conn: sqlite3.Connection,
    *,
    rg_ids: Optional[Sequence[int]] = None,
    nt_ids: Optional[Sequence[int]] = None,
    valtypes: Optional[Sequence[Optional[str]]] = None,
) -> List[Dict[str, Any]]:
    """Best fit per site from ``v_probe_site_rates``, optionally filtered.

    A ``None`` in ``valtypes`` matches runs stored without a valtype.
    """
    require_current_schema(conn)
    clauses: List[str] = []
    params: List[Any] = []
    if rg_ids is not None:
        clauses.append("rg_id IN (%s)" % _placeholders(rg_ids))
        params.extend(int(value) for value in rg_ids)
    if nt_ids is not None:
        clauses.append("nt_id IN (%s)" % _placeholders(nt_ids))
        params.extend(int(value) for value in nt_ids)
    if valtypes is not None:
        named = [value for value in valtypes if value is not None]
        parts = []
        if named:
            parts.append("valtype IN (%s)" % _placeholders(named))
            params.extend(named)
        if any(value is None for value in valtypes):
            parts.append("valtype IS NULL")
        clauses.append("(%s)" % (" OR ".join(parts) or "0"))
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        "SELECT * FROM v_probe_site_rates%s ORDER BY rg_id, site, valtype, fit_run_id" % where,
        tuple(params),
    ).fetchall()
    return [complete_rates(dict(row)) for row in rows]


def _task_site_rates(conn: sqlite3.Connection, clauses: List[str], params: List[Any]) -> List[Dict[str, Any]]:
    """Best fit per site among one task's runs, ranked by the stored-flag rule."""
    ranked = """
        r.id IN (
            SELECT id FROM (
                SELECT c.id, ROW_NUMBER() OVER (
                    PARTITION BY c.rg_id, c.nt_id, c.valtype ORDER BY {order}
                ) AS position
                FROM probe_tc_fit_runs c
                WHERE c.nt_id IS NOT NULL AND {finite} AND {clauses}
            ) WHERE position = 1
        )
    """.format(
        order=best_fit.order_sql("c"),
        finite=best_fit.finite_kobs_sql("c"),
        clauses=" AND ".join(clauses),
    )
    rows = conn.execute(
        "SELECT * FROM (%s) ORDER BY rg_id, site, valtype, fit_run_id" % probe_site_fits_sql(ranked),
        tuple(params),
    ).fetchall()
    return [complete_rates(dict(row)) for row in rows]


def _task_clauses(conn: sqlite3.Connection, task_id: int) -> tuple[List[str], List[Any]]:
    task = conn.execute(
        "SELECT task_name, scope_kind, scope_id FROM core_tasks WHERE id = ?", (int(task_id),)
    ).fetchone()
    if task is None:
        raise QueryError(f"Task {task_id} does not exist.")
    if task["task_name"] != "probe_timecourse":
        raise QueryError(f"Task {task_id} is {task['task_name']}, not probe_timecourse.")
    linked = conn.execute(
        "SELECT 1 FROM probe_tc_fit_runs WHERE task_id = ? LIMIT 1", (int(task_id),)
    ).fetchone()
    if linked is not None:
        return ["c.task_id = ?"], [int(task_id)]

    # Fits written before task provenance was introduced have a NULL task_id.
    # Recover them only when task scope makes the ownership unambiguous;
    # otherwise direct the caller to an rg-id export.
    member_rows = conn.execute(
        "SELECT member_id FROM core_task_scope_members "
        "WHERE task_id = ? AND member_kind = 'rg' AND member_id IS NOT NULL",
        (int(task_id),),
    ).fetchall()
    legacy_rg_ids = {int(row["member_id"]) for row in member_rows}
    if not legacy_rg_ids and task["scope_kind"] == "rg" and task["scope_id"] is not None:
        legacy_rg_ids.add(int(task["scope_id"]))
    if not legacy_rg_ids:
        raise QueryError(f"Task {task_id} has no linked fits or recorded reaction-group scope.")

    rg_list = sorted(legacy_rg_ids)
    placeholders = _placeholders(rg_list)
    states = _placeholders(COMPLETED_TASK_STATES)
    competing = conn.execute(
        """
        SELECT DISTINCT t.id
        FROM core_tasks t
        LEFT JOIN core_task_scope_members sm
          ON sm.task_id = t.id AND sm.member_kind = 'rg'
        WHERE t.id <> ? AND t.task_name = 'probe_timecourse'
          AND t.state IN (%s)
          AND NOT EXISTS (
              SELECT 1 FROM probe_tc_fit_runs linked WHERE linked.task_id = t.id
          )
          AND (
              sm.member_id IN (%s)
              OR (t.scope_kind = 'rg' AND t.scope_id IN (%s))
          )
        """ % (states, placeholders, placeholders),
        (int(task_id), *COMPLETED_TASK_STATES, *rg_list, *rg_list),
    ).fetchall()
    if competing:
        ids = ", ".join(str(row["id"]) for row in competing)
        raise QueryError(
            f"Task {task_id} predates fit provenance and overlaps legacy "
            f"probe_timecourse task(s) {ids}; export with --rg-id instead."
        )
    return ["c.task_id IS NULL", "c.rg_id IN (%s)" % placeholders], rg_list


PROBE_TIMECOURSE_COLUMNS = [
    "site",
    "base",
    "construct",
    "temp",
    "rep",
    "buffer",
    "kappa",
    "kappa_err",
    "kobs",
    "kobs_err",
    "kdeg",
    "kdeg_err",
    "r2",
    "chisq",
] + ROUND_COLUMNS


def _export_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "site": row["site"],
        "base": row["base"],
        "construct": row["construct"],
        "temp": row["temperature_c"],
        "rep": row["replicate"],
        "buffer": row["buffer"],
        "kappa": row["kappa"],
        "kappa_err": row["kappa_err"],
        "kobs": row["kobs_per_s"],
        "kobs_err": row["kobs_err_per_s"],
        "kdeg": row["kdeg_per_s"],
        "kdeg_err": row["kdeg_err_per_s"],
        "r2": row["r2"],
        "chisq": row["chisq"],
        "best_fit_kind": row["best_fit_kind"],
        "best_round": row["best_round"],
        "reached_constrained": row["reached_constrained"],
        "round_note": row["round_note"],
    }


def probe_timecourse_rows(
    conn: sqlite3.Connection,
    *,
    task_id: Optional[int] = None,
    rg_ids: Optional[Sequence[int]] = None,
    all_results: bool = False,
) -> List[Dict[str, Any]]:
    """Best per-site probe-timecourse fits in the ``nerd export`` shape.

    ``--rg-id`` and ``--all`` read the stored best fit (``is_best``). A
    ``--task-id`` export applies the same rule to that task's runs only, so it
    still returns the task's own fits after a newer task has run.
    """
    selected_rg_ids = sorted({int(value) for value in (rg_ids or [])})
    if sum((task_id is not None, bool(selected_rg_ids), bool(all_results))) != 1:
        raise QueryError("Choose exactly one selector: --task-id, --rg-id, or --all.")
    require_current_schema(conn)

    if task_id is not None:
        clauses, params = _task_clauses(conn, int(task_id))
        selector = f"task {task_id}"
    elif selected_rg_ids:
        clauses = ["c.rg_id IN (%s)" % _placeholders(selected_rg_ids)]
        params = list(selected_rg_ids)
        selector = "reaction group(s) " + ", ".join(str(value) for value in selected_rg_ids)
    else:
        clauses, params = ["1"], []
        selector = "the project"

    exists = conn.execute(
        "SELECT 1 FROM probe_tc_fit_runs c WHERE c.nt_id IS NOT NULL AND %s LIMIT 1"
        % " AND ".join(clauses),
        tuple(params),
    ).fetchone()
    if exists is None:
        raise QueryError(f"No persisted probe_timecourse fits found for {selector}.")

    if task_id is not None:
        rows = _task_site_rates(conn, clauses, params)
    else:
        rows = site_rates(conn, rg_ids=selected_rg_ids or None)
    if not rows:
        raise QueryError("No successful probe_timecourse site fits matched the selection.")
    return [_export_row(row) for row in rows]


MUT_COUNT_COLUMNS = [
    "sample",
    "site",
    "base",
    "valtype",
    "mutation_rate",
    "read_depth",
]


def mut_count_rows(
    conn: sqlite3.Connection,
    *,
    samples: Optional[Sequence[str]] = None,
    all_samples: bool = False,
) -> List[Dict[str, Any]]:
    """Mutation rates from the latest ingested run of each sample (``v_probe_modrates``)."""
    selected = [str(value) for value in (samples or []) if str(value).strip()]
    if bool(selected) == bool(all_samples):
        raise QueryError("Choose either one or more sample names or --all.")
    require_current_schema(conn)
    where = ""
    if selected:
        where = "WHERE sample_name IN (%s)" % _placeholders(selected)
    rows = conn.execute(
        "SELECT sample_name AS sample, site, base, valtype, fmod AS mutation_rate, read_depth "
        "FROM v_probe_modrates %s ORDER BY sample_name, site, valtype" % where,
        tuple(selected),
    ).fetchall()
    if selected:
        found = {str(row["sample"]) for row in rows}
        missing = sorted(set(selected) - found)
        if missing:
            raise QueryError("No mut_count results found for sample(s): %s." % ", ".join(missing))
    if not rows:
        raise QueryError("No persisted mut_count results found.")
    return [dict(row) for row in rows]


def prefer_valtype(rows: Iterable[Dict[str, Any]], valtype: str) -> List[Dict[str, Any]]:
    """One row per (rg_id, nt_id): the ``valtype`` fit, else one stored without a valtype."""
    chosen: Dict[tuple, Dict[str, Any]] = {}
    for row in rows:
        key = (row["rg_id"], row["nt_id"])
        current = chosen.get(key)
        if current is None or (current["valtype"] != valtype and row["valtype"] == valtype):
            chosen[key] = row
    return list(chosen.values())
