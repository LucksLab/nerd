"""``nerd db schema`` and ``nerd db summary``.

Both read only, and both work on a database of any schema version: meaning
and units come from the dictionaries in code, and summary counts skip tables
or columns the database does not have yet.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Optional

from nerd.db import dictionary
from nerd.db.migrations import LATEST_VERSION, schema_version
from nerd.db.views import VIEW_DICTIONARY


def _quote(name: str) -> str:
    return '"%s"' % name.replace('"', '""')


def _objects(conn: sqlite3.Connection, kind: str) -> List[str]:
    return [
        str(row[0]) for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = ? AND name NOT LIKE 'sqlite_%' ORDER BY name",
            (kind,),
        )
    ]


def _columns(conn: sqlite3.Connection, name: str) -> List[Any]:
    return list(conn.execute("PRAGMA table_info(%s)" % _quote(name)))


def describe_schema(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Tables and views with column types, meaning and units, plus fit parameters."""

    def describe(name: str, docs: Dict[str, Any]) -> Dict[str, Any]:
        columns = []
        for row in _columns(conn, name):
            spec = docs.get(str(row[1]))
            columns.append({
                "name": str(row[1]),
                "type": str(row[2] or ""),
                "not_null": bool(row[3]),
                "primary_key": bool(row[5]),
                "meaning": spec[0] if spec else None,
                "units": spec[1] if spec else None,
            })
        return {"name": name, "columns": columns}

    tables = [describe(name, dictionary.TABLE_DICTIONARY.get(name, {})) for name in _objects(conn, "table")]
    views = [describe(name, VIEW_DICTIONARY.get(name, {})) for name in _objects(conn, "view")]
    params = {
        domain: [
            {"name": name, "meaning": meaning, "units": units, "log_base": log_base}
            for name, (meaning, units, log_base) in entries.items()
        ]
        for domain, entries in dictionary.PARAM_DICTIONARY.items()
    }
    return {
        "schema_version": schema_version(conn),
        "latest_schema_version": LATEST_VERSION,
        "tables": tables,
        "views": views,
        "fit_params": params,
    }


def _count(conn: sqlite3.Connection, tables: set, sql: str, *needed: str) -> Optional[int]:
    if not set(needed) <= tables:
        return None
    return int(conn.execute(sql).fetchone()[0])


def _grouped(conn: sqlite3.Connection, tables: set, sql: str, *needed: str) -> Dict[str, int]:
    if not set(needed) <= tables:
        return {}
    return {str(row[0]): int(row[1]) for row in conn.execute(sql)}


def summarize(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Counts per domain, fits per kind, best fits per round and the latest task."""
    tables = set(_objects(conn, "table"))
    fit_columns = {str(row[1]) for row in _columns(conn, "probe_tc_fit_runs")} if "probe_tc_fit_runs" in tables else set()

    latest = None
    if "core_tasks" in tables:
        row = conn.execute(
            "SELECT id, task_name, label, state, started_at, ended_at FROM core_tasks "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is not None:
            latest = dict(zip(("id", "task_name", "label", "state", "started_at", "ended_at"), tuple(row)))

    best_by_round: Dict[str, int] = {}
    if "is_best" in fit_columns:
        from nerd.db import best_fit

        best_by_round = _grouped(
            conn, tables,
            "SELECT %s AS round, COUNT(*) FROM probe_tc_fit_runs WHERE is_best = 1 GROUP BY round ORDER BY round"
            % best_fit.round_name_sql("fit_kind"),
            "probe_tc_fit_runs",
        )

    return {
        "schema_version": schema_version(conn),
        "latest_schema_version": LATEST_VERSION,
        "probe": {
            "reaction_groups": _count(conn, tables, "SELECT COUNT(*) FROM probe_reaction_groups", "probe_reaction_groups"),
            "reactions": _count(conn, tables, "SELECT COUNT(*) FROM probe_reactions", "probe_reactions"),
            "samples": _count(conn, tables, "SELECT COUNT(*) FROM sequencing_samples", "sequencing_samples"),
            "fmod_runs": _count(conn, tables, "SELECT COUNT(*) FROM probe_fmod_runs", "probe_fmod_runs"),
            "fmod_values": _count(conn, tables, "SELECT COUNT(*) FROM probe_fmod_values", "probe_fmod_values"),
        },
        "probe_timecourse": {
            "fit_runs": _count(conn, tables, "SELECT COUNT(*) FROM probe_tc_fit_runs", "probe_tc_fit_runs"),
            "site_fit_runs_by_kind": _grouped(
                conn, tables,
                "SELECT fit_kind, COUNT(*) FROM probe_tc_fit_runs WHERE nt_id IS NOT NULL "
                "GROUP BY fit_kind ORDER BY fit_kind",
                "probe_tc_fit_runs",
            ),
            "best_sites_by_round": best_by_round,
        },
        "nmr": {
            "reactions": _count(conn, tables, "SELECT COUNT(*) FROM nmr_reactions", "nmr_reactions"),
            "fit_runs_by_plugin_status": _grouped(
                conn, tables,
                "SELECT plugin || ':' || status, COUNT(*) FROM nmr_fit_runs "
                "GROUP BY plugin, status ORDER BY plugin, status",
                "nmr_fit_runs",
            ),
        },
        "tempgrad": {
            "fit_runs_by_kind": _grouped(
                conn, tables,
                "SELECT fit_kind, COUNT(*) FROM tempgrad_fit_runs GROUP BY fit_kind ORDER BY fit_kind",
                "tempgrad_fit_runs",
            ),
        },
        "tasks": {
            "total": _count(conn, tables, "SELECT COUNT(*) FROM core_tasks", "core_tasks"),
            "by_state": _grouped(
                conn, tables,
                "SELECT state, COUNT(*) FROM core_tasks GROUP BY state ORDER BY state", "core_tasks",
            ),
            "latest": latest,
        },
    }
