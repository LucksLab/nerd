"""What a project's stores hold: the schema (``nerd db schema``) and row counts (``nerd db summary``).

:func:`describe_schema` lists the store tables (meaning and units from
:mod:`nerd.store.dictionary`), the reader's views (from
:data:`nerd.read.views.VIEW_DICTIONARY`) and the fit parameters. It needs
no project: without a reader it describes the views over an empty store.
:func:`summarize` counts what a reader sees across every file.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Optional

from nerd.read import views
from nerd.read.files import StoreFile
from nerd.store import dictionary, schema

SUMMARY_SCHEMA_VERSION = "2.0"


def _columns(conn: sqlite3.Connection, name: str, schema_name: str) -> List[Any]:
    return list(conn.execute("PRAGMA %s.table_info(%s)" % (views.q(schema_name), views.q(name))))


def _describe(conn: sqlite3.Connection, name: str, schema_name: str, docs: Dict[str, Any]) -> Dict[str, Any]:
    columns = []
    for row in _columns(conn, name, schema_name):
        spec = docs.get(str(row[1]))
        columns.append({
            "name": str(row[1]), "type": str(row[2] or ""), "not_null": bool(row[3]),
            "primary_key": bool(row[5]), "meaning": spec[0] if spec else None, "units": spec[1] if spec else None,
        })
    return {"name": name, "columns": columns}


def _scratch_reader() -> sqlite3.Connection:
    """An in-memory store with the views built over it, for a schema without a project."""
    conn = sqlite3.connect(":memory:")
    schema.create_tables(conn)
    dictionary.write(conn)
    views.build_views(conn, views.Layout(inputs=("main",), results=(views.Arm("main", "results"),),
                                         tasks=("main",)))
    return conn


def describe_schema(conn: Optional[sqlite3.Connection] = None) -> Dict[str, Any]:
    """Store tables, the public views and the fit parameters, with meaning and units.

    Pass a reader to describe its connection; without one, the views are
    built over an empty in-memory store (their columns do not depend on the
    project).
    """
    own = conn is None
    reader = _scratch_reader() if own else conn
    try:
        public = []
        for name in views.PUBLIC_VIEWS:
            entry = _describe(reader, name, "temp", views.VIEW_DICTIONARY.get(name, {}))
            entry["summary"] = views.VIEW_SUMMARIES[name]
            if name in views.ALIASES:
                entry["alias_of"] = views.ALIASES[name]
            public.append(entry)
    finally:
        if own:
            reader.close()
    return {
        "schema_version": schema.SCHEMA_VERSION,
        "tables": _store_tables(),
        "views": public,
        "fit_params": {
            domain: [{"name": name, "meaning": meaning, "units": units, "log_base": log_base}
                     for name, (meaning, units, log_base) in entries.items()]
            for domain, entries in dictionary.PARAM_DICTIONARY.items()
        },
    }


def _store_tables() -> List[Dict[str, Any]]:
    """Every store table's columns, from the store DDL (on a reader, those names are views)."""
    conn = sqlite3.connect(":memory:")
    try:
        schema.create_tables(conn)
        return [dict(_describe(conn, name, "main", dictionary.TABLE_DICTIONARY.get(name, {})), group=group)
                for name, group, _ in schema.TABLES]
    finally:
        conn.close()


def _grouped(conn: sqlite3.Connection, sql: str) -> Dict[str, int]:
    return {str(row[0]): int(row[1]) for row in conn.execute(sql)}


def _count(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM temp.%s" % views.q(table)).fetchone()[0])


def summarize(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Row counts across every file a reader reads: inputs, results by step and owner, fits, tasks."""
    files: List[StoreFile] = list(getattr(conn, "files", ()))
    latest_task = conn.execute(
        "SELECT id, owner, task_name, label, state, started_at, ended_at FROM temp.core_tasks "
        "ORDER BY started_at DESC, id DESC LIMIT 1").fetchone()
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "files": [f.to_dict() for f in files],
        "skipped_files": [s.to_dict() for s in getattr(conn, "skipped", ())],
        "mode": getattr(conn, "mode", None),
        "inputs": {name: _count(conn, name) for name in (
            "constructs", "buffers", "probes", "additives", "people", "sequencing_runs", "samples",
            "derived_samples", "reaction_groups", "nmr_reactions")},
        "results": {
            "total": _count(conn, "results"),
            "by_step": _grouped(conn, "SELECT step, COUNT(*) FROM temp.results GROUP BY step ORDER BY step"),
            "by_status": _grouped(conn, "SELECT status, COUNT(*) FROM temp.results GROUP BY status ORDER BY status"),
            "by_owner": _grouped(conn, "SELECT owner, COUNT(*) FROM temp.results GROUP BY owner ORDER BY owner"),
            "by_pick": _grouped(conn, "SELECT COALESCE(pick, 'none'), COUNT(*) FROM temp.results "
                                      "GROUP BY 1 ORDER BY 1"),
            "latest": _grouped(conn, "SELECT step, COUNT(*) FROM temp._nerd_latest GROUP BY step ORDER BY step"),
        },
        "mut_count": {"values": _count(conn, "mut_count_values")},
        "timecourse": {
            "site_fits_by_kind": _grouped(
                conn, "SELECT fit_kind, COUNT(*) FROM temp.timecourse_fits WHERE site IS NOT NULL "
                      "GROUP BY fit_kind ORDER BY fit_kind"),
            "best_sites_by_round": _grouped(
                conn, "SELECT %s AS round, COUNT(*) FROM temp.timecourse_fits WHERE is_best = 1 "
                      "GROUP BY round ORDER BY round" % views.round_name_sql("fit_kind")),
        },
        "tempgrad": {
            "fits_by_kind": _grouped(
                conn, "SELECT fit_kind, COUNT(*) FROM temp.tempgrad_fits GROUP BY fit_kind ORDER BY fit_kind"),
        },
        "nmr": {
            "fits_by_plugin_status": _grouped(
                conn, "SELECT plugin || ':' || status, COUNT(*) FROM temp.nmr_fits GROUP BY 1 ORDER BY 1"),
        },
        "tasks": {
            "total": _count(conn, "core_tasks"),
            "by_state": _grouped(conn, "SELECT state, COUNT(*) FROM temp.core_tasks GROUP BY state ORDER BY state"),
            "latest": dict(zip(("id", "owner", "task_name", "label", "state", "started_at", "ended_at"),
                               tuple(latest_task))) if latest_task else None,
        },
    }


__all__ = ["describe_schema", "summarize", "SUMMARY_SCHEMA_VERSION"]
