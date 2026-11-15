"""Migration 3: store the best probe time-course fit per site.

* ``probe_tc_fit_runs.is_best``: 1 on the one run per (rg_id, nt_id, valtype)
  that readers should use; see ``nerd.db.best_fit`` for the rule.
* ``idx_probe_tc_fit_runs_site`` on (rg_id, nt_id, valtype), which the rule,
  its triggers and the probe views look runs up by.

Existing rows are backfilled here. The triggers that keep the flag current are
derived objects, rebuilt by ``nerd.db.metadata.refresh`` like the views.
"""

from __future__ import annotations

import sqlite3

from nerd.db import best_fit

DESCRIPTION = "Add probe_tc_fit_runs.is_best and backfill it"


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute("PRAGMA table_info(%s)" % table)}


def apply(conn: sqlite3.Connection) -> None:
    if "is_best" not in _columns(conn, "probe_tc_fit_runs"):
        conn.execute(
            "ALTER TABLE probe_tc_fit_runs ADD COLUMN is_best INTEGER NOT NULL DEFAULT 0"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_probe_tc_fit_runs_site "
        "ON probe_tc_fit_runs (rg_id, nt_id, valtype)"
    )
    conn.execute(best_fit.recompute_sql())
