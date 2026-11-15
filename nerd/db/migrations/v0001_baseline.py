"""Migration 1: the baseline schema.

Brings a database at ``user_version = 0`` of any vintage to the version-1
schema. A brand-new file gets every table, index and view. An older project
database that predates versioning already has most tables; ``CREATE ... IF NOT
EXISTS`` skips those, and the legacy column additions below fill in the
columns that were added before migrations were versioned.

The DDL comes from the frozen copy in ``v0001_schema``, never from the live
``nerd/db/schema.py``, so later schema changes cannot alter this step.
"""

from __future__ import annotations

import sqlite3

from .v0001_schema import ALL_INDEXES, ALL_TABLES, VIEW_DEFINITIONS

DESCRIPTION = "Baseline schema plus pre-versioning column additions"

# (table, column, declaration) added to project databases before versioning.
LEGACY_COLUMNS = (
    ("sequencing_samples", "fq_source", "TEXT NOT NULL DEFAULT 'local'"),
    ("core_tasks", "parent_task_id", "INTEGER REFERENCES core_tasks(id) ON DELETE CASCADE"),
    ("core_tasks", "unit_key", "TEXT"),
    ("core_tasks", "unit_label", "TEXT"),
    ("core_tasks", "unit_index", "INTEGER"),
    ("probe_tc_fit_runs", "task_id", "INTEGER REFERENCES core_tasks(id) ON DELETE SET NULL"),
)


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute("PRAGMA table_info(%s)" % table)}


def apply(conn: sqlite3.Connection) -> None:
    for table_sql in ALL_TABLES:
        conn.execute(table_sql)
    for table, column, declaration in LEGACY_COLUMNS:
        if column not in _columns(conn, table):
            conn.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, column, declaration))
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_sequencing_samples_source "
        "ON sequencing_samples (seqrun_id, sample_name, fq_source, fq_dir)"
    )
    for index_sql in ALL_INDEXES:
        conn.execute(index_sql)
    for view_name, view_sql in VIEW_DEFINITIONS:
        conn.execute("DROP VIEW IF EXISTS %s" % view_name)
        conn.execute(view_sql)
