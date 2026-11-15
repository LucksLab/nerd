"""Migration 2: database metadata and the data dictionaries.

* ``nerd_meta``: key/value facts about the database itself (schema_version,
  nerd_version, db_uuid, created_at, project_id, project_name, owner).
* ``meta_dictionary``: meaning, units and allowed values of each column.
* ``meta_param_dictionary``: meaning, units and log base of each fit parameter.

The tables are created empty here. ``nerd.db.api.init_schema`` fills
``nerd_meta`` and rewrites both dictionaries from ``nerd/db/dictionary.py``.
"""

from __future__ import annotations

import sqlite3

DESCRIPTION = "Add nerd_meta, meta_dictionary and meta_param_dictionary"

CREATE_NERD_META = """
CREATE TABLE IF NOT EXISTS nerd_meta (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

CREATE_META_DICTIONARY = """
CREATE TABLE IF NOT EXISTS meta_dictionary (
    table_name TEXT NOT NULL,
    column_name TEXT NOT NULL,
    meaning TEXT NOT NULL,
    units TEXT,
    allowed_values TEXT,
    PRIMARY KEY (table_name, column_name)
);
"""

CREATE_META_PARAM_DICTIONARY = """
CREATE TABLE IF NOT EXISTS meta_param_dictionary (
    domain TEXT NOT NULL,
    param_name TEXT NOT NULL,
    meaning TEXT NOT NULL,
    units TEXT,
    log_base TEXT,
    PRIMARY KEY (domain, param_name)
);
"""


def apply(conn: sqlite3.Connection) -> None:
    conn.execute(CREATE_NERD_META)
    conn.execute(CREATE_META_DICTIONARY)
    conn.execute(CREATE_META_PARAM_DICTIONARY)
