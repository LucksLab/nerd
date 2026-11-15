"""Versioned schema migrations (PRAGMA user_version)."""

import shutil
import sqlite3
from pathlib import Path

import pytest

from nerd.db import api as db_api
from nerd.db import migrations
from nerd.db.migrations import LATEST_VERSION, SchemaVersionError

LEGACY_FIXTURE = Path(__file__).parent / "data" / "legacy_v0.sqlite"


def _columns(conn, table):
    return {row[1] for row in conn.execute("PRAGMA table_info(%s)" % table)}


def _objects(conn):
    return sorted(
        (row[0], row[1])
        for row in conn.execute(
            "SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
        )
    )


@pytest.fixture
def legacy_db(tmp_path):
    target = tmp_path / "nerd.sqlite"
    shutil.copy(LEGACY_FIXTURE, target)
    return target


def test_versions_are_contiguous_from_one():
    versions = [m.version for m in migrations.MIGRATIONS]
    assert versions == list(range(1, len(versions) + 1))
    assert LATEST_VERSION == versions[-1]


def test_fresh_database_reaches_latest_version(tmp_path):
    conn = db_api.connect(tmp_path / "fresh.sqlite")
    applied = db_api.init_schema(conn)
    assert applied == [m.version for m in migrations.MIGRATIONS]
    assert migrations.schema_version(conn) == LATEST_VERSION
    assert "task_id" in _columns(conn, "probe_tc_fit_runs")
    conn.close()


def test_legacy_fixture_is_unversioned_and_lacks_task_id():
    conn = sqlite3.connect("file:%s?mode=ro" % LEGACY_FIXTURE, uri=True)
    try:
        assert migrations.schema_version(conn) == 0
        assert "task_id" not in _columns(conn, "probe_tc_fit_runs")
    finally:
        conn.close()


def test_legacy_database_upgrades_to_latest(legacy_db, tmp_path):
    conn = db_api.connect(legacy_db)
    db_api.init_schema(conn)
    assert migrations.schema_version(conn) == LATEST_VERSION
    assert "task_id" in _columns(conn, "probe_tc_fit_runs")
    assert {"parent_task_id", "unit_key", "unit_label", "unit_index"} <= _columns(conn, "core_tasks")
    assert "fq_source" in _columns(conn, "sequencing_samples")

    # The upgraded legacy file has the same tables, indexes and views as a
    # database created from scratch.
    fresh = db_api.connect(tmp_path / "fresh.sqlite")
    db_api.init_schema(fresh)
    assert _objects(conn) == _objects(fresh)
    for (kind, name) in _objects(fresh):
        if kind == "table":
            assert _columns(conn, name) == _columns(fresh, name), name
    conn.close()
    fresh.close()


def test_init_schema_is_idempotent(legacy_db):
    conn = db_api.connect(legacy_db)
    db_api.init_schema(conn)
    before = _objects(conn)
    assert db_api.init_schema(conn) == []
    assert db_api.init_schema(conn) == []
    assert _objects(conn) == before
    assert migrations.schema_version(conn) == LATEST_VERSION
    conn.close()


def test_failed_migration_rolls_back(tmp_path, monkeypatch):
    path = tmp_path / "nerd.sqlite"

    def boom(conn):
        conn.execute("CREATE TABLE half_done (id INTEGER)")
        raise sqlite3.OperationalError("simulated failure")

    broken = migrations.MIGRATIONS + (
        migrations.Migration(LATEST_VERSION + 1, "broken", boom),
    )
    monkeypatch.setattr(migrations, "MIGRATIONS", broken)
    monkeypatch.setattr(migrations, "LATEST_VERSION", LATEST_VERSION + 1)
    conn = db_api.connect(path)
    with pytest.raises(sqlite3.OperationalError):
        db_api.init_schema(conn)
    # Nothing from the transaction survives, including earlier migrations.
    assert migrations.schema_version(conn) == 0
    assert "half_done" not in {name for _, name in _objects(conn)}
    assert "core_tasks" not in {name for _, name in _objects(conn)}
    conn.close()


def test_newer_database_is_refused(tmp_path):
    path = tmp_path / "nerd.sqlite"
    conn = db_api.connect(path)
    db_api.init_schema(conn)
    conn.execute("PRAGMA user_version = %d" % (LATEST_VERSION + 1))
    with pytest.raises(SchemaVersionError, match="newer"):
        db_api.init_schema(conn)
    conn.close()
