"""Automatic upgrades with backup, read-only opens and `nerd db migrate`."""

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from nerd.cli import app
from nerd.db import api as db_api
from nerd.db.migrations import LATEST_VERSION, schema_version

LEGACY_FIXTURE = Path(__file__).parent / "data" / "legacy_v0.sqlite"


@pytest.fixture
def legacy_db(tmp_path):
    target = tmp_path / "nerd.sqlite"
    shutil.copy(LEGACY_FIXTURE, target)
    return target


def _backups(path):
    return sorted(path.parent.glob(path.name + ".bak-*"))


def _version(path):
    conn = sqlite3.connect(path)
    try:
        return schema_version(conn)
    finally:
        conn.close()


def test_upgrade_backs_up_the_old_database(legacy_db):
    conn = db_api.connect(legacy_db)
    report = db_api.migrate(conn)
    conn.close()
    backups = _backups(legacy_db)
    assert len(backups) == 1
    assert backups[0] == report.backup_path
    assert backups[0].name.startswith("nerd.sqlite.bak-v0-")
    assert _version(backups[0]) == 0
    backup = sqlite3.connect(backups[0])
    assert "task_id" not in {r[1] for r in backup.execute("PRAGMA table_info(probe_tc_fit_runs)")}
    backup.close()
    assert _version(legacy_db) == LATEST_VERSION


def test_no_backup_for_new_or_current_database(tmp_path):
    path = tmp_path / "nerd.sqlite"
    conn = db_api.connect(path)
    assert db_api.migrate(conn).backup_path is None  # brand-new file
    assert db_api.migrate(conn).backup_path is None  # already current
    conn.close()
    assert _backups(path) == []


def test_backup_can_be_skipped(legacy_db):
    conn = db_api.connect(legacy_db)
    db_api.init_schema(conn, backup=False)
    conn.close()
    assert _backups(legacy_db) == []


def _capture_warnings(monkeypatch):
    messages = []
    monkeypatch.setattr(
        db_api.log, "warning", lambda msg, *args: messages.append(msg % args)
    )
    return messages


def test_read_only_open_does_not_migrate_and_warns(legacy_db, monkeypatch):
    warnings = _capture_warnings(monkeypatch)
    conn = db_api.connect(legacy_db, read_only=True)
    conn.close()
    assert any("nerd db migrate" in w for w in warnings)
    assert _version(legacy_db) == 0
    assert _backups(legacy_db) == []


def test_read_only_open_of_current_database_is_quiet(tmp_path, monkeypatch):
    path = tmp_path / "nerd.sqlite"
    conn = db_api.connect(path)
    db_api.init_schema(conn)
    conn.close()
    warnings = _capture_warnings(monkeypatch)
    db_api.connect(path, read_only=True).close()
    assert warnings == []


def test_read_only_open_of_newer_database_warns(tmp_path, monkeypatch):
    path = tmp_path / "nerd.sqlite"
    conn = db_api.connect(path)
    db_api.init_schema(conn)
    conn.execute("PRAGMA user_version = %d" % (LATEST_VERSION + 1))
    conn.close()
    warnings = _capture_warnings(monkeypatch)
    db_api.connect(path, read_only=True).close()
    assert any("upgrade nerd" in w for w in warnings)


def test_dry_run_writes_nothing(legacy_db):
    conn = db_api.connect(legacy_db, read_only=True)
    report = db_api.migrate(conn, dry_run=True)
    conn.close()
    assert report.from_version == 0
    assert [p["version"] for p in report.pending] == list(range(1, LATEST_VERSION + 1))
    assert report.applied == []
    assert report.backup_path is not None and not report.backup_path.exists()
    assert _version(legacy_db) == 0


def test_cli_migrate_dry_run_then_apply(cli_runner, legacy_db):
    result = cli_runner.invoke(app, ["db", "migrate", "--db", str(legacy_db), "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["from_version"] == 0
    assert payload["applied"] == []
    assert _version(legacy_db) == 0

    result = cli_runner.invoke(app, ["db", "migrate", "--db", str(legacy_db)])
    assert result.exit_code == 0, result.output
    assert "schema_version: 0 -> %s" % LATEST_VERSION in result.output
    assert "backup:" in result.output
    assert _version(legacy_db) == LATEST_VERSION
    assert len(_backups(legacy_db)) == 1

    result = cli_runner.invoke(app, ["db", "migrate", "--db", str(legacy_db)])
    assert result.exit_code == 0, result.output
    assert "up to date" in result.output
    assert len(_backups(legacy_db)) == 1


def test_cli_migrate_refuses_newer_database(cli_runner, tmp_path):
    path = tmp_path / "nerd.sqlite"
    conn = db_api.connect(path)
    db_api.init_schema(conn)
    conn.execute("PRAGMA user_version = %d" % (LATEST_VERSION + 1))
    conn.close()
    result = cli_runner.invoke(app, ["db", "migrate", "--db", str(path)])
    assert result.exit_code == 1
    assert "newer than this nerd supports" in result.output
    assert _version(path) == LATEST_VERSION + 1
