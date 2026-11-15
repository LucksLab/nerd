"""`nerd db info` is read-only and reports schema metadata."""

import json
import shutil
import sqlite3
from pathlib import Path

from nerd.cli import app
from nerd.db import api as db_api
from nerd.db.migrations import LATEST_VERSION, schema_version
from nerd.project import load_project, render_project_toml

LEGACY_FIXTURE = Path(__file__).parent / "data" / "legacy_v0.sqlite"

KEYS = {
    "path", "schema_version", "latest_schema_version", "needs_migration",
    "nerd_version", "db_uuid", "created_at", "project_id", "project_name",
    "owner", "tables",
}


def test_info_json_on_project_database(cli_runner, tmp_path):
    root = tmp_path / "proj"
    (root / ".nerd").mkdir(parents=True)
    (root / ".nerd" / "project.toml").write_text(render_project_toml("EKC.07.00.002"))
    project = load_project(root)
    conn = db_api.connect(project.database)
    db_api.init_schema(conn)
    db_api.begin_task(conn, "t", "global", None, "local", "/tmp", "t", None)
    conn.close()

    result = cli_runner.invoke(app, ["db", "info", "--project", str(root), "--json"])
    assert result.exit_code == 0, result.output
    info = json.loads(result.stdout)
    assert set(info) == KEYS
    assert info["schema_version"] == LATEST_VERSION == 3
    assert info["needs_migration"] is False
    assert info["project_id"] == "EKC.07.00.002"
    assert info["owner"] is None
    assert info["db_uuid"]
    assert info["tables"]["core_tasks"] == 1
    assert info["tables"]["nerd_meta"] > 0


def test_info_on_legacy_database_does_not_migrate(cli_runner, tmp_path):
    path = tmp_path / "nerd.sqlite"
    shutil.copy(LEGACY_FIXTURE, path)
    before = path.read_bytes()

    result = cli_runner.invoke(app, ["db", "info", "--db", str(path), "--json"])
    assert result.exit_code == 0, result.output
    info = json.loads(result.stdout)
    assert info["schema_version"] == 0
    assert info["needs_migration"] is True
    assert info["db_uuid"] is None
    assert "nerd_meta" not in info["tables"]
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("nerd.sqlite.bak-*"))

    result = cli_runner.invoke(app, ["db", "info", "--db", str(path)])
    assert result.exit_code == 0, result.output
    assert "schema_version: 0 (run `nerd db migrate`" in result.output
    conn = sqlite3.connect(path)
    assert schema_version(conn) == 0
    conn.close()
