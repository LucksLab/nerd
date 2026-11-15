"""nerd query, nerd db schema and nerd db summary."""

from __future__ import annotations

import csv
import io
import json
import shutil
from pathlib import Path

import pytest

from nerd.cli import app
from nerd.db import api as db_api
from nerd.query.sql import UnsafeQueryError, run_query
from tests.probe_seed import CONSTRAINED, FREE, fit, fresh, rates, task

LEGACY_FIXTURE = Path(__file__).parent / "data" / "legacy_v0.sqlite"


@pytest.fixture
def db_path(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn)
    fit(conn, t, FREE, 1, rates(0.1, 0.1))
    fit(conn, t, CONSTRAINED, 1, rates(0.4, 0.2))
    fit(conn, t, FREE, 2, rates(0.3, 0.1))
    conn.close()
    return tmp_path / "nerd.sqlite"


def _invoke(cli_runner, db_path, *args):
    return cli_runner.invoke(app, [*args, "--db", str(db_path)])


def test_query_json_reads_a_view(cli_runner, db_path):
    result = _invoke(
        cli_runner, db_path, "query",
        "SELECT site, best_round, kobs_per_s FROM v_probe_site_rates ORDER BY site", "--json",
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["columns"] == ["site", "best_round", "kobs_per_s"]
    assert [(row["site"], row["best_round"]) for row in payload["rows"]] == [(10, "constrained"), (11, "free")]
    assert payload["truncated"] is False


def test_query_csv_and_limit(cli_runner, db_path):
    result = _invoke(
        cli_runner, db_path, "query",
        "WITH s AS (SELECT site FROM v_probe_site_rates) SELECT site, site FROM s ORDER BY site",
        "--csv", "--limit", "1",
    )
    assert result.exit_code == 0, result.output
    rows = list(csv.reader(io.StringIO(result.stdout)))
    assert rows == [["site", "site_1"], ["10", "10"]]
    assert "first 1 rows" in result.stderr


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM core_tasks",
        "UPDATE probe_tc_fit_runs SET is_best = 0",
        "INSERT INTO probe_reaction_groups (rg_id) VALUES (99)",
        "DROP TABLE core_tasks",
        "CREATE TABLE x (a)",
        "ATTACH DATABASE ':memory:' AS other",
        "PRAGMA query_only = 0",
        "PRAGMA table_info(core_tasks)",
        "VACUUM INTO '/tmp/nerd-copy.sqlite'",
        "/* hide */ -- me\n DELETE FROM core_tasks",
        "WITH t AS (SELECT 1) DELETE FROM core_tasks",
        "WITH t AS (SELECT 1) INSERT INTO probe_reaction_groups (rg_id) SELECT 99 FROM t",
        "SELECT * FROM pragma_table_info('core_tasks')",
        "SELECT load_extension('x')",
        "SELECT 1; DELETE FROM core_tasks",
        "BEGIN",
        "",
    ],
)
def test_query_refuses_anything_but_one_read(cli_runner, db_path, sql):
    before = db_path.read_bytes()
    result = _invoke(cli_runner, db_path, "query", sql)
    assert result.exit_code == 2, result.output
    assert "Query refused" in result.stderr
    assert db_path.read_bytes() == before
    conn = db_api.connect(db_path, read_only=True)
    assert conn.execute("SELECT COUNT(*) FROM core_tasks").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM probe_reaction_groups").fetchone()[0] == 1
    conn.close()


def test_authorizer_refuses_writes_even_on_a_writable_connection(db_path):
    conn = db_api.connect(db_path)
    for sql in (
        "WITH t AS (SELECT 1) DELETE FROM core_tasks",
        "WITH t AS (SELECT 1) UPDATE probe_tc_fit_runs SET is_best = 0",
    ):
        with pytest.raises(UnsafeQueryError, match="read-only"):
            run_query(conn, sql)
    assert conn.execute("SELECT COUNT(*) FROM core_tasks").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM probe_tc_fit_runs WHERE is_best = 1").fetchone()[0] == 2
    conn.close()


def test_query_reports_sql_errors(cli_runner, db_path):
    result = _invoke(cli_runner, db_path, "query", "SELECT nope FROM core_tasks")
    assert result.exit_code == 1
    assert "no such column" in result.stderr


def test_db_schema_json_lists_views_with_units(cli_runner, db_path):
    result = _invoke(cli_runner, db_path, "db", "schema", "--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    views = {view["name"]: {c["name"]: c for c in view["columns"]} for view in payload["views"]}
    assert set(views) == {"v_probe_site_rates", "v_probe_modrates", "v_nmr_rates", "v_tempgrad_fits"}
    assert views["v_probe_site_rates"]["kobs_per_s"]["units"] == "1/s"
    assert views["v_probe_site_rates"]["temperature_c"]["units"] == "°C"
    assert views["v_tempgrad_fits"]["ea_kcal_per_mol"]["units"] == "kcal/mol"
    tables = {table["name"]: {c["name"]: c for c in table["columns"]} for table in payload["tables"]}
    assert tables["probe_reactions"]["probe_concentration"]["units"] == "M"
    assert tables["probe_tc_fit_runs"]["is_best"]["type"] == "INTEGER"
    assert any(p["name"] == "kobs" for p in payload["fit_params"]["probe_tc"])

    human = _invoke(cli_runner, db_path, "db", "schema")
    assert human.exit_code == 0, human.output
    assert "v_probe_site_rates" in human.output


def test_db_summary_counts_fits_and_rounds(cli_runner, db_path):
    result = _invoke(cli_runner, db_path, "db", "summary", "--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["probe"]["reaction_groups"] == 1
    assert payload["probe_timecourse"]["fit_runs"] == 3
    assert payload["probe_timecourse"]["site_fit_runs_by_kind"] == {CONSTRAINED: 1, FREE: 2}
    assert payload["probe_timecourse"]["best_sites_by_round"] == {"constrained": 1, "free": 1}
    assert payload["tasks"]["total"] == 1
    assert payload["tasks"]["latest"]["task_name"] == "probe_timecourse"

    human = _invoke(cli_runner, db_path, "db", "summary")
    assert human.exit_code == 0, human.output
    assert "best_sites_by_round: constrained=1, free=1" in human.output


def test_schema_and_summary_work_on_an_unmigrated_database(cli_runner, tmp_path):
    path = tmp_path / "nerd.sqlite"
    shutil.copy(LEGACY_FIXTURE, path)
    before = path.read_bytes()
    for args in (("db", "schema", "--json"), ("db", "summary", "--json")):
        result = _invoke(cli_runner, path, *args)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["schema_version"] == 0
    assert path.read_bytes() == before
