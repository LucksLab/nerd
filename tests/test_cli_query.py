"""nerd query, status, db schema, db summary and db check over a project's store files."""

from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3

import pytest

from nerd.cli import app
from nerd.query.sql import UnsafeQueryError, run_query
from tests.read_helpers import copy_project, demo_project, snapshot
from tests.tasks_store_helpers import new_project


def _with_project_file(project):
    # The read demo is built with the steps' functions; a project file makes it a CLI project.
    new_project(project.root, root=project.root, with_uuid=False)
    return project


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A copy of the read demo (three people's results) that these tests only read."""
    return _with_project_file(copy_project(demo_project(tmp_path_factory), tmp_path_factory.mktemp("cli_query")))


def _invoke(cli_runner, project, *args):
    return cli_runner.invoke(app, [*args, "--experiment", str(project.root)])


def test_query_json_reads_a_view_across_files(cli_runner, project):
    result = _invoke(
        cli_runner, project, "query",
        "SELECT rg_label, owner, version, site, best_round, kobs_per_s FROM v_timecourse_rates "
        "WHERE site IN (20, 21) ORDER BY rg_label, site", "--json",
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["columns"] == ["rg_label", "owner", "version", "site", "best_round", "kobs_per_s"]
    # The default is each group's most recent usable result, whoever recorded it.
    owners = {(row["rg_label"], row["owner"], row["version"]) for row in payload["rows"]}
    assert owners == {("25_4", "ppl_ekc", 2), ("37_4", "ppl_smf", 1), ("45_3", "ppl_ekc", 1)}
    assert [row["site"] for row in payload["rows"]] == [20, 21] * 3
    assert payload["truncated"] is False


def test_query_csv_and_limit(cli_runner, project):
    result = _invoke(
        cli_runner, project, "query",
        "WITH s AS (SELECT DISTINCT site FROM v_timecourse_rates) SELECT site, site FROM s ORDER BY site",
        "--csv", "--limit", "1",
    )
    assert result.exit_code == 0, result.output
    rows = list(csv.reader(io.StringIO(result.stdout)))
    assert rows == [["site", "site_1"], ["20", "20"]]
    assert "first 1 rows" in result.stderr


def test_query_human_table_and_one_output_format(cli_runner, project):
    result = _invoke(cli_runner, project, "query", "SELECT COUNT(*) AS n FROM v_samples")
    assert result.exit_code == 0, result.output
    assert "78" in result.output and "1 row(s)" in result.output
    both = _invoke(cli_runner, project, "query", "SELECT 1", "--json", "--csv")
    assert both.exit_code == 2 and "at most one of --json and --csv" in both.output


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM core_tasks",
        "UPDATE timecourse_fits SET is_best = 0",
        "INSERT INTO reaction_groups (id, label) VALUES ('grp_x', 'x')",
        "DROP TABLE core_tasks",
        "CREATE TABLE x (a)",
        "ATTACH DATABASE ':memory:' AS other",
        "PRAGMA query_only = 0",
        "PRAGMA table_info(core_tasks)",
        "VACUUM INTO '/tmp/nerd-copy.sqlite'",
        "/* hide */ -- me\n DELETE FROM core_tasks",
        "WITH t AS (SELECT 1) INSERT INTO reaction_groups (id, label) SELECT 'grp_x', 'x' FROM t",
        "WITH t AS (SELECT 1) DELETE FROM core_tasks",
        "SELECT * FROM pragma_table_info('core_tasks')",
        "SELECT load_extension('x')",
        "SELECT 1; DELETE FROM core_tasks",
        "BEGIN",
        "",
    ],
)
def test_query_refuses_anything_but_one_read(cli_runner, project, sql):
    before = snapshot(project.nerd_dir)
    result = _invoke(cli_runner, project, "query", sql)
    assert result.exit_code == 2, result.output
    assert "Query refused" in result.stderr
    assert snapshot(project.nerd_dir) == before


def test_authorizer_refuses_writes_even_on_a_writable_connection(project, tmp_path):
    path = tmp_path / "abc.sqlite"
    shutil.copy(project.nerd_dir / "results" / "abc.sqlite", path)
    conn = sqlite3.connect(path)
    for sql in (
        "WITH t AS (SELECT 1) DELETE FROM core_tasks",
        "WITH t AS (SELECT 1) UPDATE results SET status = 'failed'",
    ):
        with pytest.raises(UnsafeQueryError, match="read-only"):
            run_query(conn, sql)
    assert conn.execute("SELECT COUNT(*) FROM core_tasks").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM results WHERE status = 'failed'").fetchone()[0] == 1
    conn.close()


def test_query_reports_sql_errors(cli_runner, project):
    result = _invoke(cli_runner, project, "query", "SELECT nope FROM core_tasks")
    assert result.exit_code == 1
    assert "no such column" in result.stderr


def test_query_outside_a_project_fails_with_a_hint(cli_runner, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NERD_EXPERIMENT", raising=False)
    result = cli_runner.invoke(app, ["query", "SELECT 1"])
    assert result.exit_code == 1
    assert "No NERD experiment found" in result.output


def test_db_schema_json_lists_tables_and_views_with_units(cli_runner, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the schema does not depend on a project
    result = cli_runner.invoke(app, ["db", "schema", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    views = {view["name"]: {c["name"]: c for c in view["columns"]} for view in payload["views"]}
    assert {"v_samples", "v_mut_count", "v_timecourse_rates", "v_nmr_rates", "v_tempgrad_fits",
            "v_results"} <= set(views)
    assert views["v_timecourse_rates"]["kobs_per_s"]["units"] == "1/s"
    assert views["v_samples"]["temperature_c"]["units"] == "°C"
    tables = {table["name"]: {c["name"]: c for c in table["columns"]} for table in payload["tables"]}
    assert tables["samples"]["probe_concentration_m"]["units"] == "M"
    assert {"results", "core_tasks", "reaction_groups"} <= set(tables)
    assert "meta_constructs" not in tables and "probe_tc_fit_runs" not in tables  # 0.2's tables are gone
    assert any(p["name"] == "kobs" for p in payload["fit_params"]["timecourse"])

    human = cli_runner.invoke(app, ["db", "schema"])
    assert human.exit_code == 0, human.output
    assert "v_timecourse_rates" in human.output


def test_db_summary_counts_results_by_step_owner_and_tasks(cli_runner, project):
    result = _invoke(cli_runner, project, "db", "summary", "--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["experiment_root"] == str(project.root)
    assert len(payload["files"]) == 4 and payload["skipped_files"] == []  # inputs + 3 results files
    assert payload["inputs"]["samples"] == 78
    assert payload["results"]["total"] == 104
    assert set(payload["results"]["by_owner"]) == {"ppl_abc", "ppl_ekc", "ppl_smf"}
    assert set(payload["results"]["by_step"]) == {"mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit"}
    assert payload["tasks"]["total"] == 1
    assert payload["tasks"]["latest"]["task_name"] == "mut_count"
    assert payload["timecourse"]["best_sites_by_round"]

    human = _invoke(cli_runner, project, "db", "summary")
    assert human.exit_code == 0, human.output
    assert "results:" in human.output and "by_owner: " in human.output and "ppl_smf=" in human.output


def test_db_check_exits_1_when_a_reference_does_not_resolve(cli_runner, project, tmp_path):
    ok = _invoke(cli_runner, project, "db", "check")
    assert ok.exit_code == 0, ok.output
    assert "ok: 0 error(s)" in ok.output

    broken = copy_project(project, tmp_path)
    conn = sqlite3.connect(broken.nerd_dir / "results" / "abc.sqlite")  # break a copy on purpose
    with conn:
        conn.execute("DELETE FROM core_tasks")
    conn.close()
    result = _invoke(cli_runner, broken, "db", "check", "--json")
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert "dangling_task" in {issue["code"] for issue in payload["issues"]}
    human = _invoke(cli_runner, broken, "db", "check")
    assert human.exit_code == 1
    assert "ERROR   dangling_task" in human.output and "not ok: 1 error(s)" in human.output


def test_status_json_and_group_filter(cli_runner, project):
    result = _invoke(cli_runner, project, "status", "--json", "--group", "25_4", "--group", "37_4")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["schema_version"] == "2.0"
    assert sorted(row["label"] for row in payload["reaction_groups"]) == ["25_4", "37_4"]
    cells = {row["label"]: row["cells"] for row in payload["reaction_groups"]}
    assert cells["25_4"]["timecourse"]["latest_owners"] == ["ppl_ekc"]
    assert cells["37_4"]["timecourse"]["latest_owners"] == ["ppl_smf"]

    human = _invoke(cli_runner, project, "status")
    assert human.exit_code == 0, human.output
    assert "25_4" in human.output


def test_status_owner_selects_one_persons_results(cli_runner, project):
    result = _invoke(cli_runner, project, "status", "--json", "--owner", "smf", "--group", "37_4")
    assert result.exit_code == 0, result.output
    (row,) = json.loads(result.stdout)["reaction_groups"]
    assert row["cells"]["timecourse"]["latest_owners"] == ["ppl_smf"]
