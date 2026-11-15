"""probe_tc_fit_runs.is_best: the D1 rule, its triggers and the v0003 backfill."""

from __future__ import annotations

import math
import sqlite3
from types import SimpleNamespace

from nerd.db import api as db_api
from nerd.db import best_fit, migrations, schema
from nerd.pipeline.plugins.timecourse import baseline
from tests.probe_seed import CONSTRAINED, FREE, GLOBAL, PROFILED, best_ids, fit, fresh, rates, task


def test_round_names_match_the_engine():
    assert best_fit.ROUND_FREE == baseline.ROUND_FREE
    assert best_fit.ROUND_GLOBAL == baseline.ROUND_GLOBAL
    assert best_fit.ROUND_GLOBAL_PROFILED == baseline.ROUND_GLOBAL_PROFILED
    assert best_fit.ROUND_CONSTRAINED == baseline.ROUND_CONSTRAINED


def test_global_beats_free_when_constrained_is_missing(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn)
    fit(conn, t, FREE, 1, rates(0.1, 0.1))
    best = fit(conn, t, GLOBAL, 1, rates(0.2, 0.1))
    fit(conn, t, FREE, 1, rates(0.3, 0.1))  # a newer id does not outrank a later round
    db_api.update_probe_tc_best(conn, 7)
    assert best_ids(conn) == [best]


def test_profiled_global_ties_with_global_and_newest_id_wins(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn)
    fit(conn, t, GLOBAL, 1, rates(0.2, 0.1))
    best = fit(conn, t, PROFILED, 1, rates(0.25, 0.1))
    assert best_ids(conn) == [best]


def test_newer_free_only_task_beats_older_constrained_task(tmp_path):
    """D1: newest task first, even when it stopped at an earlier round."""
    conn = fresh(tmp_path)
    old_task = task(conn)
    fit(conn, old_task, CONSTRAINED, 1, rates(0.4, 0.2))
    new_task = task(conn)
    newest = fit(conn, new_task, FREE, 1, rates(0.1, 0.1))
    db_api.update_probe_tc_best(conn, 7)
    assert best_ids(conn) == [newest]
    row = conn.execute(
        "SELECT best_fit_kind, best_round, reached_constrained FROM v_probe_site_rates"
    ).fetchone()
    assert tuple(row) == (FREE, "free", 0)


def test_null_task_counts_as_oldest(tmp_path):
    conn = fresh(tmp_path)
    fit(conn, None, CONSTRAINED, 1, rates(0.4, 0.2))
    t = task(conn)
    best = fit(conn, t, FREE, 1, rates(0.1, 0.1))
    assert best_ids(conn) == [best]


def test_each_valtype_and_site_has_its_own_best(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn)
    a = fit(conn, t, CONSTRAINED, 1, rates(0.4, 0.2), valtype="modrate")
    b = fit(conn, t, FREE, 1, rates(0.1, 0.1), valtype="GAmodrate")
    c = fit(conn, t, GLOBAL, 2, rates(0.3, 0.1), valtype="modrate")
    fit(conn, t, FREE, 2, rates(0.2, 0.1), valtype="modrate")
    db_api.update_probe_tc_best(conn, 7)
    assert best_ids(conn) == sorted([a, b, c])


def test_runs_without_a_finite_kobs_are_never_best(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn)
    free = fit(conn, t, FREE, 1, rates(0.1, 0.1))
    fit(conn, t, CONSTRAINED, 1, {}, text={"diag:status": "failed", "diag:reason": "singular"})
    fit(conn, t, CONSTRAINED, 1, {"kobs": float("inf")})
    fit(conn, t, CONSTRAINED, 1, {"kobs": float("nan")})
    fit(conn, t, CONSTRAINED, 1, {}, text={"kobs": "not-a-number"})
    fit(conn, t, CONSTRAINED, 2, {"log_kobs": -1.0})  # kobs itself missing
    fit(conn, t, GLOBAL, None, {"kdeg": 0.1})  # group-level rows are never best
    db_api.update_probe_tc_best(conn, 7)
    assert best_ids(conn) == [free]
    note = conn.execute("SELECT round_note FROM v_probe_site_rates").fetchone()[0]
    assert "round3_constrained: site fit failed - singular" in note


def test_triggers_keep_the_flag_current_without_an_explicit_update(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn)
    free = fit(conn, t, FREE, 1, rates(0.1, 0.1))
    assert best_ids(conn) == [free]
    constrained = fit(conn, t, CONSTRAINED, 1, rates(0.4, 0.2))
    assert best_ids(conn) == [constrained]
    with conn:  # the constrained kobs becomes non-finite
        conn.execute(
            "UPDATE probe_tc_fit_params SET param_numeric = NULL "
            "WHERE fit_run_id = ? AND param_name = 'kobs'", (constrained,),
        )
    assert best_ids(conn) == [free]
    with conn:
        conn.execute(
            "UPDATE probe_tc_fit_params SET param_numeric = 0.4 "
            "WHERE fit_run_id = ? AND param_name = 'kobs'", (constrained,),
        )
    assert best_ids(conn) == [constrained]
    db_api.delete_probe_tc_fit_runs(conn, fit_kind=CONSTRAINED, rg_id=7, nt_id=1)
    assert best_ids(conn) == [free]


def test_deleting_the_task_demotes_its_fits(tmp_path):
    conn = fresh(tmp_path)
    old = fit(conn, None, CONSTRAINED, 1, rates(0.4, 0.2))
    t = task(conn)
    newer = fit(conn, t, FREE, 1, rates(0.1, 0.1))
    other = task(conn)
    fit(conn, other, FREE, 2, rates(0.1, 0.1))
    assert newer in best_ids(conn)
    with conn:  # task_id is set NULL; the constrained round now wins the tie
        conn.execute("DELETE FROM core_tasks WHERE id = ?", (t,))
    assert old in best_ids(conn) and newer not in best_ids(conn)


def test_update_records_rounds_that_stored_no_group_row(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn)
    fit(conn, t, FREE, 1, rates(0.1, 0.1))
    fit(conn, t, GLOBAL, None, {"kdeg": 0.1}, text={"status": "completed"})
    rounds = [
        SimpleNamespace(round_id=FREE, status="completed", notes=None),
        SimpleNamespace(round_id=GLOBAL, status="completed", notes=None),
        SimpleNamespace(
            round_id=CONSTRAINED, status="skipped",
            notes="No constrained kdeg value supplied or produced by round 2.",
        ),
    ]
    db_api.update_probe_tc_best(conn, 7, task_id=t, rounds=rounds)
    db_api.update_probe_tc_best(conn, 7, task_id=t, rounds=rounds)  # idempotent
    group_rows = conn.execute(
        "SELECT fit_kind FROM probe_tc_fit_runs WHERE nt_id IS NULL ORDER BY id"
    ).fetchall()
    assert [row[0] for row in group_rows] == [GLOBAL, FREE, CONSTRAINED]
    row = conn.execute("SELECT best_round, round_note FROM v_probe_site_rates").fetchone()
    assert row["best_round"] == "free"
    assert "round2_global: completed" in row["round_note"]
    assert (
        "round3_constrained: skipped - No constrained kdeg value supplied or produced by round 2."
        in row["round_note"]
    )


def _v2_database(path):
    """A database at schema version 2, as released before is_best."""
    conn = db_api.connect(path)
    conn.execute("BEGIN IMMEDIATE")
    migrations.apply_migrations(conn, list(migrations.MIGRATIONS[:2]))
    conn.commit()
    return conn


def test_v0003_adds_and_backfills_is_best(tmp_path):
    conn = _v2_database(tmp_path / "nerd.sqlite")
    assert migrations.schema_version(conn) == 2
    assert "is_best" not in {row[1] for row in conn.execute("PRAGMA table_info(probe_tc_fit_runs)")}
    from tests.probe_seed import seed_metadata

    seed_metadata(conn)
    with conn:
        conn.execute(
            "INSERT INTO core_tasks (id, task_name, scope_kind, output_dir, label) "
            "VALUES (1, 'probe_timecourse', 'rg', '/o', 'a'), (2, 'probe_timecourse', 'rg', '/o', 'b')"
        )
        conn.executemany(
            "INSERT INTO probe_tc_fit_runs (id, fit_kind, task_id, rg_id, nt_id, valtype) "
            "VALUES (?, ?, ?, 7, ?, 'modrate')",
            [(1, FREE, 1, 1), (2, CONSTRAINED, 1, 1), (3, FREE, 2, 2), (4, GLOBAL, 1, 2), (5, CONSTRAINED, 2, 2)],
        )
        conn.executemany(
            "INSERT INTO probe_tc_fit_params (fit_run_id, param_name, param_numeric) VALUES (?, 'kobs', ?)",
            [(1, 0.1), (2, 0.2), (3, 0.3), (4, 0.4)],  # run 5 has no kobs
        )
    assert db_api.init_schema(conn) == [3]
    assert best_ids(conn) == [2, 3]
    assert {row[0] for row in conn.execute("SELECT site FROM v_probe_site_rates")} == {10, 11}
    conn.close()


def test_v0003_tolerates_an_existing_is_best_column(tmp_path):
    conn = _v2_database(tmp_path / "nerd.sqlite")
    conn.execute("ALTER TABLE probe_tc_fit_runs ADD COLUMN is_best INTEGER NOT NULL DEFAULT 0")
    conn.commit()
    assert db_api.init_schema(conn) == [3]
    conn.close()


def test_live_ddl_matches_a_migrated_database(tmp_path):
    migrated = fresh(tmp_path)
    live = sqlite3.connect(":memory:")
    for sql in schema.ALL_TABLES + schema.ALL_INDEXES:
        live.execute(sql)

    def layout(conn):
        tables = [
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "AND name NOT IN ('nerd_meta', 'meta_dictionary', 'meta_param_dictionary')"
            )
        ]
        return {
            table: [(row[1], row[2], row[3], row[4]) for row in conn.execute("PRAGMA table_info(%s)" % table)]
            for table in tables
        }

    def columns(conn):
        return {table: sorted(cols) for table, cols in layout(conn).items()}

    assert columns(migrated) == columns(live)
    indexes = lambda conn: {  # noqa: E731
        row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL"
        )
    }
    assert indexes(live) <= indexes(migrated)
    live.close()
    migrated.close()


def test_kobs_bounds_cover_large_finite_values(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn)
    run = fit(conn, t, FREE, 1, {"kobs": 1e300, "kappa": 1e301})
    assert best_ids(conn) == [run]
    assert math.isfinite(conn.execute("SELECT kobs_per_s FROM v_probe_site_rates").fetchone()[0])
