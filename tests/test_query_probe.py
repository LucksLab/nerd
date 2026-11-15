"""nerd.query.probe: the export and the web UI read the same best fit."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest

from nerd.db import api as db_api
from nerd.exporting import PROBE_TIMECOURSE_COLUMNS, probe_timecourse_rows
from nerd.query.probe import QueryError, complete_rates, mut_count_rows
from nerd.webui.analysis import kinetic_rates, timecourse_data
from tests.probe_seed import CONSTRAINED, FREE, GLOBAL, fit, fresh, rates, task

LEGACY_FIXTURE = Path(__file__).parent / "data" / "legacy_v0.sqlite"


@pytest.fixture
def mixed(tmp_path):
    """Site 10 reached constrained in task 1; site 11 only free in a newer task 2."""
    conn = fresh(tmp_path)
    first = task(conn)
    fit(conn, first, FREE, 1, rates(0.1, 0.1))
    fit(conn, first, GLOBAL, None, {"kdeg": 0.2, "log_kdeg": math.log(0.2), "log_kdeg_err": 0.1},
        text={"status": "completed"})
    fit(conn, first, CONSTRAINED, 1, rates(0.4, 0.2, r2=0.97, kobs_err=0.05))
    fit(conn, first, CONSTRAINED, 2, rates(0.5, 0.2))
    second = task(conn)
    fit(conn, second, FREE, 2, rates(0.3, 0.1, r2=0.8))
    fit(conn, second, CONSTRAINED, 2, {}, text={"diag:status": "failed", "diag:reason": "no kdeg"})
    db_api.update_probe_tc_best(conn, 7)
    yield conn, first, second
    conn.close()


def test_export_has_round_columns(mixed):
    conn, _, _ = mixed
    rows = probe_timecourse_rows(conn, rg_ids=[7])
    assert [list(row) for row in rows] == [PROBE_TIMECOURSE_COLUMNS] * 2
    by_site = {row["site"]: row for row in rows}
    assert by_site[10]["best_round"] == "constrained"
    assert by_site[10]["reached_constrained"] == 1
    assert by_site[10]["round_note"] is None
    assert by_site[11]["best_fit_kind"] == FREE
    assert by_site[11]["best_round"] == "free"
    assert by_site[11]["reached_constrained"] == 0
    assert by_site[11]["round_note"] == "round3_constrained: site fit failed - no kdeg"
    assert by_site[11]["kobs"] == pytest.approx(0.3)


def test_task_export_keeps_that_tasks_own_best_fit(mixed):
    conn, first, second = mixed
    older = {row["site"]: row for row in probe_timecourse_rows(conn, task_id=first)}
    assert older[11]["best_round"] == "constrained"
    assert older[11]["kobs"] == pytest.approx(0.5)
    newer = probe_timecourse_rows(conn, task_id=second)
    assert [(row["site"], row["best_round"]) for row in newer] == [(11, "free")]


def test_webui_and_export_agree(mixed):
    conn, _, _ = mixed
    exported = {row["site"]: row for row in probe_timecourse_rows(conn, all_results=True)}
    shown = {row["site"]: row for row in kinetic_rates(conn, [7], "modrate")["values"]}
    assert set(exported) == set(shown) == {10, 11}
    for site, row in exported.items():
        ui = shown[site]
        assert ui["kobs"] == pytest.approx(row["kobs"])
        assert ui["kappa"] == pytest.approx(row["kappa"])
        assert ui["kdeg"] == pytest.approx(row["kdeg"])
        assert ui["r2"] == pytest.approx(row["r2"])
        assert ui["fit_kind"] == row["best_fit_kind"]
        assert ui["best_round"] == row["best_round"]
        assert ui["reached_constrained"] == row["reached_constrained"]
        assert ui["round_note"] == row["round_note"]


def test_webui_timecourse_fit_without_fmod0_has_rates_but_no_curve(mixed):
    conn, _, _ = mixed
    with conn:
        conn.execute(
            "INSERT INTO probe_fmod_runs (id, software_name, software_version, run_args, run_datetime, output_dir, s_id) "
            "VALUES (1, 'sm', '1', '', '2026-01-01', '/a', 1), (2, 'sm', '1', '', '2026-01-01', '/b', 2)"
        )
        conn.execute(
            "INSERT INTO probe_fmod_values (nt_id, fmod_run_id, rxn_id, valtype, fmod_val, read_depth) "
            "VALUES (1, 1, 1, 'modrate', 0.01, 100), (1, 2, 2, 'modrate', 0.2, 100), "
            "(2, 1, 1, 'modrate', 0.01, 100), (2, 2, 2, 'modrate', 0.2, 100)"
        )
        conn.execute(
            "DELETE FROM probe_tc_fit_params WHERE param_name = 'log_fmod0' AND fit_run_id IN "
            "(SELECT id FROM probe_tc_fit_runs WHERE is_best = 1 AND nt_id = 2)"
        )
    series = {item["site"]: item for item in timecourse_data(conn, 7, [1, 2], "modrate")["series"]}
    assert len(series[10]["fit"]["curve"]) == 200
    assert series[10]["fit"]["reached_constrained"] == 1
    assert series[11]["fit"]["curve"] == []
    assert series[11]["fit"]["kobs"] == pytest.approx(0.3)
    assert series[11]["fit"]["best_round"] == "free"


def test_legacy_rows_get_hypot_errors():
    row = complete_rates({
        "rate_parameterization": "legacy_kappa_as_kobs", "kappa": 2.0, "ln_kappa_err": 0.3,
        "kdeg_per_s": 0.1, "ln_kdeg_err": 0.4, "kobs_per_s": 0.2, "ln_kobs_err": None,
        "kobs_err_per_s": None,
    })
    assert row["ln_kobs_err"] == pytest.approx(0.5)
    assert row["kobs_err_per_s"] == pytest.approx(0.1)


def test_queries_refuse_an_unmigrated_database(tmp_path):
    path = tmp_path / "nerd.sqlite"
    shutil.copy(LEGACY_FIXTURE, path)
    conn = db_api.connect(path, read_only=True)
    with pytest.raises(QueryError, match="nerd db migrate"):
        probe_timecourse_rows(conn, all_results=True)
    with pytest.raises(QueryError, match="nerd db migrate"):
        mut_count_rows(conn, all_samples=True)
    conn.close()
