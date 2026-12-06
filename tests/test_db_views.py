"""The value views' columns, from fits stored in the results files (0.2's v_* view tests, on the 0.3 stores)."""

from __future__ import annotations

import math

import pytest

from nerd.read import complete_rates, open_project_reader, select_rows
from nerd.steps.common import insert_params
from nerd.store.connect import open_store, transaction

from tests.helpers_read import CONSTRAINED, FREE, GLOBAL, RoundResult, fit_project, record_rounds, site_fit
from tests.read_helpers import copy_project, demo_project


def test_site_rates_carry_errors_the_shared_kdeg_and_conditions(tmp_path):
    project = fit_project(tmp_path)
    record_rounds(project["root"], [
        RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=0.1), site_fit(2, kobs=0.3))),
        RoundResult(GLOBAL, "completed", global_params={"kdeg": 0.2, "kdeg_err": 0.05}),
        RoundResult(CONSTRAINED, "completed", per_nt=(site_fit(
            1, kobs=0.4, kobs_err=0.04, kappa=2.0, kappa_err=0.16, diagnostics={"r2": 0.98, "chisq": 0.03}),)),
    ])
    conn = open_project_reader(project["root"])
    try:
        rows = {row["site"]: complete_rates(row) for row in select_rows(conn, "v_timecourse_rates")}
    finally:
        conn.close()
    assert set(rows) == {1, 2}
    site = rows[1]
    assert (site["best_fit_kind"], site["best_round"], site["reached_constrained"], site["round_note"]) == (
        CONSTRAINED, "constrained", 1, None)
    assert site["kobs_per_s"] == pytest.approx(0.4) and site["ln_kobs"] == pytest.approx(math.log(0.4))
    assert site["kobs_err_per_s"] == pytest.approx(0.04)
    # kdeg is the group's, from the result's group-level row that has a kdeg error.
    assert site["kdeg_per_s"] == pytest.approx(0.2) and site["kdeg_err_per_s"] == pytest.approx(0.05)
    assert (site["kappa"], site["kappa_err"], site["r2"], site["chisq"]) == pytest.approx((2.0, 0.16, 0.98, 0.03))
    assert (site["rg_label"], site["construct"], site["buffer"], site["temperature_c"], site["base"]) == (
        "WT_25C_rep1", "tiny", "pH6.5_A", 25.0, "A")
    assert site["probe"] == "dms" and site["probe_concentration_m"] == pytest.approx(0.015852692)
    assert (rows[2]["best_round"], rows[2]["reached_constrained"]) == ("free", 0)


@pytest.fixture
def demo_copy(tmp_path_factory, tmp_path):
    return copy_project(demo_project(tmp_path_factory), tmp_path)


def test_tempgrad_fits_show_arrhenius_and_two_state_columns(demo_copy):
    result_id = demo_copy.results["ekc_tempgrad"]
    # Add a two-state fit to the stored series (the engines' own fits are tested in test_steps_tempgrad).
    conn = open_store(demo_copy.nerd_dir / "results" / "ekc.sqlite", "results", owner="ekc")
    try:
        last = conn.execute("SELECT MAX(fit_index) FROM tempgrad_fits WHERE result_id = ?", (result_id,)).fetchone()[0]
        source, target, site = conn.execute(
            "SELECT data_source, target_label, site FROM tempgrad_fits WHERE result_id = ? AND fit_kind = 'arrhenius' "
            "ORDER BY fit_index LIMIT 1", (result_id,)).fetchone()
        with transaction(conn):
            conn.execute("INSERT INTO tempgrad_fits (result_id, fit_index, fit_kind, data_source, target_label, site) "
                         "VALUES (?, ?, 'two_state_melt', ?, ?, ?)", (result_id, last + 1, source, target, site))
            insert_params(conn, "tempgrad_params", result_id, last + 1, [
                {"param_name": "f", "param_numeric": 50.0}, {"param_name": "f_err", "param_numeric": 2.0},
                {"param_name": "g", "param_numeric": 45.0}, {"param_name": "g_err", "param_numeric": 0.5},
                {"param_name": "diag:r2", "param_numeric": 0.9}], "tempgrad.two_state_melt")
    finally:
        conn.close()
    reader = open_project_reader(demo_copy.root)
    try:
        rows = select_rows(reader, "v_tempgrad_fits", order_by="fit_index")
    finally:
        reader.close()
    melt = [r for r in rows if r["fit_kind"] == "two_state_melt"]
    assert [(r["dh_kcal_per_mol"], r["dh_err_kcal_per_mol"], r["tm_c"], r["tm_err_c"], r["r2"], r["site"])
            for r in melt] == [(50.0, 2.0, 45.0, 0.5, 0.9, site)]
    assert melt[0]["ea_kcal_per_mol"] is None and melt[0]["slope_k"] is None
    arrhenius = [r for r in rows if r["fit_kind"] == "arrhenius"]
    assert len(arrhenius) == 6 and all(r["result_id"] == result_id for r in arrhenius)
    assert all(r["ea_kcal_per_mol"] > 0 and r["slope_k"] < 0 and r["tm_c"] is None and r["dh_kcal_per_mol"] is None
               for r in arrhenius)
    # Ea follows from the slope: Ea = -slope * R (kcal/mol).
    first = arrhenius[0]
    assert first["ea_kcal_per_mol"] == pytest.approx(-first["slope_k"] * 1.987204e-3, rel=1e-3)
