"""Stored fit parameters carry the parameter dictionary's units (nerd.steps.common.insert_params)."""

import sqlite3

import pytest

from nerd.steps.common import insert_params
from nerd.store.dictionary import param_units

from tests.helpers_read import FREE, RoundResult, fit_project, record_rounds, site_fit


def _units(conn, table, result_id="res_x", fit_index=1):
    return {row[0]: row[1] for row in conn.execute(
        "SELECT param_name, units FROM %s WHERE result_id = ? AND fit_index = ?" % table, (result_id, fit_index))}


@pytest.fixture
def params_table():
    """A bare table shaped like the stores' *_params tables, to call insert_params on."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE p (result_id TEXT, fit_index INTEGER, param_name TEXT, param_numeric REAL, "
                 "param_text TEXT, units TEXT, PRIMARY KEY (result_id, fit_index, param_name))")
    yield conn
    conn.close()


def test_recorded_timecourse_params_carry_units(tmp_path):
    project = fit_project(tmp_path)
    recorded = record_rounds(project["root"], [RoundResult(FREE, "completed", per_nt=(
        site_fit(1, kobs=0.01, log_kobs=-4.6, kappa=2.0),))])
    conn = sqlite3.connect(project["root"] / ".nerd" / "results" / "ekc.sqlite")
    try:
        (fit_index,) = conn.execute("SELECT fit_index FROM timecourse_fits WHERE result_id = ? AND site = 1",
                                    (recorded.result_id,)).fetchone()
        units = _units(conn, "timecourse_params", recorded.result_id, fit_index)
    finally:
        conn.close()
    assert {k: units[k] for k in ("kobs", "log_kobs", "kappa", "status")} == {
        "kobs": "1/s", "log_kobs": "ln(1/s)", "kappa": "dimensionless", "status": None}


def test_caller_supplied_units_win(params_table):
    insert_params(params_table, "p", "res_x", 1, [
        {"param_name": "kobs", "param_numeric": 0.01},
        {"param_name": "kdeg", "param_numeric": 0.001, "units": "1/min"},
        {"param_name": "status", "param_text": "ok"},
    ], "timecourse")
    assert _units(params_table, "p") == {"kobs": "1/s", "kdeg": "1/min", "status": None}


def test_tempgrad_units_follow_fit_kind(params_table):
    entries = [{"param_name": "slope", "param_numeric": -5000.0}, {"param_name": "g", "param_numeric": 45.0},
               {"param_name": "diag:chisq", "param_numeric": 1.0}]
    insert_params(params_table, "p", "res_x", 1, entries, "tempgrad.arrhenius")
    insert_params(params_table, "p", "res_x", 2, entries, "tempgrad.two_state_melt")
    assert _units(params_table, "p", fit_index=1) == {"slope": "K", "g": None, "diag:chisq": None}
    assert _units(params_table, "p", fit_index=2) == {"slope": None, "g": "°C", "diag:chisq": None}


def test_nmr_units_follow_plugin(params_table):
    entries = [{"param_name": "k_value", "param_numeric": 1e-3}, {"param_name": "k_error", "param_numeric": 1e-5},
               {"param_name": "amplitude", "param_numeric": 3.0}]
    insert_params(params_table, "p", "res_x", 1, entries, "nmr.lmfit_deg")
    insert_params(params_table, "p", "res_x", 2, entries, "nmr.ode_lsq_ntp_add")
    assert _units(params_table, "p", fit_index=1) == {"k_value": "1/s", "k_error": "1/s", "amplitude": None}
    assert _units(params_table, "p", fit_index=2) == {"k_value": "1/(M·s)", "k_error": "1/(M·s)", "amplitude": None}
    assert param_units(None, "k_value") is None and param_units("nmr.unknown", "k_value") is None
