"""record_*_fit_params fill the units column from the parameter dictionary."""

import pytest

from nerd.db import api as db_api


@pytest.fixture
def conn(tmp_path):
    connection = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(connection)
    yield connection
    connection.close()


def _units(conn, table, fit_run_id):
    return {
        row[0]: row[1]
        for row in conn.execute(
            "SELECT param_name, units FROM %s WHERE fit_run_id = ?" % table, (fit_run_id,)
        )
    }


def _task(conn):
    return db_api.begin_task(conn, "test", "global", None, "local", "/tmp", "t", None)


def test_probe_tc_units(conn):
    run = db_api.begin_probe_tc_fit_run(conn, fit_kind="round1_free", rg_id=None, nt_id=None)
    db_api.record_probe_tc_fit_params(conn, fit_run_id=run, entries=[
        {"param_name": "kobs", "param_numeric": 0.01},
        {"param_name": "log_kobs", "param_numeric": -4.6},
        {"param_name": "kappa", "param_numeric": 2.0},
        {"param_name": "status", "param_text": "ok"},
        {"param_name": "kdeg", "param_numeric": 0.001, "units": "1/min"},
    ])
    assert _units(conn, "probe_tc_fit_params", run) == {
        "kobs": "1/s",
        "log_kobs": "ln(1/s)",
        "kappa": "dimensionless",
        "status": None,
        "kdeg": "1/min",  # caller-supplied units win
    }


def test_tempgrad_units_follow_fit_kind(conn):
    arr = db_api.begin_tempgrad_fit_run(conn, fit_kind="arrhenius")
    two = db_api.begin_tempgrad_fit_run(conn, fit_kind="two_state_melt")
    entries = [
        {"param_name": "slope", "param_numeric": -5000.0},
        {"param_name": "g", "param_numeric": 45.0},
        {"param_name": "diag:chisq", "param_numeric": 1.0},
    ]
    db_api.record_tempgrad_fit_params(conn, fit_run_id=arr, entries=entries)
    db_api.record_tempgrad_fit_params(conn, fit_run_id=two, entries=entries)
    assert _units(conn, "tempgrad_fit_params", arr) == {"slope": "K", "g": None, "diag:chisq": None}
    assert _units(conn, "tempgrad_fit_params", two) == {"slope": None, "g": "°C", "diag:chisq": None}


def test_nmr_units_follow_plugin(conn):
    task = _task(conn)
    conn.execute(
        "INSERT INTO meta_buffers (id, name, pH, composition, disp_name) VALUES (1, 'b', 7, 'x', 'b')"
    )
    conn.execute(
        """INSERT INTO nmr_reactions (id, reaction_type, temperature, replicate, num_scans,
            time_per_read, total_kinetic_reads, total_kinetic_time, probe, probe_conc,
            probe_solvent, substrate, substrate_conc, buffer_id, nmr_machine, kinetic_data_dir)
           VALUES (1, 'deg', 25, 1, 8, 1.0, 10, 100, 'dms', 0.01, 'etoh', 'none', 0, 1, 'm', '/d')"""
    )
    conn.commit()
    deg = db_api.begin_nmr_fit_run(conn, task_id=task, nmr_reaction_id=1, plugin="lmfit_deg",
                                   params={}, model=None, species=None)
    add = db_api.begin_nmr_fit_run(conn, task_id=task, nmr_reaction_id=1, plugin="ode_lsq_ntp_add",
                                   params={}, model=None, species=None)
    entries = [{"param_name": "k_value", "param_numeric": 1e-3},
               {"param_name": "k_error", "param_numeric": 1e-5},
               {"param_name": "amplitude", "param_numeric": 3.0}]
    db_api.record_nmr_fit_params(conn, fit_run_id=deg, entries=entries)
    db_api.record_nmr_fit_params(conn, fit_run_id=add, entries=entries)
    assert _units(conn, "nmr_fit_params", deg) == {"k_value": "1/s", "k_error": "1/s", "amplitude": None}
    assert _units(conn, "nmr_fit_params", add) == {
        "k_value": "1/(M·s)", "k_error": "1/(M·s)", "amplitude": None,
    }
