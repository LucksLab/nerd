"""The canonical v_* views."""

from __future__ import annotations

import math

import pytest

from nerd.db import api as db_api
from nerd.db.views import DROPPED_VIEWS
from tests.probe_seed import CONSTRAINED, FREE, PROFILED, fit, fresh, rates, task


def _objects(conn, kind):
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = ?", (kind,))}


def test_old_views_are_dropped_and_new_views_exist(tmp_path):
    conn = fresh(tmp_path)
    views = _objects(conn, "view")
    assert views == {"v_probe_site_rates", "v_probe_modrates", "v_nmr_rates", "v_tempgrad_fits"}
    assert not views & set(DROPPED_VIEWS)


def test_probe_site_rates_has_best_fit_round_and_shared_kdeg(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn)
    fit(conn, t, FREE, 1, rates(0.1, 0.1))
    fit(conn, t, PROFILED, None, {"kdeg": 0.2, "log_kdeg": math.log(0.2), "log_kdeg_err": 0.25},
        text={"status": "completed"})
    constrained = rates(0.4, 0.2, r2=0.98, kobs_err=0.1)
    del constrained["kdeg"]  # the constrained site row lacks kdeg; the round row has it
    fit(conn, t, CONSTRAINED, 1, constrained)
    fit(conn, t, FREE, 2, rates(0.3, 0.1))
    db_api.update_probe_tc_best(conn, 7)

    rows = {row["site"]: dict(row) for row in conn.execute("SELECT * FROM v_probe_site_rates")}
    assert set(rows) == {10, 11}
    site = rows[10]
    assert site["best_fit_kind"] == CONSTRAINED
    assert site["best_round"] == "constrained"
    assert site["reached_constrained"] == 1
    assert site["round_note"] is None
    assert site["kobs_per_s"] == pytest.approx(0.4)
    assert site["ln_kobs"] == pytest.approx(math.log(0.4))
    assert site["kobs_err_per_s"] == pytest.approx(0.04)
    assert site["kdeg_per_s"] == pytest.approx(0.2)
    assert site["kdeg_err_per_s"] == pytest.approx(0.05)
    assert site["kappa"] == pytest.approx(2.0)
    assert site["r2"] == pytest.approx(0.98)
    assert site["temperature_c"] == 37.0
    assert site["probe_conc_m"] == 0.1
    assert site["construct"] == "WT construct"
    assert site["buffer"] == "Tris pH 8"
    assert site["rate_parameterization"] == "kappa_kobs"
    assert rows[11]["best_round"] == "free"
    assert rows[11]["reached_constrained"] == 0


def test_probe_site_rates_converts_legacy_kappa_named_kobs(tmp_path):
    conn = fresh(tmp_path)
    fit(conn, None, FREE, 1, {"kobs": 2.0, "log_kobs": math.log(2.0), "kdeg": 0.1, "log_kdeg": math.log(0.1)})
    row = conn.execute("SELECT * FROM v_probe_site_rates").fetchone()
    assert row["rate_parameterization"] == "legacy_kappa_as_kobs"
    assert row["kappa"] == 2.0
    assert row["kobs_per_s"] == pytest.approx(0.2)
    assert row["ln_kobs"] == pytest.approx(math.log(0.2))


def test_probe_modrates_uses_the_latest_run_per_sample(tmp_path):
    conn = fresh(tmp_path)
    with conn:
        conn.execute(
            "INSERT INTO probe_fmod_runs (id, software_name, software_version, run_args, run_datetime, output_dir, s_id) "
            "VALUES (1, 'sm', '1', '', '2026-01-01', '/old', 1), (2, 'sm', '1', '', '2026-01-02', '/new', 1), "
            "(3, 'sm', '1', '', '2026-01-02', '/b', 2)"
        )
        conn.execute(
            "INSERT INTO probe_fmod_values (nt_id, fmod_run_id, rxn_id, valtype, fmod_val, read_depth) "
            "VALUES (1, 1, 1, 'modrate', 0.1, 100), (1, 2, 1, 'modrate', 0.2, 200), (2, 3, 2, 'modrate', 0.3, 300)"
        )
    rows = [dict(row) for row in conn.execute("SELECT * FROM v_probe_modrates ORDER BY sample_name")]
    assert [(r["sample_name"], r["fmod_run_id"], r["fmod"], r["read_depth"]) for r in rows] == [
        ("sample-a", 2, 0.2, 200), ("sample-b", 3, 0.3, 300),
    ]
    assert rows[1]["reaction_time_s"] == 30.0
    assert rows[1]["temperature_c"] == 37.0
    assert rows[1]["rg_label"] == "rg-seven"


def test_nmr_rates_uses_the_latest_completed_run(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn, "nmr_kinetic_fit")
    with conn:
        conn.execute(
            "INSERT INTO nmr_reactions (id, reaction_type, temperature, replicate, num_scans, time_per_read, "
            "total_kinetic_reads, total_kinetic_time, probe, probe_conc, probe_solvent, substrate, "
            "substrate_conc, buffer_id, nmr_machine, kinetic_data_dir) "
            "VALUES (1, 'deg', 25, 1, 8, 10, 10, 100, 'DMS', 0.05, 'EtOH', 'none', 0, 1, 'nmr', '/k')"
        )
    runs = []
    for status, k in (("completed", 1e-3), ("completed", 2e-3), ("failed", 9.0)):
        run = db_api.begin_nmr_fit_run(conn, task_id=t, nmr_reaction_id=1, plugin="lmfit_deg",
                                       model="exp", species="dms")
        db_api.record_nmr_fit_params(conn, fit_run_id=run, entries=[
            {"param_name": "k_value", "param_numeric": k},
            {"param_name": "k_error", "param_numeric": k / 10},
        ])
        db_api.finish_nmr_fit_run(conn, run, status=status)
        runs.append(run)
    rows = [dict(row) for row in conn.execute("SELECT * FROM v_nmr_rates")]
    assert len(rows) == 1
    assert rows[0]["fit_run_id"] == runs[1]
    assert rows[0]["k_value"] == pytest.approx(2e-3)
    assert rows[0]["k_units"] == "1/s"
    assert rows[0]["temperature_c"] == 25


def test_tempgrad_fits_uses_the_latest_run_per_target(tmp_path):
    conn = fresh(tmp_path)
    t = task(conn, "tempgrad_fit")

    def run(kind, label, values):
        run_id = db_api.begin_tempgrad_fit_run(
            conn, fit_kind=kind, task_id=t, scope_kind="global", scope_id=None,
            data_source="probe_tc", target_label=label, rg_id=None, tg_id=None, nt_id=1,
        )
        db_api.record_tempgrad_fit_params(conn, fit_run_id=run_id, entries=[
            {"param_name": k, "param_numeric": v} for k, v in values.items()
        ])
        return run_id

    run("arrhenius", "A10", {"activation_energy_kcal_per_mol": 10.0, "slope": -5000.0})
    newest = run("arrhenius", "A10", {"activation_energy_kcal_per_mol": 12.0, "slope": -6000.0,
                                      "intercept": 3.0, "diag:r2": 0.9})
    melt = run("two_state_melt", "A10", {"f": 50.0, "g": 45.0, "g_err": 0.5})
    rows = {row["fit_run_id"]: dict(row) for row in conn.execute("SELECT * FROM v_tempgrad_fits")}
    assert set(rows) == {newest, melt}
    assert rows[newest]["ea_kcal_per_mol"] == 12.0
    assert rows[newest]["slope_k"] == -6000.0
    assert rows[newest]["intercept_ln_per_s"] == 3.0
    assert rows[newest]["r2"] == 0.9
    assert rows[newest]["tm_c"] is None
    assert rows[melt]["dh_kcal_per_mol"] == 50.0
    assert rows[melt]["tm_c"] == 45.0
    assert rows[melt]["tm_err_c"] == 0.5
    assert rows[melt]["site"] == 10
