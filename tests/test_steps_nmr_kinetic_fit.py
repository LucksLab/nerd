"""The nmr_kinetic_fit step: one result per NMR reaction, with the demo's degradation traces."""

import pytest

from nerd.errors import ConfigError, SelectionError
from nerd.steps import nmr_kinetic_fit as nk
from nerd.store import results as R
from nerd.store.dictionary import param_units

from tests.steps_helpers import NMR_DEG, Project

TRACES = {25.0: "dms_schwalbe_25C_rep1.csv", 30.0: "dms_schwalbe_30C_rep1.csv", 37.0: "dms_schwalbe_37C_rep1.csv"}


@pytest.fixture
def project(tmp_path):
    proj = Project(tmp_path / "proj")
    proj.reactions = {t: proj.add_nmr_reaction(t, 1, NMR_DEG / name) for t, name in TRACES.items()}
    yield proj
    proj.close()


def test_each_reaction_is_fitted_and_recorded(project, tmp_path):
    with project.workspace() as ws:
        units = nk.select_nmr_kinetic_fit(ws, fit_type="degradation")
        assert [u.subject_id for u in units] == list(project.reactions.values())
        assert units[0].settings == {"fit_type": "degradation", "plugin": "lmfit_deg", "plugin_options": {},
                                     "species": "dms", "model": "lmfit_deg",
                                     "trace_roles": {"decay_trace": "decay_trace"}}
        recorded = [nk.record_nmr_kinetic_fit(ws, unit, nk.run_nmr_fit(unit, tmp_path / "work")) for unit in units]
        assert [r.status for r in recorded] == ["completed"] * 3
        assert (tmp_path / "work" / "inputs" / ("reaction_%s" % units[0].subject_id) / "decay_trace.csv").is_file()

        conn = ws.results.connection_of("ekc")
        ks = []
        for unit, rec in zip(units, recorded):
            result = R.get_result(conn, rec.result_id)
            assert result.uses == (R.Use("nmr_reaction", unit.subject_id, ""),)
            fit = conn.execute("SELECT plugin, model, species, status FROM nmr_fits WHERE result_id = ? "
                               "AND fit_index = 1", (rec.result_id,)).fetchone()
            assert tuple(fit) == ("lmfit_deg", "lmfit_deg", "dms", "completed")
            k, units_ = conn.execute("SELECT param_numeric, units FROM nmr_params WHERE result_id = ? "
                                     "AND param_name = 'k_value'", (rec.result_id,)).fetchone()
            assert k > 0 and units_ == param_units("nmr.lmfit_deg", "k_value")
            ks.append(k)
            checks = {row[0] for row in conn.execute("SELECT check_name FROM result_qc WHERE result_id = ?",
                                                     (rec.result_id,))}
            assert checks == {"fit_r2", "k_rel_error"}
        assert ks == sorted(ks)  # DMS degrades faster when warmer

        again = nk.select_nmr_kinetic_fit(ws, fit_type="degradation", reactions=[units[0].subject_id])[0]
        assert again.existing.id == recorded[0].result_id
        assert nk.record_nmr_kinetic_fit(ws, again, nk.run_nmr_fit(again, tmp_path / "w2")).cached is True


def test_a_missing_trace_is_a_failed_result(project, tmp_path):
    reaction = project.reactions[30.0]
    project.conn.execute("UPDATE nmr_trace_files SET path = ? WHERE nmr_reaction_id = ?",
                         (str(tmp_path / "gone.csv"), reaction))
    project.conn.commit()
    with project.workspace() as ws:
        unit = nk.select_nmr_kinetic_fit(ws, fit_type="degradation", reactions=[reaction])[0]
        try:
            fit, error = nk.run_nmr_fit(unit, tmp_path / "work"), None
        except FileNotFoundError as exc:
            fit, error = None, str(exc)
        rec = nk.record_nmr_kinetic_fit(ws, unit, fit, error=error)
        assert rec.status == "failed" and "gone.csv" in rec.message


def test_selection_errors(project):
    with project.workspace() as ws:
        with pytest.raises(ConfigError, match="fit_type must be degradation or adduction"):
            nk.select_nmr_kinetic_fit(ws, fit_type="decay")
        with pytest.raises(SelectionError, match="is a deg reaction, not add"):
            nk.select_nmr_kinetic_fit(ws, fit_type="adduction", reactions=[project.reactions[25.0]])
        with pytest.raises(SelectionError, match="No add NMR reactions"):
            nk.select_nmr_kinetic_fit(ws, fit_type="adduction")
        with pytest.raises(ConfigError, match="Unknown NMR fit plugin 'lmfit_dg'. Did you mean 'lmfit_deg'"):
            nk.select_nmr_kinetic_fit(ws, fit_type="degradation", plugin="lmfit_dg")
        by_folder = nk.select_nmr_kinetic_fit(ws, fit_type="degradation", reactions=["dms_schwalbe_30C_rep1"])
        assert [u.subject_id for u in by_folder] == [project.reactions[30.0]]
