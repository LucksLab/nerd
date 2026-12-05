"""The tempgrad step: one result per temperature series, from three sources."""

import math

import pytest

from nerd.errors import ConfigError, SelectionError
from nerd.steps import nmr_kinetic_fit as nk
from nerd.steps import tempgrad as tg
from nerd.steps import timecourse as tc
from nerd.store import results as R

from tests.steps_helpers import NMR_DEG, Project, count, time_course

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture
def project(tmp_path):
    proj = Project(tmp_path / "proj")
    yield proj
    proj.close()


def _record(ws, unit, **kwargs):
    return tg.record_tempgrad(ws, unit, tg.run_tempgrad(unit), **kwargs)


def _rows(ws, result_id):
    return [tuple(r) for r in ws.results.connection_of("ekc").execute(
        "SELECT fit_kind, data_source, target_label, site FROM tempgrad_fits WHERE result_id = ? "
        "ORDER BY fit_index", (result_id,))]


# ---------------------------------------------------------------------------
# Series key
# ---------------------------------------------------------------------------

def test_the_series_key_is_readable_and_deterministic():
    base = {"construct": "4U_wt=con_0123456789abcdef", "buffer_id": "buf_schwalbe-bistris",
            "probe_id": "prb_dms", "probe_concentration_m": 0.015852692, "rt_protocol": "MRT",
            "additives": [["add_mg", 10.0, "mM"], ["add_ade", 0.5, "mM"]], "replicates": [2, 1, 2],
            "temperatures": [45.0, 25.0, 37.0, 37.0]}
    assert tg.series_key("timecourse", base) == (
        "timecourse|4U_wt=con_0123456789abcdef|buf_schwalbe-bistris|prb_dms@0.0158527M|MRT|"
        "add_ade@0.5mM+add_mg@10mM|rep1+2|25,37,45C")
    assert tg.series_key("endpoint", dict(base, additives=[], reaction_time_s=600.0, rt_protocol="a|b")) == (
        "endpoint|4U_wt=con_0123456789abcdef|buf_schwalbe-bistris|prb_dms@0.0158527M|a/b|-|t600s|rep1+2|"
        "25,37,45C")
    nmr = {"reaction_type": "deg", "substrate": "none", "substrate_concentration_m": 0.0,
           "buffer_id": "buf_schwalbe-bistris", "probe_id": "prb_dms", "probe_concentration_m": 0.01585,
           "additives": [], "replicates": [1], "temperatures": [25.0, 30.5]}
    assert tg.series_key("nmr", nmr) == "nmr|deg|none@0M|buf_schwalbe-bistris|prb_dms@0.01585M|-|rep1|25,30.5C"
    # The same conditions over another set of temperatures are another series.
    assert tg.series_key("nmr", dict(nmr, temperatures=[25.0, 37.0])) != tg.series_key("nmr", nmr)


# ---------------------------------------------------------------------------
# Timecourse source
# ---------------------------------------------------------------------------

def _timecourse_series(project, ws, tmp_path, temps=(30, 37, 45, 55)):
    groups = [time_course(project, "tc%d" % t, float(t)) for t in temps]
    for g in groups:
        count(ws, g["samples"], g["rates"], tmp_path)
    fitted = {}
    for unit in tc.select_timecourse(ws, reaction_groups=[g["label"] for g in groups]):
        fitted[unit.subject_id] = tc.record_timecourse(ws, unit, tc.run_timecourse(unit))
    return groups, fitted


def test_timecourse_points_are_the_latest_fits_with_overrides(project, tmp_path):
    with project.workspace() as ws:
        groups, fitted = _timecourse_series(project, ws, tmp_path)
        labels = [g["label"] for g in groups]
        unit = tg.select_tempgrad(ws, source="timecourse", reaction_groups=labels, fits=[{"mode": "arrhenius"}])
        assert unit.subject_kind == "series"
        assert unit.subject_id == ("timecourse|tiny=con_%s|buf_schwalbe-bistris|prb_dms@0.0158527M|MRT|-|rep1|"
                                   "30,37,45,55C" % project.tiny[4:])
        assert set(unit.uses) == {R.Use("result", fitted[g["id"]].result_id, "point:%d C" % g["temperature"])
                                  for g in groups}
        recorded = _record(ws, unit)
        assert recorded.status == "completed"
        rows = _rows(ws, recorded.result_id)
        assert rows[:2] == [("data", "timecourse_kobs", "timecourse_kobs|modrate|site1", 1),
                            ("data", "timecourse_kobs", "timecourse_kobs|modrate|site2", 2)]
        assert sum(1 for r in rows if r[0] == "arrhenius") == 12
        points = tg.stored_points(ws.results.connection_of("ekc"), recorded.result_id,
                                  "timecourse_kobs|modrate|site1")
        assert [p["temperature_c"] for p in points] == [30.0, 37.0, 45.0, 55.0]
        assert all(p["fit_kind"] == "round3_constrained" and p["value"] == p["kobs"] > 0 for p in points)
        ea = ws.results.connection_of("ekc").execute(
            "SELECT p.param_numeric, p.units FROM tempgrad_fits f JOIN tempgrad_params p USING (result_id, fit_index) "
            "WHERE f.result_id = ? AND f.fit_kind = 'arrhenius' AND f.site = 1 "
            "AND p.param_name = 'activation_energy_kcal_per_mol'", (recorded.result_id,)).fetchone()
        assert ea[0] > 0 and ea[1] == "kcal/mol"

        # A newer timecourse result of one group becomes that point; an override picks the older one.
        g37 = groups[1]
        newer = tc.select_timecourse(ws, reaction_groups=["tc37"], min_points=4)[0]
        newer_rec = tc.record_timecourse(ws, newer, tc.run_timecourse(newer))
        latest = tg.select_tempgrad(ws, source="timecourse", reaction_groups=labels, fits=[{"mode": "arrhenius"}])
        assert R.Use("result", newer_rec.result_id, "point:37 C") in latest.uses
        assert latest.subject_id == unit.subject_id
        pinned = tg.select_tempgrad(ws, source="timecourse", reaction_groups=labels, fits=[{"mode": "arrhenius"}],
                                    results={"tc37": fitted[g37["id"]].result_id})
        assert pinned.uses == unit.uses and pinned.existing.id == recorded.result_id
        assert _record(ws, pinned).cached is True
        assert _record(ws, latest).version == 2


def test_other_temperatures_make_another_series(project, tmp_path):
    with project.workspace() as ws:
        groups, _ = _timecourse_series(project, ws, tmp_path)
        labels = [g["label"] for g in groups]
        four = tg.select_tempgrad(ws, source="timecourse", reaction_groups=labels, fits=[{"mode": "arrhenius"}])
        three = tg.select_tempgrad(ws, source="timecourse", reaction_groups=labels[:3], fits=[{"mode": "arrhenius"}])
        assert three.subject_id.endswith("|30,37,45C") and four.subject_id.endswith("|30,37,45,55C")
        assert _record(ws, three).version == 1 and _record(ws, four).version == 1


def test_a_series_needs_one_set_of_conditions(project, tmp_path):
    with project.workspace() as ws:
        a = time_course(project, "tc30", 30.0)
        b = time_course(project, "tc45", 45.0, rt="SSII")
        count(ws, a["samples"] + b["samples"], {**a["rates"], **b["rates"]}, tmp_path)
        with pytest.raises(SelectionError, match="differ in RT protocol \\(MRT, SSII\\)"):
            tg.select_tempgrad(ws, source="timecourse", reaction_groups=["tc30", "tc45"],
                               fits=[{"mode": "arrhenius"}])
        time_course(project, "tc50", 50.0)
        with pytest.raises(SelectionError, match="Reaction group tc30 has no completed timecourse result"):
            tg.select_tempgrad(ws, source="timecourse", reaction_groups=["tc30", "tc50"],
                               fits=[{"mode": "arrhenius"}])
        with pytest.raises(ConfigError, match="needs a fit"):
            tg.select_tempgrad(ws, source="timecourse", reaction_groups=["tc30", "tc45"])
        with pytest.raises(ConfigError, match="exclude applies to endpoint series"):
            tg.select_tempgrad(ws, source="timecourse", reaction_groups=["tc30", "tc45"], exclude=["x"],
                               fits=[{"mode": "arrhenius"}])


# ---------------------------------------------------------------------------
# Endpoint source
# ---------------------------------------------------------------------------

TEMPS = (25.0, 37.0, 45.0, 55.0)


def _endpoint_group(project, ws, tmp_path, *, controls=TEMPS, low_site_one=None):
    ids, rates = [], {}
    for t in TEMPS:
        sample = project.add_sample("ep_%d" % t, temperature=t, time_s=600.0)
        ids.append(sample)
        rates[sample] = [0.01 * (1 + t / 20.0) + 0.001 * i for i in range(12)]
        if low_site_one is not None and t == low_site_one:
            rates[sample][0] = 0.001  # below the background: no positive rate here
    for t in controls:
        control = project.add_sample("ep_%d_ctl" % t, temperature=t, treated=False)
        ids.append(control)
        rates[control] = [0.002 + 0.0001 * t] * 12
    group = project.add_group("melt", "temperature", ids, reaction_time_s=600.0)
    counted = count(ws, ids, rates, tmp_path)
    return group, ids, rates, counted


def test_endpoint_series_store_both_views_after_background_subtraction(project, tmp_path):
    with project.workspace() as ws:
        _, ids, rates, counted = _endpoint_group(project, ws, tmp_path)
        unit = tg.select_tempgrad(ws, source="endpoint", reaction_groups=["melt"])
        assert unit.subject_id.startswith("endpoint|tiny=") and "|t600s|rep1|25,37,45,55C" in unit.subject_id
        roles = sorted(u.role for u in unit.uses)
        assert roles == sorted(["point:%d C" % t for t in TEMPS] + ["background:%d C" % t for t in TEMPS])
        recorded = _record(ws, unit)
        rows = _rows(ws, recorded.result_id)
        assert {r[0] for r in rows} == {"data"}  # no fit unless asked
        assert {r[1] for r in rows} == {"endpoint_reactivity", "endpoint_rate"} and len(rows) == 24

        conn = ws.results.connection_of("ekc")
        treated, control = ids[1], ids[5]  # 37 C and its control
        fmod, background = rates[treated][2], rates[control][2]
        f = fmod - background
        reactivity = tg.stored_points(conn, recorded.result_id, "endpoint_reactivity|modrate|site3")
        rate = tg.stored_points(conn, recorded.result_id, "endpoint_rate|modrate|site3")
        at37 = [p for p in reactivity if p["temperature_c"] == 37.0][0]
        assert at37["value"] == pytest.approx(f) and at37["background"] == pytest.approx(background)
        assert at37["result_id"] == counted[treated].result_id
        assert at37["background_results"] == [counted[control].result_id]
        assert [p for p in rate if p["temperature_c"] == 37.0][0]["value"] == pytest.approx(-math.log(1 - f) / 600.0)

        fitted = tg.select_tempgrad(ws, source="endpoint", reaction_groups=["melt"],
                                    fits=[{"mode": "arrhenius", "view": "rate"}])
        assert fitted.subject_id == unit.subject_id and fitted.existing is None
        refit = _record(ws, fitted)
        assert refit.version == 2
        fit_rows = [r for r in _rows(ws, refit.result_id) if r[0] != "data"]
        assert {r[1] for r in fit_rows} == {"endpoint_rate"} and len(fit_rows) == 12

        both = tg.select_tempgrad(ws, source="endpoint", reaction_groups=["melt"],
                                  fits=[{"mode": "two_state_melt", "view": "endpoint_reactivity"},
                                        {"mode": "arrhenius", "view": "rate"}])
        kinds = {(r[0], r[1]) for r in _rows(ws, _record(ws, both).result_id) if r[0] != "data"}
        assert kinds == {("two_state_melt", "endpoint_reactivity"), ("arrhenius", "endpoint_rate")}
        with pytest.raises(ConfigError, match="needs a view: endpoint_reactivity or endpoint_rate"):
            tg.select_tempgrad(ws, source="endpoint", reaction_groups=["melt"], fits=[{"mode": "arrhenius"}])


def test_one_control_serves_every_temperature_and_exclusion_is_recorded(project, tmp_path):
    with project.workspace() as ws:
        _, ids, rates, counted = _endpoint_group(project, ws, tmp_path, controls=(25.0,))
        unit = tg.select_tempgrad(ws, source="endpoint", reaction_groups=["melt"], exclude=["ep_55"])
        assert R.Use("sample", ids[3], "excluded") in unit.uses
        assert R.Use("result", counted[ids[4]].result_id, "background:25 C") in unit.uses
        assert unit.subject_id.endswith("|25,37,45C")  # the excluded temperature leaves the series
        points = unit.data.curves[0].points
        assert [p["background"] for p in points] == [pytest.approx(rates[ids[4]][0])] * 3


def test_controls_at_other_temperatures_are_ambiguous(project, tmp_path):
    with project.workspace() as ws:
        _endpoint_group(project, ws, tmp_path, controls=(25.0, 37.0))
        with pytest.raises(SelectionError, match="has untreated controls, but none at 45 C"):
            tg.select_tempgrad(ws, source="endpoint", reaction_groups=["melt"])


def test_non_positive_points_are_stored_but_not_fitted(project, tmp_path):
    with project.workspace() as ws:
        _endpoint_group(project, ws, tmp_path, low_site_one=45.0)
        unit = tg.select_tempgrad(ws, source="endpoint", reaction_groups=["melt"], min_points=4,
                                  fits=[{"mode": "arrhenius", "view": "rate"}])
        curve = next(c for c in unit.data.curves if c.target_label == "endpoint_rate|modrate|site1")
        assert len(curve.points) == 4 and len(curve.fit_points()) == 3
        runs = tg.run_tempgrad(unit)
        assert runs[0].dropped == [("endpoint_rate|modrate|site1",
                                    "3 usable temperature(s), fewer than min_points=4")]
        recorded = tg.record_tempgrad(ws, unit, runs, thresholds={"series_dropped": {"warn": 0}})
        assert recorded.status == "completed_with_warnings"
        labels = [r[2] for r in _rows(ws, recorded.result_id) if r[0] == "arrhenius"]
        assert "endpoint_rate|modrate|site1" not in labels and len(labels) == 11


# ---------------------------------------------------------------------------
# NMR source
# ---------------------------------------------------------------------------

def _nmr_fits(project, ws, tmp_path):
    traces = {25.0: "dms_schwalbe_25C_rep1.csv", 30.0: "dms_schwalbe_30C_rep1.csv",
              37.0: "dms_schwalbe_37C_rep1.csv", 45.0: "dms_schwalbe_45C_rep1.csv"}
    reactions = {t: project.add_nmr_reaction(t, 1, NMR_DEG / name) for t, name in traces.items()}
    recorded = {}
    for unit in nk.select_nmr_kinetic_fit(ws, fit_type="degradation"):
        recorded[unit.subject_id] = nk.record_nmr_kinetic_fit(ws, unit, nk.run_nmr_fit(unit, tmp_path / "nmr"))
    return reactions, recorded


def test_nmr_series_fit_k_with_sigma_of_ln_k(project, tmp_path):
    with project.workspace() as ws:
        reactions, recorded = _nmr_fits(project, ws, tmp_path)
        unit = tg.select_tempgrad(ws, source="nmr", reaction_type="deg", buffer="Schwalbe_bistris",
                                  fits=[{"mode": "arrhenius"}])
        assert unit.subject_id == "nmr|deg|none@0M|buf_schwalbe-bistris|prb_dms@0.01585M|-|rep1|25,30,37,45C"
        assert set(unit.uses) == {R.Use("result", recorded[r].result_id, "point:%d C" % t)
                                  for t, r in reactions.items()}
        curve = unit.data.curves[0]
        assert curve.target_label == "nmr_k|dms" and curve.site is None
        series = tg.engine_series(curve, unit.data.fits[0], unit.data)
        for point, sigma in zip(curve.points, series.weights):
            assert sigma == pytest.approx(point["k_error"] / point["k_value"])  # the engine reads sigma
        rec = _record(ws, unit)
        rows = _rows(ws, rec.result_id)
        assert rows == [("data", "nmr_k", "nmr_k|dms", None), ("arrhenius", "nmr_k", "nmr_k|dms", None)]

        two = tg.select_tempgrad(ws, source="nmr", nmr_reactions=[reactions[25.0], "dms_schwalbe_37C_rep1"],
                                 fits=[{"mode": "arrhenius"}])
        assert two.subject_id.endswith("|25,37C")


def test_nmr_points_must_share_conditions(project, tmp_path):
    with project.workspace() as ws:
        reactions, _ = _nmr_fits(project, ws, tmp_path)
        project.conn.execute("UPDATE nmr_reactions SET probe_concentration_m = 0.03 WHERE id = ?",
                             (reactions[45.0],))
        project.conn.commit()
        with pytest.raises(SelectionError, match="differ in probe concentration \\(0.01585, 0.03\\)"):
            tg.select_tempgrad(ws, source="nmr", reaction_type="deg", fits=[{"mode": "arrhenius"}])
        with pytest.raises(SelectionError, match="No buffer 'Schwalbe_bistro' in the inputs. Did you mean"):
            tg.select_tempgrad(ws, source="nmr", reaction_type="deg", buffer="Schwalbe_bistro",
                               fits=[{"mode": "arrhenius"}])
