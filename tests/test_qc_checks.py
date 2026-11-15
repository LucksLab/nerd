"""Per-workflow QC observations computed from data nerd already has."""

import math

import pytest

from nerd import qc
from nerd.db import api as db_api
from nerd.pipeline.plugins.timecourse import base as tc_base
from nerd.pipeline.plugins.timecourse.base import (
    NucleotideSeries, PerNucleotideFit, RoundResult, TimecourseEngine, TimecourseResult,
)
from nerd.pipeline.tasks.timecourse import ProbeTimecourseTask


def _by_name(observations, name):
    return [obs for obs in observations if obs["name"] == name]


def _fit(nt_id, kobs, r2=0.9, kdeg=0.01):
    params = {"kobs": kobs, "kdeg": kdeg} if kobs is not None else {}
    return PerNucleotideFit(nt_id=nt_id, valtype="modrate", params=params,
                            diagnostics={"r2": r2})


def _series(nt_id):
    return NucleotideSeries(nt_id=nt_id, timepoints=[0.0, 1.0, 2.0], fmod_values=[0.0, 0.1, 0.2],
                            metadata={"valtype": "modrate", "site": nt_id, "base": "A"})


def test_timecourse_group_qc_counts_sites_by_reached_round():
    result = TimecourseResult(engine="e", engine_version="0", rounds=(
        RoundResult("round1_free", "completed",
                    per_nt=(_fit(1, 0.1), _fit(2, 0.2), _fit(3, None, r2=float("nan"))),
                    qc_metrics={"success_rate": 2 / 3}),
        RoundResult("round2_global", "completed",
                    global_params={"log_kdeg": math.log(8e67), "kdeg": 8e67},
                    qc_metrics={"r2": 0.4}),
        RoundResult("round3_constrained", "completed",
                    per_nt=(_fit(1, 0.3), _fit(2, float("nan")), _fit(3, None))),
    ))
    task = ProbeTimecourseTask()
    task._min_points_skips = {7: 4}
    observations, _, entity, plots = task._group_qc(
        7, "rgA", [_series(1), _series(2), _series(3)], result)

    before, = _by_name(observations, "sites_best_before_constrained")
    assert before["observed"] == 2
    assert entity["round_counts"] == {"C": 1, "G": 0, "F": 1, "none": 1}
    assert entity["round_letter"] == "C" and entity["round_reached"] == "constrained"
    assert _by_name(observations, "sites_skipped_min_points")[0]["observed"] == 4
    missing, = _by_name(observations, "kdeg_error_missing")
    assert missing["observed"] == 1
    assert _by_name(observations, "kdeg_rel_error")[0]["observed"] is None
    assert _by_name(observations, "global_fit_r2")[0]["observed"] == 0.4
    assert max(o["observed"] for o in _by_name(observations, "kdeg_max")) == 8e67
    free_rate = _by_name(observations, "round_success_rate")[0]
    assert free_rate["observed"] == pytest.approx(2 / 3)
    assert free_rate["item"] == "rg rgA · round1_free"
    floor = _by_name(observations, "r2_floor_fraction")[0]
    assert floor["observed"] is None and "floor" in floor["message"]
    assert plots  # fits over data for the plotted sites

    # Without thresholds nothing is flagged.
    checks = qc.evaluate("probe_timecourse", observations, {})
    assert {check.status for check in checks} == {"not_configured"}
    # With a threshold the round counts become a warning.
    checks = qc.evaluate("probe_timecourse", observations,
                         {"sites_best_before_constrained": {"warn": 0}})
    assert [c.status for c in checks if c.name == "sites_best_before_constrained"] == ["warn"]


def test_r2_floor_fraction_uses_the_configured_floor():
    result = TimecourseResult(engine="e", engine_version="0", rounds=(
        RoundResult("round1_free", "completed",
                    per_nt=(_fit(1, 0.1, r2=0.95), _fit(2, 0.2, r2=0.5))),
    ))
    task = ProbeTimecourseTask()
    task.qc_thresholds = {"r2_floor_fraction": {"floor": 0.9}}
    task._min_points_skips = {}
    observations, _, entity, _ = task._group_qc(1, "1", [_series(1), _series(2)], result)
    assert _by_name(observations, "r2_floor_fraction")[0]["observed"] == 0.5
    assert entity["round_letter"] == "F"


def test_profiled_kdeg_on_its_search_bound_is_observed():
    result = TimecourseResult(engine="e", engine_version="0", rounds=(
        RoundResult("round2_global_profiled", "completed", per_nt=(_fit(1, 0.1),),
                    global_params={"log_kdeg": -10.0, "kdeg": math.exp(-10.0), "log_kdeg_err": 0.1},
                    qc_metrics={"bounds_lo": -10.0, "bounds_hi": 5.0, "r2": 0.9}),
    ))
    task = ProbeTimecourseTask()
    task._min_points_skips = {}
    observations, _, entity, _ = task._group_qc(1, "1", [_series(1)], result)
    at_bound, = _by_name(observations, "profiled_kdeg_at_bound")
    assert at_bound["observed"] == 1 and "search bound" in at_bound["message"]
    assert _by_name(observations, "kdeg_rel_error")[0]["observed"] == 0.1
    assert entity["round_letter"] == "G"


class _FlakyEngine(TimecourseEngine):
    name = "_flaky"

    def run(self, request):
        if request.rg_id == 2:
            raise RuntimeError("did not converge")
        return TimecourseResult(engine=self.name, engine_version="0", metadata={"rg_id": request.rg_id},
                                rounds=(RoundResult("round1_free", "completed",
                                                    per_nt=(_fit(1, 0.1),)),))


@pytest.fixture
def conn(tmp_path):
    connection = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(connection)
    yield connection
    connection.close()


def test_one_failing_reaction_group_gives_partial_success(conn, tmp_path, monkeypatch):
    monkeypatch.setitem(tc_base._REGISTRY, _FlakyEngine.name, _FlakyEngine)
    conn.execute("INSERT INTO probe_reaction_groups (rg_id, rg_label) VALUES (1, 'one'), (2, 'two')")
    conn.commit()
    monkeypatch.setattr(ProbeTimecourseTask, "_load_rg_dataset",
                        lambda self, *a, **k: ([_series(1)], {}))
    monkeypatch.setattr(ProbeTimecourseTask, "_persist_result", lambda self, *a, **k: None)
    cfg = {"run": {"label": "tc", "output_dir": str(tmp_path / "out"), "backend": "local"},
           "probe_timecourse": {"engine": _FlakyEngine.name, "reaction_groups": [1, 2],
                                "rounds": ["round1_free"]}}

    summary = ProbeTimecourseTask().exec(conn, cfg)

    assert summary.status == "partial_success"
    assert summary.counts["engine_failures"] == 1
    assert summary.failures[0].item == "rg two"
    engine_check, = [c for c in summary.checks if c.name == "engine_failures"]
    assert engine_check.observed == 1 and engine_check.status == "not_configured"
    payload = qc.load_task_qc(conn, summary.task_id)
    assert payload["entities"]["rg"]["2"]["qc_status"] == "fail"
    assert payload["entities"]["rg"]["1"]["round_letter"] == "F"


def test_nmr_fit_failure_is_recorded_and_the_rest_still_fit(tmp_path):
    from nerd.pipeline.tasks import _nmr_common
    from nerd.pipeline.tasks.nmr_kinetic_fit import NmrKineticFitTask
    from nerd.pipeline.plugins.nmr_fit_kinetics.base import FitResult

    ctx_db = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(ctx_db)

    class Ctx:
        db = ctx_db

    outcomes = [
        _nmr_common.ReactionOutcome(1, "a", "completed",
                                    result=FitResult(k_value=2.0, k_error=0.2, r2=0.99, chisq=1.0),
                                    temperature=25.0),
        _nmr_common.ReactionOutcome(2, "b", "failed", "missing_trace", "no file"),
        _nmr_common.ReactionOutcome(3, "c", "failed", "fit_error", "diverged"),
    ]

    class Delegate:
        def consume_outputs(self, *args, **kwargs):
            return {"outcomes": outcomes}

    task = NmrKineticFitTask()
    task._delegate = lambda fit_type: Delegate()
    result = task.consume_outputs(Ctx(), {"fit_type": "degradation"}, {}, tmp_path, task_id=None)

    assert result["counts"]["missing_trace_failures"] == 1
    assert result["counts"]["convergence_failures"] == 1
    assert result["counts"]["succeeded"] == 1 and result["counts"]["failed"] == 2
    rel, = _by_name(result["checks"], "k_rel_error")
    assert rel["observed"] == pytest.approx(0.1)
    assert _by_name(result["checks"], "fit_r2")[0]["observed"] == 0.99
    assert {f.code for f in result["failures"]} == {"missing_trace", "fit_error"}
    ctx_db.close()


def test_tempgrad_checks_rmse_key_and_tm_range():
    from nerd.pipeline.plugins.tempgrad.base import SeriesFitResult, TempgradResult, TempgradSeries
    from nerd.pipeline.tasks.tempgrad_fit import TempgradFitTask

    task = TempgradFitTask()
    arr_series = TempgradSeries("s1", [20.0, 30.0, 40.0], [0.1, 0.2, 0.4],
                                metadata={"temperature_unit": "c", "rg_ids": [3, 4]})
    arr_result = TempgradResult("arrhenius_python", "0", series_results=(SeriesFitResult(
        "s1", params={"activation_energy_kcal_per_mol": 10.0,
                      "activation_energy_err_kcal_per_mol": 0.5, "slope": -5000.0, "intercept": 15.0},
        diagnostics={"r2": 0.98, "rmse_log_k": 0.05}),))
    observations, entities, plots = task._qc_observations("arrhenius", [arr_series], arr_result)
    assert _by_name(observations, "ea_rel_error")[0]["observed"] == pytest.approx(0.05)
    fit_r2, = _by_name(observations, "fit_r2")
    assert ["rg", "3"] in fit_r2["entities"] and ["rg", "4"] in fit_r2["entities"]
    assert set(entities["rg"]) == {"3", "4"}
    assert plots[0]["series"][1]["kind"] == "line"

    melt_series = TempgradSeries("m1", [20.0, 40.0, 60.0], [-3.0, -2.0, -1.0],
                                 metadata={"temperature_unit": "c"})
    melt_result = TempgradResult("two_state_melt", "0", series_results=(SeriesFitResult(
        "m1", params={"a": 0.0, "b": -1.0, "c": 0.0, "d": -3.0, "f": 50.0, "g": 75.0}),))
    observations, _, _ = task._qc_observations("two_state_melt", [melt_series], melt_result)
    tm, = _by_name(observations, "tm_outside_range_c")
    assert tm["observed"] == pytest.approx(15.0)


def test_mut_count_read_depth_and_count_checks(tmp_path):
    from nerd.pipeline.tasks.mut_count import MutCountTask

    ctx_db = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(ctx_db)

    class Ctx:
        db = ctx_db

    task = MutCountTask()
    task.qc_thresholds = {"below_depth_floor_fraction": {"floor": 150}}
    observations, distributions, _, plots = task._qc_observations(
        Ctx(), {"s1": [(1, 0), (2, 100), (3, 200)]}, {"s1": 99}, 2, 1)
    assert _by_name(observations, "read_depth_median")[0]["observed"] == 100
    assert _by_name(observations, "read_depth_min")[0]["observed"] == 0
    assert _by_name(observations, "zero_depth_fraction")[0]["observed"] == pytest.approx(1 / 3)
    assert _by_name(observations, "below_depth_floor_fraction")[0]["observed"] == pytest.approx(2 / 3)
    assert _by_name(observations, "sequence_mismatches")[0]["observed"] == 2
    assert _by_name(observations, "samples_skipped")[0]["observed"] == 1
    assert plots[0]["log_y"] is True
    ctx_db.close()
