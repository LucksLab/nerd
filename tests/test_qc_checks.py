"""Per-workflow QC observations computed from data nerd already has."""

import json
import math
from pathlib import Path

import pytest

from nerd import qc
from nerd.pipeline.plugins.mutcount.outputs import read_depth_observations
from nerd.pipeline.plugins.nmr_fit_kinetics.base import FitResult
from nerd.pipeline.plugins.nmr_fit_kinetics.qc import fit_observations
from nerd.pipeline.plugins.tempgrad.base import SeriesFitResult, TempgradResult, TempgradSeries
from nerd.pipeline.plugins.tempgrad.qc import series_qc
from nerd.pipeline.plugins.timecourse import base as tc_base
from nerd.pipeline.plugins.timecourse.base import (
    NucleotideSeries, PerNucleotideFit, RoundResult, TimecourseEngine, TimecourseResult,
)
from nerd.pipeline.plugins.timecourse.qc import group_qc
from nerd.steps import nmr_kinetic_fit as nmr_step
from nerd.tasks import service
from tests.helpers_tasks import nmr_project, timecourse_project
from tests.tasks_store_helpers import write_config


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
    observations, _, entity, plots = group_qc(
        7, "rgA", [_series(1), _series(2), _series(3)], result, floor=None, min_points_skipped=4)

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
    checks = qc.evaluate("timecourse", observations, {})
    assert {check.status for check in checks} == {"not_configured"}
    # With a threshold the round counts become a warning.
    checks = qc.evaluate("timecourse", observations, {"sites_best_before_constrained": {"warn": 0}})
    assert [c.status for c in checks if c.name == "sites_best_before_constrained"] == ["warn"]


def test_r2_floor_fraction_uses_the_configured_floor():
    result = TimecourseResult(engine="e", engine_version="0", rounds=(
        RoundResult("round1_free", "completed",
                    per_nt=(_fit(1, 0.1, r2=0.95), _fit(2, 0.2, r2=0.5))),
    ))
    observations, _, entity, _ = group_qc(1, "1", [_series(1), _series(2)], result, floor=0.9,
                                          min_points_skipped=0)
    assert _by_name(observations, "r2_floor_fraction")[0]["observed"] == 0.5
    assert entity["round_letter"] == "F"


def test_profiled_kdeg_on_its_search_bound_is_observed():
    result = TimecourseResult(engine="e", engine_version="0", rounds=(
        RoundResult("round2_global_profiled", "completed", per_nt=(_fit(1, 0.1),),
                    global_params={"log_kdeg": -10.0, "kdeg": math.exp(-10.0), "log_kdeg_err": 0.1},
                    qc_metrics={"bounds_lo": -10.0, "bounds_hi": 5.0, "r2": 0.9}),
    ))
    observations, _, entity, _ = group_qc(1, "1", [_series(1)], result, floor=None, min_points_skipped=0)
    at_bound, = _by_name(observations, "profiled_kdeg_at_bound")
    assert at_bound["observed"] == 1 and "search bound" in at_bound["message"]
    assert _by_name(observations, "kdeg_rel_error")[0]["observed"] == 0.1
    assert entity["round_letter"] == "G"


class _FlakyEngine(TimecourseEngine):
    """Fits every site in round 1, except for the reaction group labelled ``cold``."""

    name = "_flaky"

    def run(self, request):
        if request.global_metadata.get("rg_label") == "cold":
            raise RuntimeError("did not converge")
        return TimecourseResult(engine=self.name, engine_version="0", metadata={"rg_id": request.rg_id},
                                rounds=(RoundResult("round1_free", "completed",
                                                    per_nt=tuple(_fit(s.nt_id, 0.1) for s in request.nucleotides)),))


def test_one_failing_reaction_group_gives_partial_success(tmp_path, monkeypatch):
    monkeypatch.setitem(tc_base._REGISTRY, _FlakyEngine.name, _FlakyEngine)
    root, groups = timecourse_project(tmp_path)
    config = write_config(root, "tc.yaml", {"run": {"label": "tc"}, "timecourse": {
        "engine": _FlakyEngine.name, "reaction_groups": ["warm", "cold"], "rounds": ["round1_free"]}})

    summary = service.run_task("timecourse", config, project=root, person="ekc").summary

    assert summary.status == "partial_success"
    assert (summary.counts["succeeded"], summary.counts["failed"]) == (1, 1)
    failure, = summary.failures
    assert (failure.item, failure.message) == ("cold", "RuntimeError: did not converge")
    engine_check, = [c for c in summary.checks if c.name == "engine_failures"]
    assert engine_check.observed == 1 and engine_check.status == "not_configured"
    # The failed group has no result-level checks; the fitted one has its own.
    assert {c.item for c in summary.checks if c.item and c.item.startswith("rg ")} == {
        "rg warm", "rg warm · round1_free"}
    qc_json = next(Path(a.path) for a in summary.artifacts if a.kind == "qc_json")
    entities = json.loads(qc_json.read_text())["entities"]["reaction_group"]
    assert entities[groups["cold"]["id"]]["qc_status"] == "fail"
    assert entities[groups["cold"]["id"]]["status"] == "failed"
    assert entities[groups["warm"]["id"]]["qc_status"] == "pass"
    assert entities[groups["warm"]["id"]]["status"] == "completed"
    # The report plots the fitted group's sites over their data.
    report = next(Path(a.path) for a in summary.artifacts if a.kind == "report_html").read_text()
    assert report.startswith("<!doctype html>") and "<svg" in report


class _SkippingEngine(TimecourseEngine):
    """Skips every round for the reaction group labelled ``cold``; fits ``warm``."""

    name = "_skipping"

    def run(self, request):
        if request.global_metadata.get("rg_label") == "cold":
            return TimecourseResult(engine=self.name, engine_version="0", rounds=(
                RoundResult("round1_free", "skipped", notes="too few time points"),
                RoundResult("round2_global", "skipped")))
        return TimecourseResult(engine=self.name, engine_version="0", rounds=(
            RoundResult("round1_free", "completed", per_nt=tuple(_fit(s.nt_id, 0.1) for s in request.nucleotides)),))


def test_a_group_whose_every_round_is_skipped_is_a_failed_result(tmp_path, monkeypatch):
    monkeypatch.setitem(tc_base._REGISTRY, _SkippingEngine.name, _SkippingEngine)
    root, _ = timecourse_project(tmp_path)
    config = write_config(root, "tc.yaml", {"run": {"label": "tc"}, "timecourse": {
        "engine": _SkippingEngine.name, "reaction_groups": ["warm", "cold"]}})

    summary = service.run_task("timecourse", config, project=root, person="ekc").summary

    assert summary.status == "partial_success"
    failure, = summary.failures
    assert failure.item == "cold"
    assert failure.message.startswith("No fit round succeeded (2 skipped): too few time points.")
    # A failed result is not a cache hit: the same config tries the cold group again.
    again = service.run_task("timecourse", config, project=root, person="ekc").summary
    assert (again.counts["cached"], again.counts["failed"]) == (1, 1)


def test_nmr_fit_failures_are_counted_and_the_rest_still_fit(tmp_path, monkeypatch):
    real = nmr_step.run_nmr_fit

    def flaky(unit, work):
        if unit.data.temperature_c == 30:
            raise FileNotFoundError("dms_30C.csv")
        if unit.data.temperature_c == 37:
            raise RuntimeError("diverged")
        return real(unit, work)

    monkeypatch.setattr(nmr_step, "run_nmr_fit", flaky)
    root, config = nmr_project(tmp_path, temperatures=(25, 30, 37))

    summary = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc").summary

    assert summary.status == "partial_success"
    assert (summary.counts["succeeded"], summary.counts["failed"]) == (1, 2)
    task_level = {c.name: c.observed for c in summary.checks if c.item == "task"}
    assert task_level == {"fit_failures": 1, "missing_trace_failures": 1}
    assert sorted(f.message for f in summary.failures) == ["Missing trace: dms_30C.csv", "RuntimeError: diverged"]
    assert {c.name for c in summary.checks if c.item != "task"} == {"fit_r2", "k_rel_error"}


def test_nmr_fit_observations():
    observations = fit_observations(FitResult(k_value=2.0, k_error=0.2, r2=0.99, chisq=1.0),
                                    item="reaction a", entity=("nmr_reaction", "a"))
    assert _by_name(observations, "k_rel_error")[0]["observed"] == pytest.approx(0.1)
    assert _by_name(observations, "fit_r2")[0]["observed"] == 0.99

    no_error, = _by_name(fit_observations(FitResult(k_value=2.0, k_error=None, r2=0.99, chisq=1.0),
                                          item="reaction b", entity=None), "k_rel_error")
    assert no_error["observed"] is None and "no k error" in no_error["message"]


def test_tempgrad_checks_rmse_key_and_tm_range():
    arr_series = TempgradSeries("s1", [20.0, 30.0, 40.0], [0.1, 0.2, 0.4],
                                metadata={"temperature_unit": "c", "rg_ids": [3, 4]})
    arr_result = TempgradResult("arrhenius_python", "0", series_results=(SeriesFitResult(
        "s1", params={"activation_energy_kcal_per_mol": 10.0,
                      "activation_energy_err_kcal_per_mol": 0.5, "slope": -5000.0, "intercept": 15.0},
        diagnostics={"r2": 0.98, "rmse_log_k": 0.05}),))
    observations, entities, plots = series_qc("arrhenius", [arr_series], arr_result)
    assert _by_name(observations, "ea_rel_error")[0]["observed"] == pytest.approx(0.05)
    fit_r2, = _by_name(observations, "fit_r2")
    assert ["rg", "3"] in fit_r2["entities"] and ["rg", "4"] in fit_r2["entities"]
    assert set(entities["rg"]) == {"3", "4"}
    assert plots[0]["series"][1]["kind"] == "line"

    melt_series = TempgradSeries("m1", [20.0, 40.0, 60.0], [-3.0, -2.0, -1.0],
                                 metadata={"temperature_unit": "c"})
    melt_result = TempgradResult("two_state_melt", "0", series_results=(SeriesFitResult(
        "m1", params={"a": 0.0, "b": -1.0, "c": 0.0, "d": -3.0, "f": 50.0, "g": 75.0}),))
    observations, _, _ = series_qc("two_state_melt", [melt_series], melt_result)
    tm, = _by_name(observations, "tm_outside_range_c")
    assert tm["observed"] == pytest.approx(15.0)


def test_mut_count_read_depth_checks():
    observations = read_depth_observations([0, 100, 200], floor=150, item="sample s1", entity=("sample", "s1"))
    assert _by_name(observations, "read_depth_median")[0]["observed"] == 100
    assert _by_name(observations, "read_depth_min")[0]["observed"] == 0
    assert _by_name(observations, "zero_depth_fraction")[0]["observed"] == pytest.approx(1 / 3)
    assert _by_name(observations, "below_depth_floor_fraction")[0]["observed"] == pytest.approx(2 / 3)

    unfloored, = _by_name(read_depth_observations([5, 10], floor=None, item=None, entity=None),
                          "below_depth_floor_fraction")
    assert unfloored["observed"] is None and "floor" in unfloored["message"]
