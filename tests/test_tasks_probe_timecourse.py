"""Timecourse rounds: the baseline engine's free round, and a profiled round run through the task."""

from __future__ import annotations

import json
import math

import numpy as np

from nerd.pipeline.plugins.timecourse.base import NucleotideSeries, TimecourseRequest
from nerd.pipeline.plugins.timecourse.baseline import ROUND_FREE, BaselinePythonEngine, _fmod_model
from tests.helpers_workflows import config, demo_project, query, run
from tests.tasks_store_helpers import results_file


def test_round1_free_fits_each_nucleotide_independently():
    log_kdeg_true = [math.log(1e-3), math.log(5e-3)]
    x = [0.0, 30.0, 60.0, 120.0, 240.0]
    series = []
    for idx, lk in enumerate(log_kdeg_true, start=1):
        y = _fmod_model(np.asarray(x), math.log(1.0), lk, math.log(0.02))
        series.append(
            NucleotideSeries(
                nt_id=idx,
                timepoints=x,
                fmod_values=y.tolist(),
                metadata={"base": "A"},
            )
        )

    engine = BaselinePythonEngine()
    request = TimecourseRequest(
        rg_id=1,
        rounds=[ROUND_FREE],
        nucleotides=series,
        global_metadata={},
        options={},
    )
    result = engine.run(request)
    free_round = next(r for r in result.rounds if r.round_id == ROUND_FREE)
    assert free_round.status == "completed"
    assert len(free_round.per_nt) == 2
    fitted = {fit.nt_id: fit.params["log_kdeg"] for fit in free_round.per_nt}
    for idx, lk in enumerate(log_kdeg_true, start=1):
        assert abs(fitted[idx] - lk) < 0.05
    for fit in free_round.per_nt:
        assert math.isclose(fit.params["kappa"], fit.params["kobs"] / fit.params["kdeg"])
        assert math.isclose(fit.params["log_kobs"], fit.params["log_kappa"] + fit.params["log_kdeg"])


def test_the_task_runs_the_profiled_global_round_when_asked(tmp_path, monkeypatch):
    rounds = ["round1_free", "round2_global_profiled", "round3_constrained"]
    root = demo_project(tmp_path, monkeypatch, counted=["70_3"])
    cfg = config("timecourse", {"reaction_groups": ["70_3"], "rounds": rounds})

    (unit,) = run(root, "timecourse", cfg, dry_run=True).plan["units"]
    assert unit["label"] == "70_3"
    outcome = run(root, "timecourse", cfg)

    assert outcome.status == "completed", outcome.summary.failures
    stored = query(results_file(root), "SELECT r.settings_json, f.fit_kind FROM results r JOIN timecourse_fits f "
                                       "ON f.result_id = r.id WHERE r.step = 'timecourse' AND f.site IS NULL")
    assert sorted(row["fit_kind"] for row in stored) == sorted(rounds)
    assert json.loads(stored[0]["settings_json"])["rounds"] == rounds
