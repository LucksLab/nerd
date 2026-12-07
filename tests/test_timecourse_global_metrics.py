"""The global rounds record reduced chi-squared and the number of sites (S5)."""

import math

import numpy as np

from nerd.pipeline.plugins.timecourse.base import NucleotideSeries, TimecourseRequest
from nerd.pipeline.plugins.timecourse.baseline import BaselinePythonEngine

TIMES = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1800.0)


def _series(site, kdeg, rng, *, times=TIMES):
    kappa = 0.05 + 0.01 * site
    values = [1.0 - math.exp(-kappa * (1.0 - math.exp(-kdeg * t))) + 0.002 for t in times]
    noisy = [v + rng.normal(0.0, 0.0004) for v in values]
    return NucleotideSeries(nt_id=site, timepoints=list(times), fmod_values=noisy,
                            metadata={"valtype": "modrate", "base": "A"})


def _run(series):
    request = TimecourseRequest(rg_id=1, rounds=["round1_free", "round2_global", "round2_global_profiled"],
                                nucleotides=series)
    return {r.round_id: r for r in BaselinePythonEngine().run(request).rounds}


def test_one_kdeg_gives_reduced_chisq_near_one():
    rng = np.random.default_rng(7)
    sites = [_series(site, 2e-3, rng) for site in range(1, 9)]
    # A site with other time points cannot join the global fit, but counts in the total.
    sites.append(_series(99, 2e-3, rng, times=TIMES[:-1]))
    rounds = _run(sites)
    for round_id in ("round2_global", "round2_global_profiled"):
        metrics = rounds[round_id].qc_metrics
        assert metrics["n_sites_total"] == 9
        assert 0.5 < metrics["chi2_red"] < 1.5, (round_id, metrics["chi2_red"])
    assert rounds["round2_global"].qc_metrics["n_sites"] == 8


def test_sites_that_disagree_on_kdeg_raise_reduced_chisq():
    rng = np.random.default_rng(11)
    sites = [_series(site, 2e-3 if site % 2 else 2e-2, rng) for site in range(1, 9)]
    rounds = _run(sites)
    assert rounds["round2_global_profiled"].qc_metrics["chi2_red"] > 1.5
