"""Each site's best timecourse fit: the round rule (timecourse_fits.is_best) and how the views show it.

0.2 kept this rule in probe_tc_fit_runs.is_best with triggers; 0.3 decides it
once, when a result is recorded (:func:`nerd.steps.timecourse.fit_rows`), and
the default selection picks the most recent result across everyone.
"""

from __future__ import annotations

import math

import pytest

from nerd.pipeline.plugins.timecourse import TimecourseResult
from nerd.read import complete_rates, open_project_reader, select_rows
from nerd.steps import timecourse as tc

from tests.helpers_read import (
    CONSTRAINED, FREE, GLOBAL, PROFILED, RoundResult, fit_project, record_rounds, site_fit,
)


def _best(*rounds):
    """(site, valtype, fit_kind, fit_index) of each best row of a result with these rounds."""
    rows = tc.fit_rows(TimecourseResult("python_baseline", "1", {}, rounds=rounds), model="python_baseline")
    return sorted((r["site"], r["valtype"], r["fit_kind"], r["fit_index"]) for r in rows if r["is_best"])


def test_global_beats_free_when_constrained_is_missing():
    # A later free row does not outrank an earlier global one: the round decides, then the order.
    assert _best(
        RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=0.1),)),
        RoundResult(GLOBAL, "completed", per_nt=(site_fit(1, kobs=0.2),)),
        RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=0.3),)),
    ) == [(1, "modrate", GLOBAL, 4)]


def test_profiled_global_ties_with_global_and_the_later_fit_wins():
    assert _best(
        RoundResult(GLOBAL, "completed", per_nt=(site_fit(1, kobs=0.2),)),
        RoundResult(PROFILED, "completed", per_nt=(site_fit(1, kobs=0.25),)),
    ) == [(1, "modrate", PROFILED, 4)]


def test_each_valtype_and_site_has_its_own_best():
    assert [b[:3] for b in _best(
        RoundResult(FREE, "completed", per_nt=(site_fit(1, "GAmodrate", kobs=0.1), site_fit(2, kobs=0.2))),
        RoundResult(GLOBAL, "completed", per_nt=(site_fit(2, kobs=0.3),)),
        RoundResult(CONSTRAINED, "completed", per_nt=(site_fit(1, kobs=0.4),)),
    )] == [(1, "GAmodrate", FREE), (1, "modrate", CONSTRAINED), (2, "modrate", GLOBAL)]


def test_fits_without_a_finite_kobs_are_never_best():
    assert [b[:3] for b in _best(
        RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=0.1),)),
        RoundResult(GLOBAL, "completed", global_params={"kdeg": 0.1}),  # group-level rows are never best
        RoundResult(CONSTRAINED, "completed", per_nt=(
            site_fit(1, diagnostics={"status": "failed", "reason": "singular"}),
            site_fit(1, kobs=float("inf")), site_fit(1, kobs=float("nan")), site_fit(1, kobs="not-a-number"),
            site_fit(2, log_kobs=-1.0),  # kobs itself missing
        )),
    )] == [(1, "modrate", FREE)]


@pytest.fixture
def project(tmp_path):
    return fit_project(tmp_path)


def _rates(root):
    conn = open_project_reader(root)
    try:
        return {row["site"]: complete_rates(row) for row in select_rows(conn, "v_timecourse_rates")}
    finally:
        conn.close()


def test_round_notes_say_why_a_site_stopped_early(project):
    record_rounds(project["root"], [
        RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=0.1), site_fit(2, kobs=0.2))),
        RoundResult(GLOBAL, "completed", global_params={"kdeg": 0.1, "log_kdeg": math.log(0.1),
                                                        "log_kdeg_err": 0.1}),
        RoundResult(CONSTRAINED, "completed", per_nt=(
            site_fit(1, diagnostics={"status": "failed", "reason": "singular"}),)),
    ])
    rates = _rates(project["root"])
    assert (rates[1]["best_fit_kind"], rates[1]["best_round"], rates[1]["reached_constrained"]) == (FREE, "free", 0)
    assert "round3_constrained: site fit failed - singular" in rates[1]["round_note"]
    assert "round2_global: completed" in rates[1]["round_note"]
    assert "site fit" not in rates[2]["round_note"]
    # The free fits take the shared kdeg of the result's group-level row with a kdeg error.
    assert rates[2]["kdeg_per_s"] == pytest.approx(0.1)


def test_skipped_rounds_without_site_rows_are_noted(project):
    record_rounds(project["root"], [
        RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=0.1),)),
        RoundResult(GLOBAL, "completed", global_params={"kdeg": 0.1}),
        RoundResult(CONSTRAINED, "skipped", notes="No constrained kdeg value supplied or produced by round 2."),
    ])
    note = _rates(project["root"])[1]["round_note"]
    assert note == ("round2_global: completed; round3_constrained: skipped - "
                    "No constrained kdeg value supplied or produced by round 2.")


def test_a_newer_free_only_result_replaces_an_older_constrained_one(project):
    """The most recent result wins, even when it stopped at an earlier round."""
    record_rounds(project["root"], [RoundResult(CONSTRAINED, "completed", per_nt=(site_fit(1, kobs=0.4),))])
    newer = record_rounds(project["root"], [RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=0.1),))])
    row = _rates(project["root"])[1]
    assert (row["result_id"], row["best_fit_kind"], row["best_round"], row["reached_constrained"]) == (
        newer.result_id, FREE, "free", 0)


def test_large_finite_rates_stay_finite(project):
    record_rounds(project["root"], [RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=1e300, kappa=1e301),))])
    row = _rates(project["root"])[1]
    assert row["best_fit_kind"] == FREE and math.isfinite(row["kobs_per_s"]) and row["kobs_per_s"] == 1e300
