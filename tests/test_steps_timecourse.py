"""The timecourse step: one result per time-axis reaction group."""

import time

import pytest

from nerd.errors import ConfigError, SelectionError
from nerd.steps import timecourse as tc
from nerd.store import results as R
from nerd.store.dictionary import param_units

from tests.steps_helpers import Project, count, kappas_for, time_course


@pytest.fixture
def project(tmp_path):
    proj = Project(tmp_path / "proj")
    yield proj
    proj.close()


def _fit(ws, unit, **kwargs):
    return tc.record_timecourse(ws, unit, tc.run_timecourse(unit), **kwargs)


def _uses(ws, result_id):
    return R.get_result(ws.results.connection_of("ekc"), result_id).uses


def test_one_result_per_group_with_the_round_choice_stored(project, tmp_path):
    g37, g45 = time_course(project, "tc37", 37.0), time_course(project, "tc45", 45.0)
    with project.workspace() as ws:
        counted = count(ws, g37["samples"] + g45["samples"], {**g37["rates"], **g45["rates"]}, tmp_path)
        units = tc.select_timecourse(ws, reaction_groups=["tc37", g45["id"]])
        assert [(u.subject_kind, u.subject_id) for u in units] == [("reaction_group", g37["id"]),
                                                                  ("reaction_group", g45["id"])]
        assert set(units[0].uses) == {R.Use("result", counted[s].result_id, "counts") for s in g37["samples"]}
        assert units[0].settings["rounds"] == list(tc.DEFAULT_ROUNDS)
        recorded = [_fit(ws, unit) for unit in units]
        assert [r.status for r in recorded] == ["completed", "completed"]

        conn = ws.results.connection_of("ekc")
        rid = recorded[0].result_id
        best = conn.execute("SELECT site, valtype, fit_kind FROM timecourse_fits WHERE result_id = ? AND is_best = 1 "
                            "ORDER BY site", (rid,)).fetchall()
        assert [tuple(row) for row in best] == [(site, "modrate", "round3_constrained") for site in range(1, 13)]
        # One best fit per site, and never a group-level row.
        assert conn.execute("SELECT COUNT(*) FROM timecourse_fits WHERE result_id = ? AND is_best = 1 "
                            "AND site IS NULL", (rid,)).fetchone()[0] == 0
        # Every round has a group-level row (the global round holds kdeg).
        kinds = {row[0] for row in conn.execute("SELECT fit_kind FROM timecourse_fits WHERE result_id = ? "
                                                "AND site IS NULL", (rid,))}
        assert kinds == set(tc.DEFAULT_ROUNDS)
        kobs = conn.execute(
            "SELECT f.site, p.param_numeric, p.units FROM timecourse_fits f JOIN timecourse_params p "
            "ON p.result_id = f.result_id AND p.fit_index = f.fit_index AND p.param_name = 'kobs' "
            "WHERE f.result_id = ? AND f.is_best = 1 ORDER BY f.site", (rid,)).fetchall()
        assert kobs[0][2] == param_units("timecourse", "kobs")
        # The synthetic rates follow the engine's model with kdeg = 1e-3, so kobs = kappa * kdeg.
        for (site, value, _), kappa in zip(kobs, kappas_for(37.0, 12)):
            assert value == pytest.approx(kappa * 1e-3, rel=1e-3)
        checks = {row[0] for row in conn.execute("SELECT check_name FROM result_qc WHERE result_id = ?", (rid,))}
        assert {"r2_median", "sites_best_before_constrained", "sites_skipped_min_points"} <= checks


def test_round_choice_prefers_the_latest_round_with_a_finite_kobs():
    from nerd.pipeline.plugins.timecourse import PerNucleotideFit, RoundResult, TimecourseResult

    nan = float("nan")
    result = TimecourseResult("python_baseline", "1", {}, rounds=(
        RoundResult("round1_free", "completed", per_nt=(PerNucleotideFit(1, "modrate", {"kobs": 0.1}),
                                                        PerNucleotideFit(2, "modrate", {"kobs": 0.2}))),
        RoundResult("round2_global", "completed", global_params={"log_kdeg": -7.0}),
        RoundResult("round3_constrained", "skipped", per_nt=(PerNucleotideFit(1, "modrate", {"kobs": 0.3}),
                                                             PerNucleotideFit(2, "modrate", {"kobs": nan})),
                    notes="no global fit"),
    ))
    rows = tc.fit_rows(result, model="python_baseline")
    best = {(row["site"], row["fit_kind"]) for row in rows if row["is_best"]}
    assert best == {(1, "round3_constrained"), (2, "round1_free")}
    status_rows = [row for row in rows if row["site"] is None and row["fit_kind"] == "round3_constrained"]
    assert [e["param_text"] for e in status_rows[0]["entries"]] == ["skipped", "no global fit"]


def test_default_is_the_latest_result_from_anyone_and_overrides_win(project, tmp_path):
    g = time_course(project, "tc37", 37.0)
    s_abc, s_old = g["samples"][1], g["samples"][2]
    names = {sid: name for sid, name in project.conn.execute("SELECT id, sample_name FROM samples")}
    with project.workspace() as ekc, project.workspace("abc") as abc:
        first = count(ekc, g["samples"], g["rates"], tmp_path)
        time.sleep(0.01)
        # abc counts one sample again, in their own results file; it is now the newest.
        theirs = count(abc, [s_abc], g["rates"], tmp_path)[s_abc]
        assert abc.writer.path.name == "abc.sqlite" and theirs.version == 1
        # ekc re-counts another sample (version 2), but chooses version 1 for it below.
        second = count(ekc, [s_old], g["rates"], tmp_path, force=True)[s_old]
        assert second.version == 2

        default = tc.select_timecourse(ekc, reaction_groups=["tc37"])[0]
        assert default.data.counts[s_abc] == theirs.result_id
        assert default.data.counts[s_old] == second.result_id

        chosen = tc.select_timecourse(ekc, reaction_groups=["tc37"],
                                      results={names[s_old]: first[s_old].result_id})[0]
        assert chosen.data.counts[s_old] == first[s_old].result_id
        assert chosen.data.counts[s_abc] == theirs.result_id

        mine = tc.select_timecourse(ekc, reaction_groups=["tc37"], owner="ekc")[0]
        assert mine.data.counts[s_abc] == first[s_abc].result_id

        recorded = _fit(ekc, chosen)
        uses = _uses(ekc, recorded.result_id)
        assert R.Use("result", theirs.result_id, "counts") in uses  # abc's result, used from ekc's file
        assert R.Use("result", first[s_old].result_id, "counts") in uses
        # Another choice of counts is another version of the same lineage.
        assert _fit(ekc, default).version == 2


def test_overrides_must_be_usable_mut_count_results_of_the_sample(project, tmp_path):
    g = time_course(project, "tc37", 37.0)
    with project.workspace() as ws:
        counted = count(ws, g["samples"], g["rates"], tmp_path)
        a, b = g["samples"][:2]
        with pytest.raises(SelectionError, match="is a mut_count result on sample %s, not a mut_count result on "
                                                 "Sample tc37_t0" % b):
            tc.select_timecourse(ws, reaction_groups=["tc37"], results={a: counted[b].result_id})
        with pytest.raises(SelectionError, match="Result res_nope .* is not in any results file"):
            tc.select_timecourse(ws, reaction_groups=["tc37"], results={a: "res_nope"})
        with pytest.raises(SelectionError, match="results names sample 'tc99_t0', which is not in"):
            tc.select_timecourse(ws, reaction_groups=["tc37"], results={"tc99_t0": counted[a].result_id})


def test_a_member_without_counts_must_be_counted_or_excluded(project, tmp_path):
    g = time_course(project, "tc37", 37.0)
    missing = g["samples"][-1]
    with project.workspace() as ws:
        count(ws, g["samples"][:-1], g["rates"], tmp_path)
        with pytest.raises(SelectionError, match="Sample tc37_t3600 has no completed mut_count result") as info:
            tc.select_timecourse(ws, reaction_groups=["tc37"])
        assert "exclude it" in info.value.hint
        unit = tc.select_timecourse(ws, reaction_groups=["tc37"], exclude=["tc37_t3600"])[0]
        assert R.Use("sample", missing, "excluded") in unit.uses
        assert all(len(s.timepoints) == 4 for s in unit.data.series)


def test_excluding_a_sample_records_it_and_versions_the_result(project, tmp_path):
    g = time_course(project, "tc37", 37.0)
    dropped = g["samples"][2]
    with project.workspace() as ws:
        counted = count(ws, g["samples"], g["rates"], tmp_path)
        full = _fit(ws, tc.select_timecourse(ws, reaction_groups=["tc37"])[0])
        unit = tc.select_timecourse(ws, reaction_groups=["tc37"], exclude=["tc37_t600"])[0]
        assert R.Use("sample", dropped, "excluded") in unit.uses
        assert R.Use("result", counted[dropped].result_id, "counts") not in unit.uses
        assert 600.0 not in unit.data.series[0].timepoints
        recorded = _fit(ws, unit)
        assert (recorded.version, recorded.result_id != full.result_id) == (2, True)
        assert R.Use("sample", dropped, "excluded") in _uses(ws, recorded.result_id)

        with pytest.raises(SelectionError, match="exclude names sample 'tc37_t66', which is not in the chosen "
                                                 "reaction groups. Did you mean"):
            tc.select_timecourse(ws, reaction_groups=["tc37"], exclude=["tc37_t66"])
        with pytest.raises(SelectionError, match="both excluded and given a result"):
            tc.select_timecourse(ws, reaction_groups=["tc37"], exclude=["tc37_t600"],
                                 results={"tc37_t600": counted[dropped].result_id})


def test_versions_cache_hits_and_failed_retries(project, tmp_path):
    g = time_course(project, "tc37", 37.0)
    with project.workspace() as ws:
        count(ws, g["samples"], g["rates"], tmp_path)
        unit = tc.select_timecourse(ws, reaction_groups=["tc37"])[0]
        failed = tc.record_timecourse(ws, unit, None, error="engine exploded")
        assert (failed.status, failed.message) == ("failed", "engine exploded")
        assert tc.select_timecourse(ws, reaction_groups=["tc37"])[0].existing is None

        done = _fit(ws, unit)
        assert (done.result_id, done.version, done.status) == (failed.result_id, 1, "completed")
        again = tc.select_timecourse(ws, reaction_groups=["tc37"])[0]
        assert again.existing.id == done.result_id
        assert _fit(ws, again).cached is True
        assert _fit(ws, again, force=True).version == 2
        other = tc.select_timecourse(ws, reaction_groups=["tc37"], min_points=4)[0]
        assert other.existing is None and _fit(ws, other).version == 3


def test_outliers_leave_a_value_out(project, tmp_path):
    g = time_course(project, "tc37", 37.0)
    with project.workspace() as ws:
        count(ws, g["samples"], g["rates"], tmp_path)
        unit = tc.select_timecourse(ws, reaction_groups=["tc37"], outliers=["tc37_t600:3_C:modrate"])[0]
        assert unit.settings["outliers"] == ["tc37_t600:3_C:modrate"]
        site3 = next(s for s in unit.data.series if s.nt_id == 3)
        assert site3.timepoints == [0.0, 120.0, 1800.0, 3600.0]
        assert unit.data.global_metadata["outliers_applied"] == 1
        with pytest.raises(SelectionError, match="matches no value"):
            tc.select_timecourse(ws, reaction_groups=["tc37"], outliers=["tc37_t600:3_G:modrate"])
        with pytest.raises(ConfigError, match="is not SAMPLE:SITE_BASE:VALTYPE"):
            tc.select_timecourse(ws, reaction_groups=["tc37"], outliers=["tc37_t600:3:modrate"])


def test_engine_options_are_checked(project):
    time_course(project, "tc37", 37.0)
    with project.workspace() as ws:
        with pytest.raises(ConfigError, match="initial_kdg.*Did you mean 'initial_kdeg'"):
            tc.select_timecourse(ws, reaction_groups=["tc37"], engine_options={"initial_kdg": 1e-3})
        with pytest.raises(ConfigError, match="initialize_kdeg_arrhenius is not supported"):
            tc.select_timecourse(ws, reaction_groups=["tc37"], engine_options={"initialize_kdeg_arrhenius": "x"})
        project.add_group("melt", "temperature", [])
        with pytest.raises(SelectionError, match="Reaction group melt varies temperature, not time"):
            tc.select_timecourse(ws, reaction_groups=["melt"])
