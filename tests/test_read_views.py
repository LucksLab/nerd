"""The read views: results across files, joined to the inputs, the most recent by default."""

import json
import math

import pytest

from nerd.pipeline.plugins.timecourse import qc as timecourse_qc
from nerd.pipeline.plugins.timecourse.baseline import (
    ROUND_CONSTRAINED,
    ROUND_FREE,
    ROUND_GLOBAL,
    ROUND_GLOBAL_PROFILED,
)
from nerd.read import Selection, open_project_reader, select_rows, selected_results, views
from nerd.read.select import ReadError, latest_result
from nerd.read.values import complete_rates
from nerd.steps import stores as step_stores
from nerd.store import schema

from tests.read_helpers import FIT_SITES, TIMECOURSE_GROUPS, demo_project


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return demo_project(tmp_path_factory)


@pytest.fixture(scope="module")
def reader(demo):
    conn = open_project_reader(demo.root)
    yield conn
    conn.close()


def _one(conn, sql, *params):
    return conn.execute(sql, params).fetchone()[0]


def test_v_results_lists_every_result_with_its_lineage(reader, demo):
    rows = {r["result_id"]: dict(r) for r in reader.execute("SELECT * FROM v_results")}
    assert len(rows) == 104
    v2 = rows[demo.results["ekc_tc_25_4_v2"]]
    assert (v2["owner"], v2["version"], v2["latest_version"], v2["is_latest"], v2["subject_label"]) == (
        "ppl_ekc", 2, 2, 1, "25_4")
    assert v2["n_results"] == 2 and v2["n_uses"] == 7 and v2["n_used_by"] == 1  # 7 samples' counts; the tempgrad
    v1 = rows[demo.results["ekc_tc_25_4"]]
    assert (v1["version"], v1["latest_version"], v1["is_latest"], v1["n_used_by"]) == (1, 2, 0, 0)
    failed = rows[demo.results["abc_failed"]]
    assert (failed["status"], failed["is_latest"], failed["source"]) == ("failed", 0, "results")
    assert rows[demo.results["abc_pending"]]["task_id"] == demo.results["abc_task"]
    assert rows[demo.results["ekc_tempgrad"]]["subject_kind"] == "series"


def test_v_result_uses_resolves_across_files(reader, demo):
    uses = [dict(r) for r in reader.execute("SELECT * FROM v_result_uses WHERE result_id = ?",
                                            (demo.results["smf_tc_37_4"],))]
    # A timecourse result uses its samples' counts; its group is its subject, not a use.
    assert len(uses) == 7 and {u["role"] for u in uses} == {"counts"}
    assert all(u["used_owner"] == "ppl_smf" and u["used_step"] == "mut_count" and u["resolved"] for u in uses)
    names = {sid: name for name, sid in demo.samples.items()}
    assert all(u["used_label"] == names[u["used_subject_id"]] for u in uses)
    assert _one(reader, "SELECT COUNT(*) FROM v_result_uses WHERE resolved = 0") == 0
    points = [dict(r) for r in reader.execute(
        "SELECT role, used_owner, used_label FROM v_result_uses WHERE result_id = ? ORDER BY role",
        (demo.results["ekc_tempgrad"],))]
    # The 37 C point is smf's fit: the tempgrad series took the most recent timecourse result.
    assert points == [{"role": "point:25 C", "used_owner": "ppl_ekc", "used_label": "25_4"},
                      {"role": "point:37 C", "used_owner": "ppl_smf", "used_label": "37_4"},
                      {"role": "point:45 C", "used_owner": "ppl_ekc", "used_label": "45_3"}]


def test_the_default_is_the_most_recent_usable_result_across_everyone(reader, demo):
    by_group = {r["rg_label"]: r for r in select_rows(reader, "v_timecourse_rates")}
    assert {label: (r["owner"], r["version"]) for label, r in by_group.items()} == {
        "25_4": ("ppl_ekc", 2), "37_4": ("ppl_smf", 1), "45_3": ("ppl_ekc", 1)}
    assert _one(reader, "SELECT COUNT(*) FROM v_timecourse_rates") == len(TIMECOURSE_GROUPS) * len(FIT_SITES)
    owners = dict(reader.execute(
        "SELECT owner, COUNT(DISTINCT sample_id) FROM v_mut_count GROUP BY owner").fetchall())
    assert owners == {"ppl_ekc": 71, "ppl_smf": 7}  # smf's 37_4 recount is newer than ekc's
    versions = {r[0] for r in reader.execute(
        "SELECT DISTINCT version FROM v_mut_count WHERE reaction_groups = '25_4'")}
    assert versions == {2}
    # abc's failed and pending results never count; ekc's completed counts on those samples do.
    assert _one(reader, "SELECT COUNT(*) FROM v_mut_count WHERE owner = 'ppl_abc'") == 0
    nmr = {r["temperature_c"]: r["owner"] for r in select_rows(reader, "v_nmr_rates")}
    assert nmr == {25.0: "ppl_ekc", 30.0: "ppl_ekc", 37.0: "ppl_smf"}


def test_the_default_agrees_with_the_steps(reader, demo):
    """Every subject's default result is the one a step's ResultsFiles.latest picks."""
    files = step_stores.ResultsFiles(step_stores.results_dir(demo.root))
    try:
        subjects = reader.execute("SELECT DISTINCT step, subject_kind, subject_id FROM v_results").fetchall()
        for step, kind, subject in subjects:
            found = files.latest(step, kind, subject)
            mine = latest_result(reader, step, kind, subject)
            assert (mine and mine["result_id"]) == (found and found.id), (step, subject)
            for owner in ("ekc", "smf", "abc"):
                found = files.latest(step, kind, subject, owner=owner)
                mine = latest_result(reader, step, kind, subject, owner=owner)
                assert (mine and mine["result_id"]) == (found and found.id), (step, subject, owner)
    finally:
        files.close()


def test_filters_choose_other_results(reader, demo):
    ekc = {r["rg_label"]: r["result_id"] for r in select_rows(reader, "v_timecourse_rates", owner="ekc")}
    assert ekc == {"25_4": demo.results["ekc_tc_25_4_v2"], "37_4": demo.results["ekc_tc_37_4"],
                   "45_3": demo.results["ekc_tc_45_3"]}
    first = {r["result_id"] for r in select_rows(reader, "v_timecourse_rates", owner="ekc", version=1)}
    assert first == {demo.results[k] for k in ("ekc_tc_25_4", "ekc_tc_37_4", "ekc_tc_45_3")}
    every = select_rows(reader, "v_timecourse_rates", include_all_versions=True)
    assert len({r["result_id"] for r in every}) == 5 and len(every) == 5 * len(FIT_SITES)
    every_status = [dict(r) for r in reader.execute("SELECT * FROM v_timecourse_rates_all")]
    key = lambda r: (r["result_id"], r["site"])  # noqa: E731
    assert sorted(every, key=key) == sorted(every_status, key=key)  # no failed timecourse result here
    one = select_rows(reader, "v_timecourse_rates", result_id=demo.results["ekc_tc_25_4"])
    assert {r["result_id"] for r in one} == {demo.results["ekc_tc_25_4"]}
    # A result ID picks that result whatever its status; the default never picks a failed one.
    failed = selected_results(reader, result_id=demo.results["abc_failed"])
    assert [r["status"] for r in failed] == ["failed"]
    task = selected_results(reader, task_id=demo.results["abc_task"], statuses=None)
    assert [r["result_id"] for r in task] == [demo.results["abc_pending"]]
    assert select_rows(reader, "v_mut_count", owner="abc") == []
    narrowed = select_rows(reader, "v_mut_count", Selection.of(owner="smf"), where="site = :site",
                           params={"site": 25}, order_by="sample_name")
    assert len(narrowed) == 7 and all(r["owner"] == "ppl_smf" for r in narrowed)


def test_selections_are_checked(reader):
    with pytest.raises(ReadError, match="Unknown result status"):
        Selection.of(statuses=["done"])
    with pytest.raises(ReadError, match="Versions start at 1"):
        Selection.of(version=0)
    with pytest.raises(ReadError, match="not a value view"):
        select_rows(reader, "v_results", owner="ekc")
    with pytest.raises(ReadError, match="not both"):
        select_rows(reader, "v_mut_count", Selection.of(owner="ekc"), version=1)


def test_timecourse_rates_carry_conditions_rounds_and_units(reader, demo):
    rows = select_rows(reader, "v_timecourse_rates", where="rg_label = '45_3' AND site = 25")
    (row,) = rows
    assert (row["construct"], row["temperature_c"], row["varies"], row["probe"], row["buffer"]) == (
        "4U_wt", 45.0, "time", "dms", "pH6.5_A")
    assert (row["best_fit_kind"], row["best_round"], row["reached_constrained"]) == ("round3_constrained",
                                                                                     "constrained", 1)
    assert row["kobs_per_s"] > 0 and math.isclose(math.log(row["kobs_per_s"]), row["ln_kobs"], rel_tol=1e-9)
    # kdeg is shared by the group: the site row has none, the round's group-level row gives it.
    assert row["kdeg_per_s"] == pytest.approx(1e-4 * math.exp(20 / 12), rel=1e-3)
    assert complete_rates(row)["kappa"] == pytest.approx(row["kobs_per_s"] / row["kdeg_per_s"], rel=1e-6)


def test_tempgrad_views(reader, demo):
    fits = select_rows(reader, "v_tempgrad_fits", order_by="site")
    assert [r["site"] for r in fits] == list(FIT_SITES[:6])
    fit = fits[0]
    assert (fit["fit_kind"], fit["series_source"], fit["construct"], fit["temperatures_c"],
            fit["n_temperatures"]) == ("arrhenius", "timecourse", "4U_wt", "25,37,45", 3)
    assert fit["ea_kcal_per_mol"] > 0 and fit["tm_c"] is None
    points = select_rows(reader, "v_tempgrad_points", where="site = :s", params={"s": fit["site"]},
                         order_by="temperature_c")
    assert [p["temperature_c"] for p in points] == [25.0, 37.0, 45.0]
    assert {p["value_units"] for p in points} == {"1/s"}
    assert [p["point_result_id"] for p in points] == [demo.results[k] for k in (
        "ekc_tc_25_4_v2", "smf_tc_37_4", "ekc_tc_45_3")]


def test_input_views(reader, demo):
    group = dict(reader.execute("SELECT * FROM v_reaction_groups WHERE rg_label = '52_1'").fetchone())
    assert (group["n_samples"], group["n_treated"], group["n_untreated"], group["reaction_time_s"]) == (8, 6, 2, None)
    sample = dict(reader.execute("SELECT * FROM v_samples WHERE sample_id = ?",
                                 (demo.samples[sorted(demo.samples)[0]],)).fetchone())
    assert sample["done_by_person"] == "ppl_ekc" and sample["reaction_groups"]


def test_old_view_names_are_kept(reader):
    site_rates = [dict(r) for r in reader.execute("SELECT * FROM v_probe_site_rates")]
    assert len(site_rates) == 48 and {"rg_label", "probe_conc_m", "kobs_per_s", "best_round"} <= set(site_rates[0])
    # Ordered: row order follows the random IDs, and untreated controls have probe_conc_m 0.
    modrates = reader.execute(
        "SELECT rg_label, probe_conc_m, fmod FROM v_probe_modrates ORDER BY probe_conc_m DESC LIMIT 1").fetchone()
    assert modrates["rg_label"] and modrates["probe_conc_m"] > 0
    assert _one(reader, "SELECT COUNT(*) FROM v_probe_modrates") == _one(reader, "SELECT COUNT(*) FROM v_mut_count")


def test_every_public_view_column_is_documented(reader):
    for name in views.PUBLIC_VIEWS:
        columns = [row[1] for row in reader.execute("PRAGMA temp.table_info(%s)" % name)]
        assert columns, name
        missing = [c for c in columns if c not in views.VIEW_DICTIONARY[name]]
        assert missing == [], (name, missing)


def test_rounds_match_the_timecourse_engine():
    assert {ROUND_FREE, ROUND_GLOBAL, ROUND_GLOBAL_PROFILED, ROUND_CONSTRAINED} == set(views.ROUNDS)
    assert views.ROUND_CONSTRAINED == ROUND_CONSTRAINED
    assert views.ROUND_LETTERS == timecourse_qc.ROUND_LETTER
    assert views.ROUND_LETTER_RANK == timecourse_qc.ROUND_RANK
    assert views.ROUND_LETTER_NAMES == timecourse_qc.ROUND_NAME
    for kind, (rank, _) in views.ROUNDS.items():
        assert rank == timecourse_qc.ROUND_RANK[timecourse_qc.ROUND_LETTER[kind]]


def test_complete_rates_fills_each_form_from_the_other():
    row = complete_rates({
        "kobs_per_s": None, "ln_kobs": math.log(0.2), "ln_kobs_err": 0.5, "kobs_err_per_s": None,
        "kdeg_per_s": 0.1, "ln_kdeg": None, "kappa": float("inf"), "ln_kappa": None, "r2": "nan",
        "fmod0": None, "ln_fmod0": None,
    })
    assert row["kobs_per_s"] == pytest.approx(0.2) and row["kobs_err_per_s"] == pytest.approx(0.1)
    assert row["ln_kdeg"] == pytest.approx(math.log(0.1))
    # Non-finite numbers become None and give nothing to derive.
    assert row["kappa"] is None and row["ln_kappa"] is None and row["r2"] is None
    assert row["fmod0"] is None and row["ln_fmod0"] is None
    assert complete_rates({"ln_kdeg": 1e6})["kdeg_per_s"] is None  # exp overflows: no value


def test_the_store_tables_are_views_across_files(reader):
    for name in schema.TABLE_NAMES:
        if name != "nerd_meta":
            reader.execute("SELECT * FROM %s LIMIT 1" % name).fetchall()
    assert json.loads(_one(reader, "SELECT settings_json FROM results WHERE step = 'tempgrad'"))["source"] == \
        "timecourse"
