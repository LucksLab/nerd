"""The review services without HTTP: verdicts, progress, staged drops, refit, residuals, k_deg, history."""

import json
import math

import pytest

from nerd.errors import NerdUserError, NotOwnerError
from nerd.read import open_project_reader, status_matrix
from nerd.read import progress as P
from nerd.services import progress as tree_service
from nerd.services import review
from nerd.store import PickError
from nerd.store.connect import open_store, transaction
from nerd.steps.stores import inputs_path, results_path

from tests.helpers_api_review import review_project


@pytest.fixture
def project(tmp_path_factory, tmp_path):
    return review_project(tmp_path_factory, tmp_path)


def _row(project, result_id):
    return next(r for r in review.list_results(project.root, latest=False) if r["id"] == result_id)


def _refit(project, group, **options):
    """Refit, wait for the run and its settling, and return (the answer, the refit event)."""
    out = review.refit(project.root, group, person="ekc", **options)
    assert out["task_id"].startswith("tsk_") and review.wait_refit(out["task_id"], timeout=300)
    events = [e for e in review.history(project.root, limit=500)["events"]
              if e["kind"] == "refit" and e["detail"].get("task_id") == out["task_id"]]
    return out, (events[0] if events else None)


def _task_row(project, task_id, state):
    conn = open_store(results_path(project.root, "ekc"), "results", owner="ekc")
    try:
        with transaction(conn):
            conn.execute("INSERT OR REPLACE INTO core_tasks (id, owner, task_name, scope_kind, scope_id, output_dir, "
                         "label, state) VALUES (?, 'ppl_ekc', 'timecourse', 'reaction_group', ?, ?, 'refit', ?)",
                         (task_id, project.groups["45_3"], str(project.root), state))
    finally:
        conn.close()


# -- verdicts (S1, S2) -------------------------------------------------------

def test_mut_count_that_passed_qc_is_accepted_without_a_pick(project):
    row = _row(project, project.results["ekc_count_first"])
    assert (row["accepted"], row["accepted_via"], row["pick"], row["fresh"]) == (True, "qc", None, False)


def test_accept_then_a_newer_version_needs_a_new_verdict(project):
    v1, v2 = project.results["ekc_tc_25_4"], project.results["ekc_tc_25_4_v2"]
    assert _row(project, v2)["fresh"] and not _row(project, v1)["is_latest"]
    with pytest.raises(review.StaleResult, match="newer"):
        review.accept(v1, project=project.root, person="ekc")
    accepted = review.accept(v2, project=project.root, person="ekc")
    assert (accepted["accepted"], accepted["accepted_via"], accepted["pick"], accepted["fresh"]) == (
        True, "pick", "picked", False)
    # Rejecting the newest version makes the one before it current again.
    review.unaccept(v2, project=project.root, person="ekc")
    review.reject(v2, project=project.root, person="ekc")
    assert _row(project, v1)["is_latest"] and _row(project, v1)["fresh"]
    kinds = [e["kind"] for e in review.history(project.root)["events"] if not e["derived"]]
    assert kinds[:3] == ["reject", "unaccept", "accept"]


def test_only_the_owner_gives_a_verdict(project):
    with pytest.raises(PickError):
        review.accept(project.results["smf_tc_37_4"], project=project.root, person="ekc")
    with pytest.raises(NotOwnerError):
        review.reject(project.results["smf_tc_37_4"], project=project.root, person="ekc")


def test_running_and_failed_results_cannot_be_accepted(project):
    with pytest.raises(review.StaleResult, match="still pending"):
        review.accept(project.results["abc_pending"], project=project.root, person="abc")
    with pytest.raises(NerdUserError, match="nothing to accept"):
        review.accept(project.results["abc_failed"], project=project.root, person="abc")


def test_unaccept_without_a_verdict_changes_nothing(project):
    row = review.unaccept(project.results["ekc_tc_37_4"], project=project.root, person="ekc")
    assert row["changed"] is False
    assert not [e for e in review.history(project.root)["events"] if not e["derived"]]


def test_accepted_lists_everyones_accepted_results(project):
    review.accept(project.results["smf_tc_37_4"], project=project.root, person="smf")
    accepted = review.accepted_results(project.root, step="timecourse")
    assert [r["id"] for r in accepted] == [project.results["smf_tc_37_4"]]
    assert accepted[0]["person"]["netid"] == "smf"


# -- progress (S7) ------------------------------------------------------------

def test_progress_states_agree_between_status_and_tree(project):
    review.accept(project.results["ekc_tc_45_3"], project=project.root, person="ekc")
    with open_project_reader(project.root) as conn:
        rows = {row.label: row for row in status_matrix(conn).groups}
    assert rows["45_3"].cells["timecourse"].progress.state == P.ACCEPTED
    assert rows["25_4"].cells["timecourse"].progress.state == P.RAN
    assert rows["10_1"].cells["timecourse"].progress.state == P.NONE
    assert rows["52_1"].cells["mut_count"].progress.state == P.RUNNING
    assert rows["70_3"].cells["mut_count"].progress.state == P.ACCEPTED
    tree = tree_service.tree(project.root)
    by_label = {g["label"]: g for g in tree["groups"]}
    assert by_label["45_3"]["progress"]["timecourse"]["state"] == "accepted"
    assert by_label["25_4"]["progress"]["timecourse"]["fresh"] == 1
    counts = by_label["70_3"]["progress"]["mut_count"]
    assert (counts["state"], counts["n_accepted"], counts["n_total"]) == ("accepted", 7, 7)
    reaction = by_label["70_3"]["reactions"][0]
    assert reaction["progress"]["mut_count"]["state"] == "accepted"
    assert reaction["sequencing_samples"][0]["id"] == reaction["id"]
    assert by_label["10_1"]["progress"]["tempgrad"]["state"] == "none"
    assert tree["nmr_reactions"][0]["progress"]["nmr_kinetic_fit"]["state"] in ("ran", "none")


def test_tree_lists_each_tempgrad_series_with_its_groups_and_progress(project):
    tree = tree_service.tree(project.root)
    (series,) = tree["series"]
    assert series["source"] == "timecourse" and series["id"].startswith("timecourse|4U_wt=con_")
    assert series["label"] == "4U_wt · schwalbe-bistris · dms · 25–45 °C"
    assert series["temperatures_c"] == [25.0, 37.0, 45.0] and series["nmr_reaction_ids"] == []
    assert sorted(series["group_ids"]) == sorted(project.groups[label] for label in ("25_4", "37_4", "45_3"))
    progress = series["progress"]["tempgrad"]
    assert (progress["state"], progress["result_id"], progress["owner"], progress["version"]) == (
        "ran", project.results["ekc_tempgrad"], "ppl_ekc", 1)
    by_label = {g["label"]: g for g in tree["groups"]}
    assert by_label["25_4"]["progress"]["tempgrad"]["series"] == [series["id"]]
    assert by_label["10_1"]["progress"]["tempgrad"]["series"] == []
    assert "series" not in by_label["25_4"]["progress"]["timecourse"]
    assert all(n["progress"]["tempgrad"]["series"] == [] for n in tree["nmr_reactions"])
    assert tree_service.tree(project.root, owner="smf")["series"] == []


def test_tree_lists_an_nmr_series_under_its_reactions(project):
    from nerd.steps import tempgrad as tg
    from nerd.steps.stores import Workspace

    reactions = [project.nmr[t] for t in (25.0, 30.0, 37.0)]
    with Workspace(project.root, "ekc") as ekc:
        unit = tg.select_tempgrad(ekc, source="nmr", nmr_reactions=reactions, fits=[{"mode": "arrhenius"}])
        result_id = tg.record_tempgrad(ekc, unit, tg.run_tempgrad(unit)).result_id
    tree = tree_service.tree(project.root)
    series = next(s for s in tree["series"] if s["source"] == "nmr")
    assert series["id"].startswith("nmr|deg|none@") and series["label"] == "NMR deg · dms · 25–37 °C"
    assert sorted(series["nmr_reaction_ids"]) == sorted(reactions) and series["group_ids"] == []
    assert series["progress"]["tempgrad"]["result_id"] == result_id
    reaction = next(n for n in tree["nmr_reactions"] if n["id"] == project.nmr[30.0])
    assert reaction["progress"]["tempgrad"]["series"] == [series["id"]]


def test_series_labels():
    label = tree_service.series_label
    assert label("endpoint|4U_wt=con_0123456789abcdef|buf_pH6.5_A|prb_dms@0.0158527M|MRT|add_ztp@1mM|t600s|"
                 "rep1|10,25,80C") == "4U_wt · pH6.5_A · dms · t 600 s · ztp · 10–80 °C"
    assert label("nmr|add|ATP@0.005M|buf_x|prb_dms@0.0156M|-|rep1+2|20,37,48C") == "NMR add · ATP · dms · 20–48 °C"
    assert label("not a key") == "not a key"
    assert tree_service.series_temperatures("nmr|add|ATP@0.005M|buf_x|prb_dms@1M|-|rep1|20,37.5C") == [20.0, 37.5]


def test_a_sample_the_fit_left_out_is_excluded(project):
    group = project.groups["37_4"]
    with open_project_reader(project.root) as conn:
        sample = conn.execute("SELECT sample_id FROM temp.reaction_group_members WHERE group_id = ? "
                              "ORDER BY sample_id LIMIT 1", (group,)).fetchone()[0]
    review.stage(project.root, person="ekc", kind="sample", sample_id=sample, group_id=group, reason="bubble")
    _refit(project, group)
    with open_project_reader(project.root) as conn:
        cell = {row.label: row for row in status_matrix(conn).groups}["37_4"].cells["mut_count"]
    assert cell.subjects[sample].state == P.EXCLUDED
    assert cell.progress.counts[P.EXCLUDED] == 1 and cell.progress.state == P.ACCEPTED
    # left out of the fit, it keeps its mut count: the table shows its result and metrics, not "not run"
    left = cell.subjects[sample]
    assert left.result_id and left.result_id.startswith("res_") and left.version
    assert left.to_dict()["result_id"] == left.result_id


def test_a_mut_count_list_carries_its_metrics(project):
    rows = review.list_results(project.root, step="mut_count")
    with open_project_reader(project.root) as conn:
        stored: dict = {}
        for rid, name in conn.execute("SELECT result_id, name FROM temp.mut_count_metrics"):
            stored.setdefault(str(rid), set()).add(str(name))
    assert stored, "the fixture's mut counts recorded metrics"
    for r in rows:
        assert set(r.get("metrics") or {}) == stored.get(r["id"], set())


def test_aggregate_states():
    ran, done, none = P.Progress(P.RAN), P.Progress(P.ACCEPTED), P.Progress(P.NONE)
    assert P.aggregate([done, done]).state == P.ACCEPTED
    assert P.aggregate([done, ran]).state == P.RAN
    assert P.aggregate([done, none]).state == P.PARTIAL
    assert P.aggregate([none, P.excluded()]).state == P.NONE
    assert P.aggregate([P.excluded()]).state == P.EXCLUDED
    assert P.aggregate([done, P.Progress(P.RUNNING)]).state == P.RUNNING
    assert P.aggregate([]).state == P.NONE


# -- staged drops and refit (S3) ------------------------------------------------

def _members(project, label):
    with open_project_reader(project.root) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT s.id, s.sample_name, s.reaction_time_s FROM temp.reaction_group_members m JOIN temp.samples s "
            "ON s.id = m.sample_id WHERE m.group_id = ? AND s.treated = 1 ORDER BY s.reaction_time_s",
            (project.groups[label],))]


def test_stage_list_and_unstage(project):
    sample = _members(project, "45_3")[1]
    (staged,) = review.stage(project.root, person="ekc", kind="point", sample_id=sample["sample_name"],
                             site=25, valtype="modrate", reason="spike")
    assert staged["group_id"] == project.groups["45_3"] and staged["created"]
    assert review.stage(project.root, person="ekc", kind="point", sample_id=sample["id"], site=25,
                        valtype="modrate")[0]["created"] is False
    assert [r["id"] for r in review.list_staged(project.root, person="ekc")] == [staged["id"]]
    assert review.list_staged(project.root, person="smf") == []
    with pytest.raises(NotOwnerError):
        review.unstage(staged["id"], project=project.root, person="smf")
    with pytest.raises(review.ReviewNotFound):
        review.unstage("stg_" + "0" * 32, project=project.root, person="ekc")
    assert review.unstage(staged["id"], project=project.root, person="ekc")["reason"] == "spike"
    kinds = [e["kind"] for e in review.history(project.root)["events"] if not e["derived"]]
    assert kinds == ["unstage_drop", "stage_drop"]


def test_a_point_needs_a_known_site(project):
    sample = _members(project, "45_3")[1]
    with pytest.raises(NerdUserError, match="not a nucleotide"):
        review.stage(project.root, person="ekc", kind="point", sample_id=sample["id"], site=99999,
                     valtype="modrate")


def test_refit_drops_the_staged_rows_and_records_changes(project):
    group = project.groups["45_3"]
    first, second = _members(project, "45_3")[1:3]
    base = project.results["ekc_tc_45_3"]
    review.stage(project.root, person="ekc", kind="sample", sample_id=first["id"], group_id=group,
                 reason="bubble in the tube")
    review.stage(project.root, person="ekc", kind="point", sample_id=second["id"], group_id=group, site=25,
                 valtype="modrate", reason="spike")
    out, event = _refit(project, "45_3")
    assert out["refit_of"] == base and len(out["staged"]) == 2
    assert review.list_staged(project.root, person="ekc") == []
    result = review.get_result(project.root, event["result_id"])
    assert result["status"] in ("completed", "completed_with_warnings") and result["version"] == 2
    notes = result["settings"]["notes"]
    assert notes["refit_of"] == base
    assert [d["reason"] for d in notes["drops"]] == ["bubble in the tube", "spike"]
    assert {"kind": "sample", "id": first["id"], "role": "excluded"} in result["uses"]
    assert any(spec.startswith(second["id"] + ":25_") for spec in result["settings"]["outliers"])
    changes = result["changes"]
    assert changes["refit_of"] == base and len(changes["dropped"]) == 2
    assert changes["median_r2_before"] is not None and changes["median_r2_after"] is not None
    assert isinstance(changes["n_sites_moved"], int)
    assert event["detail"]["n_dropped"] == 2 and event["detail"]["refit_of"] == base
    # Settling again finds nothing left to do.
    assert review.finish_refit(out["task_id"], project=project.root, person="ekc") == []


def test_drops_a_running_refit_uses_wait_for_it(project):
    group = project.groups["45_3"]
    sample = _members(project, "45_3")[1]
    (row,) = review.stage(project.root, person="ekc", kind="sample", sample_id=sample["id"], group_id=group)
    task_id = "tsk_" + "1" * 32
    _task_row(project, task_id, "running")
    conn = open_store(results_path(project.root, "ekc"), "results", owner="ekc")
    try:
        from nerd.store import review as store_review

        assert store_review.claim_staged(conn, [row["id"]], task_id, by="ekc") == [row["id"]]
        conn.commit()
    finally:
        conn.close()
    (listed,) = review.list_staged(project.root, person="ekc")
    assert (listed["task_id"], listed["task_state"]) == (task_id, "running")
    with pytest.raises(review.StaleResult, match="still running"):
        review.refit(project.root, "45_3", person="ekc")
    with pytest.raises(review.StaleResult, match="is using"):
        review.unstage(row["id"], project=project.root, person="ekc")
    # The refit failed: its drop waits for the next one again.
    _task_row(project, task_id, "failed")
    assert review.finish_refit(task_id, project=project.root, person="ekc")[0]["released"] == 1
    assert review.list_staged(project.root, person="ekc")[0]["task_id"] is None


def test_refit_with_nothing_staged_is_refused(project):
    with pytest.raises(NerdUserError, match="Nothing is staged"):
        review.refit(project.root, "45_3", person="ekc")


def test_refit_with_a_kdeg_seed_records_the_use(project):
    seed = project.results["ekc_nmr_37"]
    out, event = _refit(project, "37_4", kdeg_seed=seed)
    assert out["kdeg_seed"] == seed and event["detail"]["kdeg_seed"] == seed and event["detail"]["n_dropped"] == 0
    result = review.get_result(project.root, event["result_id"])
    assert {"kind": "result", "id": seed, "role": "kdeg_seed"} in result["uses"]
    assert result["settings"]["global_metadata"]["initial_kdeg_source"] == "nmr:%s" % seed
    kdeg = result["payload"]["kdeg"]
    assert kdeg["reference"]["result_id"] == seed and kdeg["nmr_ratio"] is not None
    fold = next(c for c in kdeg["checks"] if c["name"] == "kdeg_reference_fold")
    assert fold["value"] >= 1.0 and fold["source"] == "default"


def test_notes_alone_are_a_cache_hit(project):
    group = project.groups["45_3"]
    sample = _members(project, "45_3")[1]
    review.stage(project.root, person="ekc", kind="sample", sample_id=sample["id"], group_id=group, reason="a")
    _, first = _refit(project, "45_3")
    review.stage(project.root, person="ekc", kind="sample", sample_id=sample["id"], group_id=group, reason="b")
    _, again = _refit(project, "45_3", result_id=project.results["ekc_tc_45_3"])
    assert again["result_id"] == first["result_id"] and again["detail"]["cached"]
    assert review.list_staged(project.root, person="ekc") == []


# -- payloads, residuals and k_deg (S4, S5) ----------------------------------------

def test_result_payloads_by_step(project):
    mc = review.get_result(project.root, project.results["ekc_count_first"])["payload"]
    assert len(mc["reactivity"]["site"]) == len(mc["reactivity"]["modrate"]) == len(mc["reactivity"]["depth"])
    assert {m["name"] for m in mc["metrics"]} == {"median_depth", "median_mutation_rate"}  # from the profile
    assert mc["qc"]["status"] == "completed"
    tcp = review.get_result(project.root, project.results["ekc_tc_37_4"])["payload"]
    assert tcp["best_round"] == "constrained" and tcp["temperature_c"] == 37.0
    assert {r["round"] for r in tcp["rounds"]} >= {"free", "global", "constrained"}
    assert tcp["sites"][0]["kobs_per_s"] > 0
    kdeg = tcp["kdeg"]
    assert kdeg["n_sites"] == kdeg["n_sites_total"] == 16
    assert math.isclose(kdeg["half_life_s"], math.log(2) / kdeg["value_per_s"])
    # the share of sites in the global fit is shown (and which sites, below), not judged
    assert {c["name"] for c in kdeg["checks"]} == {"kdeg_ci95_rel", "global_chi2_red", "kdeg_reference_fold"}
    # the fit records the sites it fitted with one k_deg: every site here (no filters), as the count says
    assert kdeg["sites_used_from"] == "fit"
    assert len(kdeg["sites_used"]) == kdeg["n_sites"] == 16
    round1 = next(r for r in tcp["rounds"] if r["round_id"] == "round1_free")
    assert {s["site"] for s in kdeg["sites_used"]} <= {s["site"] for s in round1["sites"]}
    assert all(c["source"] == "default" for c in kdeg["checks"])
    tg = review.get_result(project.root, project.results["ekc_tempgrad"])["payload"]
    assert tg["series"]["source"] == "timecourse" and tg["sites"]
    nmr = review.get_result(project.root, project.results["ekc_nmr_37"])["payload"]
    assert nmr["k_per_s"] > 0 and nmr["reaction_type"] == "deg"


def test_timecourse_sites_give_the_model_params(project):
    from nerd.services.payloads import _model

    tcp = review.get_result(project.root, project.results["ekc_tc_37_4"])["payload"]
    rows = tcp["sites"] + [row for block in tcp["rounds"] for row in block["sites"]]
    assert rows and all({"kappa", "fmod0", "kdeg_per_s"} <= set(row) for row in rows)
    site = tcp["sites"][0]
    assert site["kappa"] > 0 and site["fmod0"] is not None
    assert math.isclose(site["kappa"] * site["kdeg_per_s"], site["kobs_per_s"], rel_tol=1e-6)
    t = 600.0
    curve = 1 - math.exp(-site["kappa"] * (1 - math.exp(-site["kdeg_per_s"] * t))) + site["fmod0"]
    params = {"kappa": site["kappa"], "kdeg": site["kdeg_per_s"], "fmod0": site["fmod0"]}
    assert math.isclose(curve, _model(t, params))


def test_nmr_payload_has_the_trace_and_the_fitted_curve(project):
    nmr = review.get_result(project.root, project.results["ekc_nmr_25"])["payload"]
    trace = nmr["trace"]
    assert set(trace) == {"t_s", "values", "species", "fitted", "units"}
    assert (trace["species"], trace["units"]) == ("dms", "a.u.")
    assert len(trace["t_s"]) == len(trace["values"]) == len(trace["fitted"]) > 10
    assert trace["t_s"][0] == 685.0 and trace["values"][0] == 175687.0  # the CSV's first row
    # lmfit_deg's curve, amplitude * exp(-k t), follows the data it was fitted to.
    assert math.isclose(trace["fitted"][-1], trace["fitted"][0] * math.exp(
        -nmr["k_per_s"] * (trace["t_s"][-1] - trace["t_s"][0])), rel_tol=1e-6)
    assert abs(trace["fitted"][0] - trace["values"][0]) / trace["values"][0] < 0.05


def _set_trace(project, reaction_id, path):
    conn = open_store(inputs_path(project.root), "inputs", owner="ekc")
    try:
        with transaction(conn):
            conn.execute("UPDATE nmr_trace_files SET path = ? WHERE nmr_reaction_id = ?", (path, reaction_id))
    finally:
        conn.close()


def test_a_long_nmr_trace_is_subsampled_and_a_missing_one_is_null(project):
    rows = ["time,peak_integral"] + ["%d,%g" % (60 * i, 1000 * math.exp(-0.001 * 60 * i)) for i in range(2001)]
    (project.root / "long.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    _set_trace(project, project.nmr[25.0], "experiment:long.csv")
    trace = review.get_result(project.root, project.results["ekc_nmr_25"])["payload"]["trace"]
    assert len(trace["t_s"]) == len(trace["values"]) == len(trace["fitted"]) == 500
    assert (trace["t_s"][0], trace["t_s"][-1]) == (0.0, 120000.0)
    _set_trace(project, project.nmr[25.0], "experiment:not-here.csv")
    assert review.get_result(project.root, project.results["ekc_nmr_25"])["payload"]["trace"] is None


def test_nmr_adduction_curve_is_the_plugins_ode():
    from pathlib import Path

    from nerd.pipeline.plugins.nmr_fit_kinetics import FitRequest, load_nmr_fit_plugin
    from nerd.services.payloads import _load_nmr_trace, _nmr_fitted

    folder = Path(__file__).resolve().parents[1] / "demo_folder" / "demo_data" / "nmr_ntp_adduction_data" \
        / "CTP_peak_percentages"
    fit = load_nmr_fit_plugin("ode_lsq_ntp_add").fit(FitRequest(
        reaction_id="r", files={"peak_trace": folder / "37_1_peak8.csv", "dms_trace": folder / "37_1_peakDMS.csv"},
        metadata={"ntp_conc": 0.005, "dms_conc": 0.01564}, params={}))
    frame = _load_nmr_trace("ode_lsq_ntp_add", folder / "37_1_peak8.csv")
    times = [float(t) for t in frame["time"]]
    fitted = _nmr_fitted("ode_lsq_ntp_add", times, {"k_value": fit.k_value, "k_deg": fit.diagnostics["k_deg"]},
                         {"substrate_concentration_m": 0.005, "probe_concentration_m": 0.01564})
    assert len(fitted) == len(times)
    assert max(abs(f - v) for f, v in zip(fitted, frame["peak"])) < 0.02
    assert _nmr_fitted("ode_lsq_ntp_add", times, {"k_value": fit.k_value}, {}) is None


def test_residuals_suggest_a_spiked_point(project):
    result_id = project.results["ekc_tc_45_3"]
    with open_project_reader(project.root) as conn:
        count, sample = conn.execute(
            "SELECT u.used_id, u.used_subject_id FROM temp.v_result_uses u JOIN temp.samples s "
            "ON s.id = u.used_subject_id WHERE u.result_id = ? AND u.role = 'counts' AND s.treated = 1 "
            "ORDER BY s.reaction_time_s LIMIT 1 OFFSET 2", (result_id,)).fetchone()
    conn = open_store(results_path(project.root, "ekc"), "results", owner="ekc")
    try:
        with transaction(conn):
            conn.execute("UPDATE mut_count_values SET fmod = fmod * 1.5 WHERE result_id = ? AND valtype = 'modrate' "
                         "AND site = 28", (count,))
    finally:
        conn.close()
    grid = review.residuals(project.root, result_id)
    assert len(grid["cells"]) == len(grid["samples"]) == len(grid["times"])
    assert [s["site"] for s in grid["sites"]] == list(range(20, 36))
    assert grid["threshold"]["warn"] == 3.0 and grid["threshold"]["placeholder"]
    assert {"sample_id": sample, "site": 28} in [{k: s[k] for k in ("sample_id", "site")} for s in grid["suggested"]]


def test_experiment_thresholds_replace_the_defaults(project):
    toml = project.root / ".nerd" / "experiment.toml"
    toml.write_text(toml.read_text() + "\n[qc.timecourse.residual_outlier_sd]\nwarn = 4.5\n")
    found = review.thresholds(project.root)
    assert found["residual_outlier_sd"]["warn"] == 4.5 and found["residual_outlier_sd"]["source"] == "experiment"
    assert found["kdeg_ci95_rel"]["source"] == "default"


def test_kdeg_context_lists_candidates_and_never_picks(project):
    result_id = project.results["ekc_tc_37_4"]
    context = review.kdeg_context(project.root, result_id)
    assert context["chosen"] is None and context["kdeg"]["value_per_s"] > 0
    kinds = {c["kind"] for c in context["candidates"]}
    assert {"timecourse", "nmr"} <= kinds
    assert all(c["result_id"] != result_id for c in context["candidates"])
    nmr_37 = next(c for c in context["candidates"] if c["kind"] == "nmr" and c["temperature_c"] == 37.0)
    assert nmr_37["match"]["same_probe"] and nmr_37["match"]["temperature_diff_c"] == 0
    assert len(context["free_round_kdeg"]) == 16
    assert {g["label"] for g in context["groups"]} >= {"25_4", "37_4", "45_3"}


def test_mut_count_metrics_in_the_dictionarys_order(project):
    result_id = project.results["ekc_count_first"]
    conn = open_store(results_path(project.root, "ekc"), "results", owner="ekc")
    try:
        with transaction(conn):
            conn.execute("INSERT INTO mut_count_metrics (result_id, name, value, units) VALUES (?, ?, ?, ?)",
                         (result_id, "read_pairs", 1.2e6, "pairs"))
    finally:
        conn.close()
    metrics = review.get_result(project.root, result_id)["payload"]["metrics"]
    assert [m["name"] for m in metrics] == ["read_pairs", "median_depth", "median_mutation_rate"]
    assert metrics[0]["units"] == "pairs" and metrics[0]["description"].startswith("Read pairs")


# -- the event stream's watchers ---------------------------------------------------------

def test_watchers_report_new_events_and_staged_changes(project):
    from nerd.services import live

    tracker = live.Tracker(project.root, "exp", watchers=[review.watch_events, review.watch_staged])
    assert tracker.poll() == []  # the first read only fills the memories
    review.accept(project.results["ekc_tc_45_3"], project=project.root, person="ekc")
    (message,) = tracker.poll()
    assert message["type"] == "event" and message["event"]["kind"] == "accept"
    assert message["event"]["person"]["netid"] == "ekc"
    sample = _members(project, "45_3")[1]
    review.stage(project.root, person="ekc", kind="sample", sample_id=sample["id"], group_id=project.groups["45_3"])
    types = [m["type"] for m in tracker.poll()]
    assert types == ["event", "staged"]
    assert tracker.poll() == []


# -- history (S8) ---------------------------------------------------------------------

def test_history_merges_everyone_with_runs_and_pages(project):
    review.accept(project.results["ekc_tc_45_3"], project=project.root, person="ekc")
    review.accept(project.results["smf_tc_37_4"], project=project.root, person="smf")
    first = review.history(project.root, limit=1)
    assert first["events"][0]["kind"] == "accept" and first["events"][0]["person"]["netid"] == "smf"
    second = review.history(project.root, before=first["next_before"], limit=1)
    assert second["events"][0]["person"]["netid"] == "ekc"
    everything = review.history(project.root, limit=500)["events"]
    runs = [e for e in everything if e["kind"] == "run"]
    assert runs and all(e["derived"] for e in runs)
    times = [e["at"] for e in everything]
    assert times == sorted(times, reverse=True)


def test_an_older_fit_s_global_sites_are_worked_out_from_its_settings(project):
    """Fits from before 0.3.12 did not record their global sites: the payload applies the same filters to round 1."""
    from nerd.services import payloads
    from nerd.steps import timecourse as tc

    rid = project.results["ekc_tc_37_4"]
    with open_project_reader(project.root) as conn:
        header = dict(conn.execute("SELECT * FROM temp.v_results WHERE result_id = ?", (rid,)).fetchone())
        found = tc.group_kdeg(conn, rid)
        recorded = {s for s, _ in found["global_sites"]}
        inferred, source = payloads._global_sites(conn, header, {k: v for k, v in found.items() if k != "global_sites"})
        assert source == "settings" and {s["site"] for s in inferred} == recorded
        # with an A/C filter and an R² threshold, only those sites
        header["settings_json"] = json.dumps({"engine_options": {"global_filters": {"bases": ["A", "C"], "r2_threshold": 0.9}}})
        picked, _ = payloads._global_sites(conn, header, {})
        bases = payloads._bases(conn, rid)
        r1 = {f["site"]: f["params"].get("diag:r2") for f in payloads.fits(conn, rid) if f["round"] == "round1_free"}
        assert {s["site"] for s in picked} == {s for s in recorded if bases[s] in "AC" and (r1[s] or 0) >= 0.9}
