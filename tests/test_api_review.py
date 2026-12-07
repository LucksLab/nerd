"""The review routes (B3b) over HTTP, against the demo experiment: one test per endpoint, plus 403, 404 and 409."""

import pytest

pytest.importorskip("fastapi")

from nerd.services import review  # noqa: E402

from tests.helpers_api_review import review_client, review_project  # noqa: E402


@pytest.fixture
def api(tmp_path_factory, tmp_path, monkeypatch):
    return review_client(review_project(tmp_path_factory, tmp_path), monkeypatch)


def _ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def _treated(api, label):
    tree = _ok(api.get("/experiments/%s/tree" % api.e))
    group = next(g for g in tree["groups"] if g["label"] == label)
    return group, [r for r in group["reactions"] if r["treated"]]


def test_tree(api):
    tree = _ok(api.get("/experiments/%s/tree" % api.e))
    assert tree["experiment"] == api.e and tree["kind"] == "probing"
    group = next(g for g in tree["groups"] if g["label"] == "37_4")
    assert set(group["progress"]) == {"mut_count", "timecourse", "tempgrad"}
    assert group["progress"]["timecourse"]["state"] == "ran"
    assert group["reactions"][0]["sequencing_samples"][0]["progress"]["mut_count"]["state"] == "accepted"
    assert tree["nmr_reactions"]
    smf = _ok(api.get("/experiments/%s/tree" % api.e, params={"owner": "smf"}))
    assert next(g for g in smf["groups"] if g["label"] == "25_4")["progress"]["timecourse"]["state"] == "none"


def test_tree_series(api):
    tree = _ok(api.get("/experiments/%s/tree" % api.e))
    (series,) = tree["series"]
    assert set(series) == {"id", "label", "source", "group_ids", "nmr_reaction_ids", "temperatures_c", "progress"}
    assert series["progress"]["tempgrad"]["result_id"] == api.project.results["ekc_tempgrad"]
    group = next(g for g in tree["groups"] if g["label"] == "37_4")
    assert group["progress"]["tempgrad"]["series"] == [series["id"]] and group["id"] in series["group_ids"]


def test_results_list(api):
    body = _ok(api.get("/experiments/%s/results" % api.e, params={"step": "timecourse"}))
    ids = {r["id"] for r in body["results"]}
    assert api.project.results["ekc_tc_25_4_v2"] in ids and api.project.results["ekc_tc_25_4"] not in ids
    row = next(r for r in body["results"] if r["id"] == api.project.results["ekc_tc_25_4_v2"])
    assert (row["is_latest"], row["fresh"], row["accepted"]) == (True, True, False)
    assert row["subject"]["label"] == "25_4" and row["person"]["netid"] == "ekc"
    every = _ok(api.get("/experiments/%s/results" % api.e,
                        params={"step": "timecourse", "subject": "25_4", "latest": "false"}))
    assert {r["version"] for r in every["results"]} == {1, 2}
    mine = _ok(api.get("/experiments/%s/results" % api.e, params={"owner": "smf", "step": "timecourse"}))
    assert {r["owner"] for r in mine["results"]} == {"ppl_smf"}


def test_result_with_payload(api):
    body = _ok(api.get("/results/%s" % api.project.results["ekc_tc_37_4"]))
    assert body["step"] == "timecourse" and body["payload"]["best_round"] == "constrained"
    assert body["payload"]["kdeg"]["value_per_s"] > 0 and body["changes"] is None
    counts = _ok(api.get("/results/%s" % api.project.results["ekc_count_first"]))
    assert counts["accepted_via"] == "qc"
    assert [m["name"] for m in counts["payload"]["metrics"]] == ["median_depth", "median_mutation_rate"]
    assert api.get("/results/res_%s" % ("0" * 32)).status_code == 404


def test_payloads_give_the_curves(api):
    sites = _ok(api.get("/results/%s" % api.project.results["ekc_tc_37_4"]))["payload"]["sites"]
    assert sites[0]["kappa"] > 0 and sites[0]["fmod0"] is not None and sites[0]["kdeg_per_s"] > 0
    trace = _ok(api.get("/results/%s" % api.project.results["ekc_nmr_37"]))["payload"]["trace"]
    assert len(trace["t_s"]) == len(trace["values"]) == len(trace["fitted"]) and trace["units"] == "a.u."


def test_accept(api):
    rid = api.project.results["ekc_tc_45_3"]
    body = _ok(api.post("/results/%s/accept" % rid))
    assert (body["accepted"], body["pick"], body["changed"]) == (True, "picked", True)


def test_accept_someone_elses_result_is_403(api):
    response = api.post("/results/%s/accept" % api.project.results["smf_tc_37_4"])
    assert response.status_code == 403
    assert response.json()["type"] == "PickError"


def test_accept_an_older_version_is_409(api):
    response = api.post("/results/%s/accept" % api.project.results["ekc_tc_25_4"])
    assert response.status_code == 409 and "newer" in response.json()["error"]


def test_unaccept(api):
    rid = api.project.results["ekc_tc_45_3"]
    _ok(api.post("/results/%s/accept" % rid))
    body = _ok(api.post("/results/%s/unaccept" % rid))
    assert (body["accepted"], body["pick"], body["fresh"]) == (False, None, True)


def test_reject(api):
    v1, v2 = api.project.results["ekc_tc_25_4"], api.project.results["ekc_tc_25_4_v2"]
    assert _ok(api.post("/results/%s/reject" % v2))["pick"] == "rejected"
    # The version before it is current again, so it can be accepted now.
    assert _ok(api.post("/results/%s/accept" % v1))["accepted"] is True


def test_residuals(api):
    body = _ok(api.get("/results/%s/residuals" % api.project.results["ekc_tc_37_4"]))
    assert len(body["cells"]) == len(body["samples"]) and len(body["cells"][0]) == len(body["sites"])
    assert body["threshold"]["warn"] == 3.0 and body["threshold"]["source"] == "default"
    assert api.get("/results/%s/residuals" % api.project.results["ekc_tempgrad"]).status_code == 400


def test_kdeg_context(api):
    body = _ok(api.get("/results/%s/kdeg-context" % api.project.results["ekc_tc_37_4"]))
    assert body["chosen"] is None and body["candidates"]
    assert {c["kind"] for c in body["candidates"]} >= {"timecourse", "nmr"}
    assert body["kdeg"]["checks"] and body["free_round_kdeg"]


def test_staged_list(api):
    group, treated = _treated(api, "45_3")
    _ok(api.post("/experiments/%s/staged" % api.e, json={"kind": "sample", "sample_id": treated[0]["id"],
                                                         "group_id": group["id"], "reason": "bubble"}))
    body = _ok(api.get("/experiments/%s/staged" % api.e, params={"group": "45_3"}))
    assert [row["sample_id"] for row in body["staged"]] == [treated[0]["id"]]
    assert _ok(api.as_person("smf").get("/experiments/%s/staged" % api.e))["staged"] == []


def test_stage(api):
    _, treated = _treated(api, "45_3")
    body = _ok(api.post("/experiments/%s/staged" % api.e, json={
        "kind": "point", "sample_id": treated[1]["id"], "site": 28, "valtype": "modrate", "reason": "spike"}))
    (row,) = body["staged"]
    assert (row["kind"], row["site"], row["created"], row["group_label"]) == ("point", 28, True, "45_3")
    bad = api.post("/experiments/%s/staged" % api.e, json={"kind": "point", "sample_id": treated[1]["id"]})
    assert bad.status_code == 400
    unknown = api.post("/experiments/%s/staged" % api.e, json={"kind": "sample", "sample_id": "nope"})
    assert unknown.status_code == 404


def test_unstage(api):
    _, treated = _treated(api, "45_3")
    (row,) = _ok(api.post("/experiments/%s/staged" % api.e, json={"kind": "sample",
                                                                  "sample_id": treated[0]["id"]}))["staged"]
    assert api.as_person("smf").delete("/staged/%s" % row["id"]).status_code == 403
    assert _ok(api.as_person("ekc").delete("/staged/%s" % row["id"]))["id"] == row["id"]
    assert api.delete("/staged/%s" % row["id"]).status_code == 404


def test_refit(api):
    group, treated = _treated(api, "45_3")
    _ok(api.post("/experiments/%s/staged" % api.e, json={"kind": "sample", "sample_id": treated[0]["id"],
                                                         "group_id": group["id"], "reason": "bubble"}))
    body = _ok(api.post("/experiments/%s/groups/45_3/refit" % api.e))
    assert body["task_id"].startswith("tsk_") and len(body["staged"]) == 1 and body["group_label"] == "45_3"
    assert review.wait_refit(body["task_id"], timeout=300)
    assert _ok(api.get("/tasks/%s" % body["task_id"]))["state"] in ("completed", "completed_with_warnings")
    event = next(e for e in _ok(api.get("/experiments/%s/history" % api.e))["events"] if e["kind"] == "refit")
    result = _ok(api.get("/results/%s" % event["result_id"]))
    assert result["changes"]["refit_of"] == api.project.results["ekc_tc_45_3"] and result["fresh"]
    assert result["changes"]["dropped"][0]["reason"] == "bubble"
    assert api.post("/experiments/%s/groups/45_3/refit" % api.e).status_code == 400  # nothing staged now


def test_history(api):
    _ok(api.post("/results/%s/accept" % api.project.results["ekc_tc_45_3"]))
    _ok(api.as_person("smf").post("/results/%s/accept" % api.project.results["smf_tc_37_4"]))
    page = _ok(api.get("/experiments/%s/history" % api.e, params={"limit": 1}))
    assert page["events"][0]["person"]["netid"] == "smf" and page["next_before"]
    older = _ok(api.get("/experiments/%s/history" % api.e, params={"before": page["next_before"], "limit": 1}))
    assert older["events"][0]["kind"] == "accept" and older["events"][0]["person"]["netid"] == "ekc"
    assert api.get("/experiments/%s/history" % api.e, params={"limit": 0}).status_code == 422


def test_accepted(api):
    _ok(api.post("/results/%s/accept" % api.project.results["ekc_tc_45_3"]))
    body = _ok(api.get("/experiments/%s/accepted" % api.e, params={"step": "timecourse"}))
    assert [r["id"] for r in body["results"]] == [api.project.results["ekc_tc_45_3"]]


def test_unknown_experiment_is_404(api):
    assert api.get("/experiments/exp_%s/tree" % ("f" * 32)).status_code == 404


def test_openapi_names_the_review_models(api):
    schemas = _ok(api.get("/openapi.json"))["components"]["schemas"]
    assert {"TreeOut", "ResultList", "ResultFull", "VerdictOut", "ResidualsOut", "KdegContextOut", "StagedList",
            "StageOut", "RefitOut", "HistoryOut"} <= set(schemas)


def test_the_review_watchers_join_the_event_stream(api):
    from nerd.services import live

    assert review.watch_events in live.WATCHERS and review.watch_staged in live.WATCHERS
