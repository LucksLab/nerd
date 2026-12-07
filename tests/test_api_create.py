"""The create routes (§4 "Create"): one test per endpoint, through TestClient."""

from __future__ import annotations

import sqlite3

import pytest

pytest.importorskip("fastapi")

from tests import helpers_api_create as h  # noqa: E402
from tests.prompt_helpers import FakeCluster  # noqa: E402


@pytest.fixture
def api(tmp_path):
    return h.api_experiment(tmp_path)


@pytest.fixture
def listed(api):
    api.post("/list", {"source": "local", "dir": "fastq"})
    return api


@pytest.fixture
def ready(api):
    h.ready_draft(api.root)
    return api


def _rows(root, table):
    conn = sqlite3.connect(str(root / ".nerd" / "inputs.sqlite"))
    try:
        return conn.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
    finally:
        conn.close()


def _error(response, status):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error", "hint", "type"}
    return body


# ---------------------------------------------------------------- the draft

def test_get_draft(api):
    draft = api.draft()
    assert (draft["experiment"], draft["owner"], draft["can_edit"], draft["revision"]) == (
        api.exp, h.OWNER, True, 0)
    assert draft["rows"] == [] and draft["groups"] == [] and draft["source"] == "local"
    _error(api.client.get("/api/experiments/exp_%s/draft" % ("0" * 32)), 404)


def test_put_draft_and_a_stale_revision_is_409(listed):
    rows = listed.draft()["rows"]
    body = {"revision": 1, "label": "plate_7", "patterns": [h.DASH],
            "rows": [{"uid": rows[0]["uid"], "values": {"probe": "etoh"}}, {"values": {"sample_name": "new"}}]}
    response = listed.client.put(listed.url(), json=body)
    assert response.status_code == 200, response.text
    changed = response.json()
    assert changed["result"]["changed"] == ["label", "patterns", "rows"]
    draft = changed["draft"]
    assert (draft["revision"], draft["label"], draft["patterns"]) == (2, "plate_7", [h.DASH])
    assert [row["values"]["sample_name"] for row in draft["rows"]] == ["01-wt-25c-a-1-p", "new"]
    assert draft["rows"][0]["origins"]["probe"] == "manual"

    stale = _error(listed.client.put(listed.url(), json={"revision": 1, "label": "plate_8"}), 409)
    assert stale["type"] == "ConflictError" and "it is at revision 2" in stale["error"]
    assert "Reload the draft" in stale["hint"]
    assert listed.draft()["label"] == "plate_7"
    assert listed.client.put(listed.url(), json={"label": "no revision"}).status_code == 422


def test_a_non_owner_reads_the_draft_but_cannot_change_it(listed, monkeypatch):
    monkeypatch.setattr("nerd.api.deps.current_person", lambda: h.OTHER)
    draft = listed.draft()
    assert draft["can_edit"] is False and len(draft["rows"]) == 6
    writes = [("put", "", {"label": "x"}), ("post", "/list", {"source": "local", "dir": "fastq"}),
              ("post", "/patterns/apply", {"patterns": [h.DASH]}),
              ("post", "/fill", {"column": "probe", "value": "dms"}), ("post", "/groups/find", {}),
              ("post", "/import", {}), ("post", "/write-config", {})]
    for method, path, body in writes:
        response = getattr(listed.client, method)(listed.url(path), json=dict(body, revision=1))
        refused = _error(response, 403)
        assert refused["type"] == "NotOwnerError" and "Only the experiment owner (%s)" % h.OWNER in refused["error"]
    assert listed.revision() == 1
    preview = listed.client.post(listed.url("/patterns/preview"), json={"patterns": [h.DASH]})
    assert preview.status_code == 200 and preview.json()["matched"] == 3


# ---------------------------------------------------------------- step 1: source

def test_list_a_local_folder(api):
    result = api.post("/list", {"source": "local", "dir": "fastq"})
    assert (result["result"]["files"], result["result"]["pairs"], result["result"]["unpaired"]) == (12, 6, [])
    assert result["draft"]["revision"] == 1 and len(result["draft"]["rows"]) == 6
    named = api.post("/list", {"names": ["a", "b"]})
    assert named["result"]["added"] == 2 and named["draft"]["counts"]["rows"] == 2
    bad = _error(api.client.post(api.url("/list"), json={"revision": 2, "source": "local", "dir": "nowhere"}), 400)
    assert "is not a folder on this computer" in bad["error"]


def test_list_a_folder_on_quest(tmp_path, monkeypatch):
    api = h.api_experiment(tmp_path, quest=True)
    cluster = FakeCluster(files={h.QUEST_DIR: h.fastq_names()[:-1]})
    monkeypatch.setattr("nerd.settings.remote.default_runner_factory", lambda: cluster.factory)
    result = api.post("/list", {"source": "quest", "dir": h.QUEST_DIR})["result"]
    assert (result["files"], result["pairs"]) == (11, 5)
    assert result["unpaired"] == ["06_wt_37C_rep2_tp3_m_R1.fastq.gz"]
    assert (result["source"], result["fq_source"]) == ("quest", "remote_hpc:quest")
    assert cluster.commands() == ["find %s -maxdepth 1 -type f -print" % h.QUEST_DIR]
    assert api.draft()["source"] == "quest"


# ---------------------------------------------------------------- step 2: names

def test_preview_several_patterns(listed):
    response = listed.client.post(listed.url("/patterns/preview"), json={"patterns": [h.DASH, h.UNDERSCORE]})
    assert response.status_code == 200, response.text
    preview = response.json()
    assert [item["matched"] for item in preview["patterns"]] == [3, 3]
    assert [row["pattern"] for row in preview["rows"]] == [0, 0, 0, 1, 1, 1]
    assert (preview["matched"], preview["total"], preview["unmatched"], preview["revision"]) == (6, 6, [], 1)
    one = listed.client.post(listed.url("/patterns/preview"), json={"patterns": [h.DASH], "limit": 2}).json()
    assert len(one["rows"]) == 2 and [item["sample_name"] for item in one["unmatched"]] == h.UNDERSCORE_NAMES
    assert listed.revision() == 1  # a preview changes nothing


def test_suggest_a_pattern(listed):
    response = listed.client.post(listed.url("/patterns/suggest"), json={"patterns": [h.DASH]})
    assert response.status_code == 200, response.text
    found = response.json()
    assert found["name"] == h.UNDERSCORE_NAMES[0] and found["based_on"] == h.DASH
    assert found["pattern"] == "[id]_[construct]_[temp]C_[replicate]_[tp_num]_[treated]"
    assert (found["reads"], found["unread"]) == (3, 3)


def test_apply_several_patterns(listed):
    applied = listed.post("/patterns/apply", {"patterns": [h.DASH, h.UNDERSCORE]})
    assert applied["result"]["matched"] == 6 and applied["result"]["unmatched_rows"] == []
    assert [entry["matched"] for entry in applied["result"]["patterns"]] == [3, 3]
    rows = applied["draft"]["rows"]
    assert [row["pattern"] for row in rows] == [h.DASH] * 3 + [h.UNDERSCORE] * 3
    assert applied["draft"]["patterns"] == [h.DASH, h.UNDERSCORE]
    partial = listed.post("/patterns/apply", {"patterns": [h.DASH]})
    assert [item["sample_name"] for item in partial["result"]["unmatched_rows"]] == h.UNDERSCORE_NAMES
    bad = _error(listed.client.post(listed.url("/patterns/apply"),
                                    json={"revision": listed.revision(), "patterns": ["[nope]"]}), 400)
    assert "Pattern 1 ([nope])" in bad["error"]


# ---------------------------------------------------------------- tokens

def test_get_tokens(api):
    response = api.client.get("/api/tokens")
    assert response.status_code == 200
    tokens = {item["name"]: item for item in response.json()["tokens"]}
    assert tokens["temp"]["column"] == "temperature" and tokens["temp"]["source"] == "builtin"
    assert tokens["id"]["token"] == "[id]"


def test_post_a_token(api):
    response = api.client.post("/api/tokens/tube", json={"match": r"T\d+", "description": "Tube label."})
    assert response.status_code == 200, response.text
    assert response.json()["source"] == "user"
    names = {item["name"]: item["source"] for item in api.client.get("/api/tokens").json()["tokens"]}
    assert names["tube"] == "user"
    _error(api.client.post("/api/tokens/x", json={"column": "nope"}), 400)


def test_delete_a_token(api):
    api.client.post("/api/tokens/treated", json={"column": "treated", "values": {"plus": "1"}})
    response = api.client.delete("/api/tokens/treated")
    assert response.status_code == 200 and response.json() == {"deleted": "treated", "builtin_restored": True}
    _error(api.client.delete("/api/tokens/nope"), 404)
    _error(api.client.delete("/api/tokens/id"), 400)


# ---------------------------------------------------------------- step 3: details

def test_fill_a_column(listed):
    filled = listed.post("/fill", {"column": "probe", "value": "dms"})
    assert filled["result"] == {"column": "probe", "written": 6}
    some = listed.post("/fill", {"column": "RT", "value": "MRT", "rows": [1]})
    assert some["result"]["written"] == 1
    assert [row["values"]["RT"] for row in some["draft"]["rows"]][:2] == ["MRT", ""]
    _error(listed.client.post(listed.url("/fill"), json={"revision": 3, "column": "RT", "value": "x", "rows": [99]}),
           404)


# ---------------------------------------------------------------- step 4: groups and ladders

def _grouped(api):
    api.post("/patterns/apply", {"patterns": [h.DASH, h.UNDERSCORE]})
    h.fill_details(api.root)
    return api.post("/groups/find", {})


def test_find_groups(listed):
    found = _grouped(listed)
    assert found["result"]["groups"] == 2 and found["result"]["groups_without_ladder"] == ["25_1", "37_1"]
    labels = [(group["label"], group["varies"], group["rows"]) for group in found["draft"]["groups"]]
    assert labels == [("25_1", "time", [1, 2, 3]), ("37_1", "time", [4, 5, 6])]


def test_set_a_groups_ladder(listed):
    _grouped(listed)
    timed = listed.post("/groups/25_1/ladder", {"points_s": [0, 30, 60]})
    assert timed["result"]["ladder"] == {"name": "25_1", "points_s": [0.0, 30.0, 60.0]}
    assert [row["values"]["reaction_time"] for row in timed["draft"]["rows"][:3]] == [0, 30, 60]
    pasted = listed.post("/groups/37_1/ladder", {"text": "0, 1min, 2min", "name": "slow"})
    assert pasted["draft"]["groups"][1]["ladder"] == {"name": "slow", "points_s": [0.0, 60.0, 120.0]}
    cleared = listed.post("/groups/37_1/ladder", {})
    assert cleared["result"]["ladder"] is None and cleared["draft"]["groups"][1]["needs_ladder"] is True
    _error(listed.client.post(listed.url("/groups/99_9/ladder"), json={"revision": listed.revision(),
                                                                       "points_s": [1]}), 404)


def test_get_ladders(api, tmp_path):
    listed = api.client.get("/api/ladders").json()
    assert listed == {"ladders": [], "saves_to": "user", "lab": None, "warning": None}
    h.join_lab(tmp_path)
    assert api.client.get("/api/ladders").json()["saves_to"] == "lab"


def test_post_a_ladder(api, tmp_path):
    response = api.client.post("/api/ladders", json={"name": "DMS 25C", "points_s": [0, 30, 60]})
    assert response.status_code == 200, response.text
    assert (response.json()["saved_to"], response.json()["status"]) == ("user", "added")
    lab = h.join_lab(tmp_path)
    saved = api.client.post("/api/ladders", json={"name": "DMS 37C", "text": "0, 30s, 1min"}).json()
    assert saved["saved_to"] == "lab" and (lab / "registry" / "ladders" / "lad_dms-37c.yaml").is_file()
    names = [(item["name"], item["source"]) for item in api.client.get("/api/ladders").json()["ladders"]]
    assert names == [("DMS 37C", "lab"), ("DMS 25C", "user")]
    _error(api.client.post("/api/ladders", json={"name": "empty", "text": ""}), 400)


# ---------------------------------------------------------------- step 5: check, import, write

def test_check(listed):
    response = listed.client.post(listed.url("/check"))
    assert response.status_code == 200, response.text
    checks = response.json()["checks"]
    assert [(item["step"], item["ok"]) for item in checks] == [
        ("source", True), ("names", False), ("details", False), ("groups", False)]
    assert checks[0]["message"] == "6 FASTQ pairs listed."


def test_import(ready):
    planned = ready.post("/import", {"dry_run": True})
    assert planned["status"] == "dry_run" and _rows(ready.root, "samples") == 0
    imported = ready.post("/import")
    assert imported["ok"] is True and imported["status"] == "completed"
    assert (imported["counts"]["samples"], imported["counts"]["reaction_groups"]) == (6, 2)
    assert imported["draft"]["last_import"]["task_id"] == imported["task_id"]
    assert _rows(ready.root, "samples") == 6


def test_an_import_that_fails_writes_nothing(api):
    h.ready_draft(api.root)
    h.spoil_construct(api.root, sequence="aCGg")
    before = api.revision()
    refused = api.post("/import")
    assert (refused["ok"], refused["status"], refused["counts"]) == (False, "invalid", {})
    assert [item["line"] for item in refused["errors"]] == [
        "constructs row 1: construct WT: nt_info base 4 is U but the sequence has G there."]
    assert refused["draft"]["revision"] == before
    for table in ("samples", "sequencing_runs", "core_tasks"):
        assert _rows(api.root, table) == 0


def test_write_config(ready):
    written = ready.post("/write-config", {})
    assert written["sample_count"] == 6 and written["revision"] == ready.revision()
    assert all(path.startswith(str(ready.root)) for path in written["paths"])
    assert [path.rsplit("/", 1)[-1] for path in written["configs"]] == [
        "create_meta.yaml", "create_probing_samples.yaml"]
    ready.post("/fill", {"column": "probe", "value": ""})
    refused = _error(ready.client.post(ready.url("/write-config"), json={"revision": ready.revision()}), 400)
    assert "still need fixing" in refused["error"]
    assert ready.post("/write-config", {"ignore_errors": True, "csv": True})["mode"] == "csv"


# ---------------------------------------------------------------- new constructs, buffers, sequencing runs

def test_stage_a_construct_buffer_and_run_then_unstage(listed):
    listed.post("/patterns/apply", {"patterns": [h.DASH, h.UNDERSCORE]})
    listed.post("/fill", {"column": "buffer", "value": "HEPES_7.5"})
    listed.post("/fill", {"column": "sequencing_run_name", "value": "run1"})
    draft = listed.draft()
    assert draft["resolution"]["construct"] == {"wt": "missing"}
    assert draft["resolution"]["buffer"] == {"HEPES_7.5": "missing"}
    assert draft["resolution"]["sequencing_run_name"] == {"run1": "missing"}

    construct = {key: value for key, value in h.CONSTRUCT.items() if key != "nt_rows"}
    out = listed.post("/stage", {"entity_type": "construct", "record": construct, "nt_rows": h.CONSTRUCT["nt_rows"]})
    assert out["draft"]["resolution"]["construct"] == {"wt": "staged"}
    assert out["draft"]["staged"]["construct"][0]["nt_rows"][1]["base_region"] == "1"
    listed.post("/stage", {"entity_type": "buffer", "record": h.BUFFER})
    out = listed.post("/stage", {"entity_type": "sequencing_run", "record": h.RUN})
    assert out["draft"]["resolution"]["buffer"] == {"HEPES_7.5": "staged"}
    assert out["draft"]["resolution"]["sequencing_run_name"] == {"run1": "staged"}

    missing = listed.post("/stage", {"entity_type": "buffer", "record": {"name": "x"}}, status=400)
    assert "needs" in missing["error"]
    all_ones = dict(construct, disp_name="wt2", name="WT2")
    bad = listed.post("/stage", {"entity_type": "construct", "record": all_ones,
                                 "nt_rows": [dict(row, base_region="1") for row in h.CONSTRUCT["nt_rows"]]}, status=400)
    assert "primer sites" in bad["error"]

    out = listed.post("/unstage", {"entity_type": "sequencing_run", "value": "run1"})
    assert out["draft"]["resolution"]["sequencing_run_name"] == {"run1": "missing"}
    listed.post("/unstage", {"entity_type": "sequencing_run", "value": "run1"}, status=404)


def test_nt_rows_from_the_case_or_copied_from_a_construct(listed):
    client, url = listed.client, listed.url("/nt-rows")
    case = client.post(url, json={"sequence": "aCGu"}).json()
    assert case["source"] == "case" and [row["base_region"] for row in case["nt_rows"]] == ["0", "1", "1", "2"]
    template = [{"site": site, "base": base, "base_region": region}
                for site, base, region in zip((-1, 1, 2, 3), "ACGU", "0112")]
    construct = {key: value for key, value in h.CONSTRUCT.items() if key != "nt_rows"}
    listed.post("/stage", {"entity_type": "construct", "record": construct, "nt_rows": template})
    copied = client.post(url, json={"sequence": "GGGG", "copy_from": "wt"}).json()
    assert copied["source"] == "staged"
    assert [(row["site"], row["base"], row["base_region"]) for row in copied["nt_rows"]] == [
        (-1, "G", "0"), (1, "G", "1"), (2, "G", "1"), (3, "G", "2")]
    assert client.post(url, json={"sequence": "GG", "copy_from": "wt"}).status_code == 400
    assert client.post(url, json={"sequence": "GGGG", "copy_from": "nope"}).status_code == 404
    assert client.post(url, json={"sequence": ""}).status_code == 400


def test_entity_fields(api):
    body = api.client.get("/api/entity-fields").json()
    assert [field["name"] for field in body["fields"]["sequencing_run"]] == ["run_name", "date", "sequencer", "run_manager"]
    assert body["lookup"] == {"construct": "disp_name", "buffer": "disp_name", "sequencing_run": "run_name"}
    assert body["columns"]["sequencing_run"] == "sequencing_run_name"


def test_nt_rows_copied_from_a_lab_construct(listed, tmp_path):
    from nerd.settings.services import lab_add

    h.join_lab(tmp_path)
    lab_add("construct", name="hp1", disp_name="hp1", sequence="ggACGUcc")
    copied = listed.client.post(listed.url("/nt-rows"), json={"sequence": "AAAAAAAA", "copy_from": "hp1"})
    assert copied.status_code == 200, copied.text
    rows = copied.json()["nt_rows"]
    assert "".join(row["base"] for row in rows) == "AAAAAAAA"
    assert "".join(row["base_region"] for row in rows) == "00111122"
