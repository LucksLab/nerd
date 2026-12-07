"""The sample draft as services (nerd.services.draft), without HTTP."""

from __future__ import annotations

import json
import sqlite3

import pytest

from nerd.errors import ConflictError, NerdUserError, NotFoundError, NotOwnerError
from nerd.services import draft as svc
from tests import helpers_api_create as h
from tests.prompt_helpers import FakeCluster


@pytest.fixture
def root(tmp_path):
    return h.draft_experiment(tmp_path)


def _count(root, sql):
    path = root / ".nerd" / "inputs.sqlite"
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute(sql).fetchone()[0]
    finally:
        conn.close()


def _file(root):
    return json.loads((root / ".nerd" / svc.DRAFT_FILENAME).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the file and its revision

def test_a_new_experiment_has_an_empty_draft_at_revision_0(root):
    draft = svc.get(root)
    assert draft["revision"] == 0 and draft["rows"] == [] and draft["can_edit"] is True
    assert draft["owner"] == h.OWNER and draft["experiment"].startswith("exp_")
    assert not (root / ".nerd" / svc.DRAFT_FILENAME).exists()  # reading writes nothing


def test_each_change_raises_the_revision_and_a_stale_one_is_refused(root):
    listed = svc.list_fastqs(root, revision=0, source="local", dir="fastq")
    assert listed["draft"]["revision"] == 1
    assert _file(root)["revision"] == 1 and _file(root)["updated_by"] == h.OWNER
    svc.update(root, revision=1, label="plate_7")
    with pytest.raises(ConflictError) as stale:
        svc.update(root, revision=1, label="plate_8")
    assert "changed since revision 1; it is at revision 2" in str(stale.value)
    assert "Reload the draft" in stale.value.hint
    assert _file(root)["label"] == "plate_7" and _file(root)["revision"] == 2
    # revision=None skips the check (the old web UI, scripts).
    assert svc.update(root, revision=None, label="plate_8")["draft"]["revision"] == 3


def test_a_failed_change_saves_nothing(root):
    svc.list_fastqs(root, revision=None, source="local", dir="fastq")
    with pytest.raises(NerdUserError):
        svc.fill(root, column="no_such_column", value="x", revision=1)
    assert _file(root)["revision"] == 1


def test_only_the_owner_changes_the_draft_others_read_it(root):
    svc.list_fastqs(root, revision=None, source="local", dir="fastq")
    seen = svc.get(root, person=h.OTHER)
    assert seen["can_edit"] is False and len(seen["rows"]) == 6
    attempts = [
        lambda: svc.update(root, revision=1, label="mine", person=h.OTHER),
        lambda: svc.list_fastqs(root, revision=1, source="local", dir="fastq", person=h.OTHER),
        lambda: svc.apply_patterns(root, [h.DASH], revision=1, person=h.OTHER),
        lambda: svc.fill(root, column="probe", value="dms", revision=1, person=h.OTHER),
        lambda: svc.find_groups(root, revision=1, person=h.OTHER),
        lambda: svc.import_samples(root, revision=1, person=h.OTHER),
        lambda: svc.write_config(root, revision=1, person=h.OTHER),
    ]
    for attempt in attempts:
        with pytest.raises(NotOwnerError) as refused:
            attempt()
        assert "Only the experiment owner (%s)" % h.OWNER in str(refused.value)
    assert _file(root)["revision"] == 1
    # Reading steps are open to anyone.
    assert svc.preview_patterns(root, [h.DASH])["matched"] == 3
    assert svc.check(root)["checks"][0]["ok"] is True


def test_the_old_web_ui_session_shares_the_draft(root):
    from nerd.sheetbuilder.session import Session

    session = Session()
    session.connect(str(root), "sample_import")
    session.list_fastqs(source="local", dir="fastq")
    session.save_draft()
    assert svc.get(root)["revision"] == 1 and len(svc.get(root)["rows"]) == 6
    svc.update(root, revision=1, label="from the terminal")
    session.label = "from the browser"
    with pytest.raises(ConflictError):
        session.save_draft()
    assert svc.get(root)["label"] == "from the terminal"


# ---------------------------------------------------------------- step 1: source

def test_a_local_folder_is_listed_and_paired(root):
    (root / "fastq" / "07-lonely_R1.fastq.gz").write_text("@r\n")
    listed = svc.list_fastqs(root, revision=None, source="local", dir="fastq")["result"]
    assert (listed["files"], listed["pairs"], listed["unpaired"]) == (13, 6, ["07-lonely_R1.fastq.gz"])
    assert listed["source"] == "local" and listed["fq_dir"] == str((root / "fastq").resolve())
    with pytest.raises(NerdUserError) as missing:
        svc.list_fastqs(root, revision=None, source="local", dir="nowhere")
    assert "is not a folder on this computer" in str(missing.value)


def test_a_listing_or_plain_names_also_fill_the_rows(root):
    listed = svc.list_fastqs(root, revision=None, listing=h.fastq_names(h.DASH_NAMES))
    assert (listed["result"]["files"], listed["result"]["pairs"]) == (6, 3)
    named = svc.list_fastqs(root, revision=None, names="a\nb\n\nc\n")
    assert named["result"]["added"] == 3
    assert [row["values"]["sample_name"] for row in named["draft"]["rows"]] == ["a", "b", "c"]
    with pytest.raises(NerdUserError):
        svc.list_fastqs(root, revision=None, listing="README.txt\n")


def test_a_folder_on_quest_is_listed_over_ssh(tmp_path, monkeypatch):
    root = h.draft_experiment(tmp_path, quest=True)
    cluster = FakeCluster(files={h.QUEST_DIR: h.fastq_names() + ["notes.txt"]})
    monkeypatch.setattr("nerd.settings.remote.default_runner_factory", lambda: cluster.factory)

    listed = svc.list_fastqs(root, revision=None, source="quest", dir=h.QUEST_DIR)
    result = listed["result"]
    assert (result["files"], result["pairs"], result["unpaired"]) == (12, 6, [])
    assert (result["source"], result["fq_source"], result["fq_dir"]) == ("quest", "remote_hpc:quest", h.QUEST_DIR)
    assert cluster.calls == [("quest-nerd", "find %s -maxdepth 1 -type f -print" % h.QUEST_DIR)]
    assert {row["values"]["fq_source"] for row in listed["draft"]["rows"]} == {"remote_hpc:quest"}

    with pytest.raises(NerdUserError) as missing:
        svc.list_fastqs(root, revision=None, source="quest", dir="/projects/b1044/none")
    assert "No such file or directory" in str(missing.value)
    assert missing.value.hint == "Check the folder's path on quest."
    with pytest.raises(NerdUserError) as unknown:
        svc.list_fastqs(root, revision=None, source="bigred", dir=h.QUEST_DIR)
    assert "nerd executor add bigred" in unknown.value.hint


# ---------------------------------------------------------------- step 2: names

def test_several_patterns_are_tried_in_order(root):
    svc.list_fastqs(root, revision=None, source="local", dir="fastq")
    one = svc.preview_patterns(root, [h.DASH])
    assert one["matched"] == 3 and [item["sample_name"] for item in one["unmatched"]] == h.UNDERSCORE_NAMES
    both = svc.preview_patterns(root, [h.DASH, h.UNDERSCORE])
    assert [item["matched"] for item in both["patterns"]] == [3, 3] and both["unmatched"] == []
    assert [row["pattern"] for row in both["rows"]] == [0, 0, 0, 1, 1, 1]
    assert both["rows"][4]["values"] == {"construct": "wt", "temperature": 37, "replicate": "2", "treated": 1}

    applied = svc.apply_patterns(root, [h.DASH, h.UNDERSCORE], revision=None)
    assert applied["result"]["matched"] == 6 and applied["result"]["unmatched_rows"] == []
    rows = applied["draft"]["rows"]
    assert [row["pattern_index"] for row in rows] == [0, 0, 0, 1, 1, 1]
    assert rows[0]["values"]["temperature"] == 25 and rows[0]["origins"]["temperature"] == "pattern"
    assert rows[3]["context"] == {"id": "04", "tp_num": 1}
    assert applied["draft"]["patterns"] == [h.DASH, h.UNDERSCORE]
    assert svc.check(root)["checks"][1] == {"step": "names", "ok": True,
                                            "message": "Every name read (2 patterns)."}

    # With the first pattern alone the others are listed, and their cells cleared.
    again = svc.apply_patterns(root, [h.DASH], revision=None)
    assert [item["sample_name"] for item in again["result"]["unmatched_rows"]] == h.UNDERSCORE_NAMES
    assert again["draft"]["rows"][3]["values"]["temperature"] == ""
    assert again["draft"]["counts"] == {"rows": 6, "unmatched": 3, "read": 3}
    names = svc.check(root)["checks"][1]
    assert names["ok"] is False and names["message"] == "3 names don't match a pattern, e.g. 04_wt_37C_rep2_tp1_p."


def test_a_pattern_that_does_not_compile_is_reported(root):
    svc.list_fastqs(root, revision=None, source="local", dir="fastq")
    preview = svc.preview_patterns(root, ["[nope]-[construct]", h.DASH])
    assert preview["patterns"][0]["error"] and preview["patterns"][1]["matched"] == 3
    with pytest.raises(NerdUserError) as bad:
        svc.apply_patterns(root, ["[nope]-[construct]"], revision=None)
    assert "Pattern 1 ([nope]-[construct])" in str(bad.value)


def test_a_pattern_is_suggested_for_a_name_none_reads(root):
    svc.list_fastqs(root, revision=None, source="local", dir="fastq")
    svc.apply_patterns(root, [h.DASH], revision=None)
    found = svc.suggest_pattern(root)
    assert found["name"] == "04_wt_37C_rep2_tp1_p" and found["based_on"] == h.DASH
    assert found["pattern"] == "[id]_[construct]_[temp]C_[replicate]_[tp_num]_[treated]"
    assert found["values"]["temperature"] == 37
    assert (found["reads"], found["unread"]) == (3, 3)
    # From the name alone, when no pattern is close.
    guess = svc.suggest_pattern(root, name="sampleX_25c_30min_p_S12", patterns=[])
    assert guess["based_on"] is None and guess["pattern"].endswith("[*]")
    svc.apply_patterns(root, [h.DASH, h.UNDERSCORE], revision=None)
    assert svc.suggest_pattern(root)["message"] == "Every name is read already."


# ---------------------------------------------------------------- tokens

def test_your_tokens_live_in_your_user_config(root):
    from nerd.settings.user import load_user_config
    from nerd.sheetbuilder.pattern import TokenRegistry

    saved = svc.save_token("tube", match=r"T\d+", description="Tube label.")
    assert saved["source"] == "user" and saved["replaces_builtin"] is False
    assert load_user_config().tokens["tube"] == {"match": r"T\d+", "description": "Tube label."}
    assert TokenRegistry.for_user().get("tube").match == r"T\d+"
    tokens = {item["name"]: item for item in svc.list_tokens()["tokens"]}
    assert tokens["tube"]["source"] == "user" and tokens["id"]["source"] == "builtin"

    over = svc.save_token("treated", column="treated", values={"PLUS": "1", "minus": "0"})
    assert over["replaces_builtin"] is True and over["values"] == {"plus": "1", "minus": "0"}
    assert svc.delete_token("treated") == {"deleted": "treated", "builtin_restored": True}
    with pytest.raises(NerdUserError) as builtin:
        svc.delete_token("id")
    assert "built-in" in str(builtin.value)
    with pytest.raises(NotFoundError):
        svc.delete_token("nope")
    with pytest.raises(NerdUserError):
        svc.save_token("bad name")
    with pytest.raises(NerdUserError):
        svc.save_token("x", column="not_a_column")


# ---------------------------------------------------------------- step 3: details

def test_fill_sets_a_column_on_every_row_or_some(root):
    svc.list_fastqs(root, revision=None, source="local", dir="fastq")
    filled = svc.fill(root, column="probe", value="dms", revision=None)
    assert filled["result"] == {"column": "probe", "written": 6}
    some = svc.fill(root, column="RT", value="MRT", rows=[1, 2], revision=None)
    assert some["result"]["written"] == 2
    assert [row["values"]["RT"] for row in some["draft"]["rows"]] == ["MRT", "MRT", "", "", "", ""]
    with pytest.raises(NotFoundError):
        svc.fill(root, column="RT", value="MRT", rows=[99], revision=None)
    with pytest.raises(NerdUserError) as unknown:
        svc.fill(root, column="prob", value="dms", revision=None)
    assert "Did you mean" in str(unknown.value) or "probe" in str(unknown.value)


def test_update_takes_hand_edits_and_deletes_rows_left_out(root):
    rows = svc.list_fastqs(root, revision=None, source="local", dir="fastq")["draft"]["rows"]
    edits = [{"uid": rows[0]["uid"], "values": {"probe": "etoh"}}, {"uid": rows[1]["uid"]},
             {"values": {"sample_name": "added"}}]
    changed = svc.update(root, revision=None, rows=edits)
    assert changed["result"]["changed"] == ["rows"]
    new_rows = changed["draft"]["rows"]
    assert [row["values"]["sample_name"] for row in new_rows] == ["01-wt-25c-a-1-p", "02-wt-25c-a-2-p", "added"]
    assert new_rows[0]["origins"]["probe"] == "manual"
    with pytest.raises(NerdUserError):
        svc.update(root, revision=None, rows=[{"uid": new_rows[0]["uid"], "values": {"nope": 1}}])
    with pytest.raises(NerdUserError) as missing:
        svc.update(root, revision=None, staged={"buffer": [{"name": "b"}]})
    assert "needs" in str(missing.value)


# ---------------------------------------------------------------- step 4: groups and ladders

def test_groups_are_found_and_given_their_times(root):
    svc.list_fastqs(root, revision=None, source="local", dir="fastq")
    svc.apply_patterns(root, [h.DASH, h.UNDERSCORE], revision=None)
    h.fill_details(root)
    found = svc.find_groups(root, revision=None)
    assert found["result"]["groups"] == 2 and found["result"]["groups_without_ladder"] == ["25_1", "37_1"]
    first, second = found["draft"]["groups"]
    assert (first["label"], first["rows"], first["timepoints"], first["needs_ladder"]) == (
        "25_1", [1, 2, 3], [1, 2, 3], True)
    assert first["fixed"] == {"buffer": "HEPES_7.5", "replicate": "a", "temperature": "25", "construct": "wt"}
    assert svc.check(root)["checks"][3]["message"] == "2 groups need reaction times: 25_1, 37_1."

    timed = svc.set_ladder(root, "25_1", revision=None, points=[0, 30, 60])
    assert timed["result"]["ladder"] == {"name": "25_1", "points_s": [0.0, 30.0, 60.0]}
    assert [row["values"]["reaction_time"] for row in timed["draft"]["rows"][:3]] == [0, 30, 60]
    svc.save_ladder("DMS 37C", text="0, 1min, 2min")
    by_name = svc.set_ladder(root, "37_1", revision=None, ladder="DMS 37C")
    assert by_name["draft"]["groups"][1]["ladder"] == {"name": "DMS 37C", "points_s": [0.0, 60.0, 120.0]}
    assert svc.check(root)["checks"][3]["ok"] is True
    cleared = svc.set_ladder(root, "37_1", revision=None)
    assert cleared["result"]["ladder"] is None
    assert [row["values"]["reaction_time"] for row in cleared["draft"]["rows"][3:]] == ["", "", ""]
    with pytest.raises(NotFoundError):
        svc.set_ladder(root, "99_9", revision=None, points=[1])
    with pytest.raises(NotFoundError):
        svc.set_ladder(root, "25_1", revision=None, ladder="no such ladder")


def test_saved_ladders_go_to_the_user_config_without_a_lab(root):
    from nerd.settings.user import load_user_config

    assert svc.list_ladders()["saves_to"] == "user"
    assert svc.save_ladder("fast", points=[0, 10])["status"] == "added"
    assert svc.save_ladder("fast", points=[0, 10])["status"] == "unchanged"
    saved = svc.save_ladder("fast", points=[0, 20])
    assert (saved["saved_to"], saved["status"]) == ("user", "replaced")
    assert [item["points_s"] for item in load_user_config().ladders] == [[0.0, 20.0]]
    assert [(item["name"], item["source"]) for item in svc.list_ladders()["ladders"]] == [("fast", "user")]


def test_saved_ladders_go_to_the_lab_registry_with_a_lab(root, tmp_path):
    lab = h.join_lab(tmp_path)
    listed = svc.list_ladders()
    assert listed["saves_to"] == "lab" and listed["lab"] == "Test Lab"
    saved = svc.save_ladder("DMS 25C", points=[0, 30, 60])
    assert (saved["saved_to"], saved["status"]) == ("lab", "added")
    entry = lab / "registry" / "ladders" / "lad_dms-25c.yaml"
    assert entry.is_file() and saved["ladder"]["added_by"] == h.OWNER
    assert svc.save_ladder("DMS 25C", points=[0, 30, 60])["status"] == "unchanged"
    with pytest.raises(NerdUserError) as changed:
        svc.save_ladder("DMS 25C", points=[0, 30])
    assert "never changed in place" in changed.value.hint
    assert [(item["name"], item["source"]) for item in svc.list_ladders()["ladders"]] == [("DMS 25C", "lab")]


# ---------------------------------------------------------------- step 5: check, import, write

def test_the_checklist_names_what_is_missing(root):
    empty = svc.check(root)
    assert [(item["step"], item["ok"]) for item in empty["checks"]] == [
        ("source", False), ("names", False), ("details", False), ("groups", False)]
    assert empty["checks"][0]["message"] == "No FASTQ folder listed yet."
    svc.list_fastqs(root, revision=None, source="local", dir="fastq")
    svc.apply_patterns(root, [h.DASH, h.UNDERSCORE], revision=None)
    details = svc.check(root)["checks"][2]
    assert details["ok"] is False and "probe is empty in 6 rows" in details["message"]
    h.ready_draft(root)
    ready = svc.check(root)
    assert ready["ok"] is True and all(item["ok"] for item in ready["checks"])
    assert ready["summary"]["samples"] == 6 and ready["summary"]["reaction_groups"] == ["25_1", "37_1"]


def test_import_brings_in_the_whole_draft(root):
    h.ready_draft(root)
    planned = svc.import_samples(root, revision=None, dry_run=True)
    assert planned["status"] == "dry_run" and planned["counts"]["samples"] == 6
    assert _count(root, "SELECT COUNT(*) FROM samples") == 0
    before = svc.get(root)["revision"]

    imported = svc.import_samples(root, revision=before)
    assert imported["ok"] is True and imported["status"] == "completed"
    assert imported["task_id"].startswith("tsk_")
    assert (imported["counts"]["samples"], imported["counts"]["reaction_groups"],
            imported["counts"]["sequencing_runs"]) == (6, 2, 1)
    assert imported["errors"] == [] and any(item["code"] == "no_lab" for item in imported["warnings"])
    assert imported["draft"]["revision"] == before + 1
    assert imported["draft"]["last_import"]["task_id"] == imported["task_id"]
    assert _count(root, "SELECT COUNT(*) FROM samples") == 6
    assert _count(root, "SELECT COUNT(*) FROM reaction_groups") == 2


def test_an_import_that_fails_its_checks_writes_nothing(root):
    h.ready_draft(root)
    h.spoil_construct(root, sequence="aCGg")
    before = svc.get(root)["revision"]
    refused = svc.import_samples(root, revision=before)
    assert (refused["ok"], refused["status"], refused["task_id"], refused["counts"]) == (False, "invalid", None, {})
    assert [item["line"] for item in refused["errors"]] == [
        "constructs row 1: construct WT: nt_info base 4 is U but the sequence has G there."]
    assert refused["draft"]["revision"] == before  # the draft is not changed either
    for table in ("samples", "sequencing_runs", "reaction_groups", "core_tasks"):
        assert _count(root, "SELECT COUNT(*) FROM %s" % table) == 0


def test_an_import_that_fails_part_way_keeps_nothing(root, monkeypatch):
    from nerd.inputs import create as create_module

    h.ready_draft(root)
    real_write = create_module._write

    def write_then_fail(conn, plan, owner_id):
        real_write(conn, plan, owner_id)  # every row is inserted, then the import breaks
        raise RuntimeError("disk full")

    monkeypatch.setattr(create_module, "_write", write_then_fail)
    failed = svc.import_samples(root, revision=None)
    assert failed["ok"] is False and failed["status"] == "failed"
    assert [item["line"] for item in failed["errors"]] == ["The import failed: disk full"]
    assert failed["draft"]["last_import"] is None
    for table in ("samples", "sequencing_runs", "reaction_groups", "reaction_group_members"):
        assert _count(root, "SELECT COUNT(*) FROM %s" % table) == 0
    # Only the failed task's record remains.
    assert _count(root, "SELECT COUNT(*) FROM core_tasks") == 1


def test_an_empty_draft_has_nothing_to_import(root):
    with pytest.raises(NerdUserError) as empty:
        svc.import_samples(root, revision=None)
    assert "nothing to import" in str(empty.value)


def test_write_config_writes_the_files_create_samples_reads(root):
    import csv

    h.ready_draft(root)
    written = svc.write_config(root, revision=None)
    assert written["sample_count"] == 6 and written["mode"] == "hybrid"
    assert written["entity_counts"] == {"constructs": 1, "buffers": 1, "sequencing_runs": 1}
    assert all((root / path).is_file() for path in written["paths"])
    sheet = root / "configs" / "to_import" / "probing_samples.csv"
    assert str(sheet) in written["paths"]
    with sheet.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["fq_dir"] for row in rows} == {"../../fastq"}  # relative to the sheet
    assert written["commands"][-1].endswith("create samples %s" % written["configs"][-1])

    svc.fill(root, column="probe", value="", revision=None)
    with pytest.raises(NerdUserError) as refused:
        svc.write_config(root, revision=None)
    assert "still need fixing" in str(refused.value)
    assert svc.write_config(root, revision=None, ignore_errors=True, csv=True)["mode"] == "csv"


# ---------------------------------------------------------------- new entries and the lab registry

def test_new_constructs_and_buffers_go_to_the_lab_registry_on_import(root, tmp_path):
    import yaml

    lab = h.join_lab(tmp_path)
    h.ready_draft(root)
    imported = svc.import_samples(root, revision=None)
    assert imported["ok"] is True
    assert sorted((item["kind"], item["name"]) for item in imported["added_to_lab"]) == [
        ("buffer", "hepes"), ("construct", "WT"), ("sequencing_run", "run1")]
    construct = yaml.safe_load(next((lab / "registry" / "constructs").glob("con_*.yaml")).read_text())
    assert (construct["name"], construct["disp_name"], construct["sequence"]) == ("WT", "wt", "aCGu")
    assert construct["added_by"] == h.OWNER
    buffer = yaml.safe_load((lab / "registry" / "buffers" / "buf_hepes.yaml").read_text())
    assert buffer["ph"] == 7.5 and buffer["components"] == [{"name": "HEPES", "concentration_m": 0.05}]
    # Sequencing runs are lab entries too, under an ID from the run name.
    run = yaml.safe_load((lab / "registry" / "sequencing_runs" / "seq_run1.yaml").read_text())
    assert (run["run_name"], run["date"], run["sequencer"]) == ("run1", "260101", "MiSeq")


def test_a_new_entry_that_clashes_with_the_lab_is_refused_when_staged(root, tmp_path):
    from nerd.settings.services import lab_add

    h.join_lab(tmp_path)
    lab_add("buffer", name="hepes", ph=8.0)
    lab_add("construct", name="Other", sequence="aCGu")
    with pytest.raises(ConflictError, match=r"buffer buf_hepes is in the lab registry with different content: "
                                            r"ph: 8.0 vs 7.5") as caught:
        svc.stage(root, entity_type="buffer", record=h.BUFFER, revision=None)
    assert "pick another name, or use the existing entry" in caught.value.hint
    construct = {key: value for key, value in h.CONSTRUCT.items() if key != "nt_rows"}
    with pytest.raises(ConflictError, match="name: 'Other' vs 'WT'") as caught:
        svc.stage(root, entity_type="construct", record=construct, nt_rows=h.CONSTRUCT["nt_rows"], revision=None)
    assert "this sequence is registered as 'Other'" in caught.value.hint
    assert svc.get(root)["staged"] == {"construct": [], "buffer": [], "sequencing_run": []}

    # The same content as the lab's is fine: the import uses the lab entry.
    lab_add("buffer", name="tris", ph=8.0)
    same = svc.stage(root, entity_type="buffer", revision=None,
                     record={"name": "tris", "disp_name": "Tris_8", "pH": 8.0, "composition": "50 mM Tris"})
    assert same["result"]["registry"] == "copied"
    new = svc.stage(root, entity_type="buffer", revision=None,
                    record={"name": "mops", "disp_name": "MOPS_7", "pH": 7.0, "composition": "50 mM MOPS"})
    assert new["result"]["registry"] == "added_to_lab"


def test_the_checklist_flags_a_staged_entry_the_lab_now_clashes_with(root, tmp_path):
    from nerd.settings.services import lab_add

    h.ready_draft(root)
    h.join_lab(tmp_path)
    assert svc.check(root)["ok"] is True
    lab_add("buffer", name="hepes", ph=8.0)  # someone registers it differently meanwhile
    checked = svc.check(root)
    details = next(item for item in checked["checks"] if item["step"] == "details")
    assert checked["ok"] is False and details["ok"] is False
    assert "buffer buf_hepes is in the lab registry with different content: ph: 8.0 vs 7.5" in details["message"]
