"""create_inputs: validate everything, then write it all in one transaction or nothing."""

from __future__ import annotations

import pytest

from nerd.inputs import INPUTS_STORE, create_inputs, inputs_store_path
from nerd.store.connect import open_store, read_meta
from nerd.store.errors import RoleError
from tests.inputs_helpers import (
    INPUT_TABLES, OWNER, PROJECT, RUN, codes, count, fastq_dir, issue, nothing_written, query, run,
    sample, standard_lab, table_counts, time_course,
)


@pytest.fixture
def lab(tmp_path):
    return standard_lab(tmp_path)


@pytest.fixture
def store(tmp_path):
    return inputs_store_path(tmp_path / "proj")


def test_the_store_lives_in_the_project(tmp_path):
    assert inputs_store_path(tmp_path) == tmp_path / ".nerd" / "inputs.sqlite"
    assert str(INPUTS_STORE) == ".nerd/inputs.sqlite"


def test_an_import_writes_an_inputs_store_owned_by_the_owner(store, lab, tmp_path):
    report = run(store, {"sequencing_runs": [RUN], "samples": time_course(tmp_path)}, lab=lab)
    assert report.ok and report.written and not report.dry_run
    assert report.counts["samples"] == {"new": 4} and report.counts["sequencing_runs"] == {"new": 1}
    assert all(item["id"].startswith("smp_") for item in report.samples)
    conn = open_store(store, "inputs", read_only=True)
    try:
        meta = read_meta(conn)
    finally:
        conn.close()
    assert (meta["role"], meta["owner"], meta["experiment_id"]) == ("inputs", "ppl_" + OWNER, PROJECT)
    (seq_run,) = query(store, "SELECT * FROM sequencing_runs")
    assert (seq_run["run_name"], seq_run["date"], seq_run["sequencer"]) == ("run1", "240101", "MiSeq")
    report_dict = report.to_dict()
    assert report_dict["schema_version"] == "1.0" and report_dict["written"] is True


def test_a_dry_run_writes_nothing_and_shows_no_new_ids(store, lab, tmp_path):
    report = run(store, {"sequencing_runs": [RUN], "samples": time_course(tmp_path)}, lab=lab, dry_run=True)
    assert report.ok and report.dry_run and not report.written
    assert report.counts["samples"] == {"new": 4} and report.counts["reaction_groups"] == {"new": 1}
    assert all(item["id"] is None and item["sequencing_run_id"] is None for item in report.samples)
    assert not store.exists()
    assert sorted(p.name for p in (lab / "registry" / "probes").iterdir()) == ["prb_dms.yaml", "prb_etoh.yaml"]


def test_one_bad_row_writes_nothing(store, lab, tmp_path):
    rows = time_course(tmp_path)
    rows[2]["temperature_c"] = "warm"
    report = run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab)
    bad = issue(report, "bad_value")
    assert (bad.rows, bad.field, bad.value) == ([3], "temperature_c", "warm")
    # The row's group is checked once the row is fixed, so the one error is the only issue.
    assert codes(report) == ["bad_value"]
    assert not report.written and nothing_written(store)


def test_one_bad_row_adds_nothing_to_an_existing_store(store, lab, tmp_path):
    assert run(store, {"sequencing_runs": [RUN], "samples": time_course(tmp_path)}, lab=lab).written
    before = table_counts(store, INPUT_TABLES)
    more = time_course(tmp_path / "more", label="g2", prefix="t", additives="ZTP:1mM")
    more[1]["probe"] = "nope"
    report = run(store, {"samples": more, "sequencing_runs": [RUN]}, lab=lab)
    assert not report.written and "not_in_registry" in codes(report)
    assert nothing_written(store, before)
    # Nothing reached the lab either.
    assert not (lab / "registry" / "probes" / "prb_nope.yaml").exists()


def test_every_bad_cell_in_a_row_is_reported(store, lab, tmp_path):
    folder = fastq_dir(tmp_path, ["s0"])
    row = sample("s0", folder, temperature_c="hot", replicate="1.5", additives="ZTP", treated="maybe")
    report = run(store, {"sequencing_runs": [RUN], "samples": [row]}, lab=lab)
    assert sorted(i.field for i in report.issues if i.code == "bad_value") == \
        ["additives", "replicate", "temperature_c", "treated"]


def test_a_missing_required_value_and_unknown_key(store, lab, tmp_path):
    folder = fastq_dir(tmp_path, ["s0"])
    row = sample("s0", folder, done_by=None, temprature=37)
    report = run(store, {"sequencing_runs": [RUN], "samples": [row]}, lab=lab)
    unknown = issue(report, "unknown_key")
    assert "temprature" in unknown.message and "temperature" in unknown.message


def test_unknown_and_unsupported_sections(store, lab):
    report = run(store, {"sample": [], "derived_samples": [{}]}, lab=lab)
    assert codes(report) == ["unknown_key", "not_supported"]
    assert "Did you mean 'samples'" in report.issues[0].message


def test_letter_replicates_count_from_a(store, lab, tmp_path):
    folder = fastq_dir(tmp_path, ["s0", "s1", "s2"])
    rows = [sample("s%d" % i, folder, replicate=rep, reaction_group=None)
            for i, rep in enumerate(["a", "b", 3])]
    assert run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab).written
    assert [r["replicate"] for r in query(store, "SELECT replicate FROM samples ORDER BY sample_name")] == [1, 2, 3]


def test_missing_fastqs_are_errors_and_can_be_skipped(store, lab, tmp_path):
    folder = fastq_dir(tmp_path, ["s0"])
    row = sample("s0", folder, r2_file="missing_R2.fastq.gz", reaction_group=None)
    report = run(store, {"sequencing_runs": [RUN], "samples": [row]}, lab=lab, dry_run=True)
    assert issue(report, "missing_file").field in ("r2_file", "fq_dir")
    report = run(store, {"sequencing_runs": [RUN], "samples": [row]}, lab=lab, dry_run=True, check_files=False)
    assert report.ok


def test_remote_fastqs_are_unchecked_without_executors(store, lab, tmp_path):
    rows = time_course(tmp_path, fq_source="remote_hpc:quest", fq_dir="/projects/p1/fastq")
    report = run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab)
    assert report.ok and report.written
    assert any(i.severity == "warning" for i in report.issues)
    (stored,) = query(store, "SELECT DISTINCT fq_source, fq_dir FROM samples")
    assert tuple(stored) == ("remote_hpc:quest", "/projects/p1/fastq")


def test_a_relative_fq_dir_resolves_against_the_file_it_is_written_in(store, lab, tmp_path):
    fastq_dir(tmp_path, ["s0"])
    row = sample("s0", tmp_path, fq_dir="../fastq", reaction_group=None, file=str(tmp_path / "sheets" / "a.csv"),
                 row=7)
    report = run(store, {"sequencing_runs": [RUN], "samples": [row]}, lab=lab)
    assert report.ok, [i.line() for i in report.issues]
    # Stored relative to the project root (proj/, which holds .nerd/).
    assert query(store, "SELECT fq_dir FROM samples")[0]["fq_dir"] == "experiment:../fastq"
    assert report.project_root == str((tmp_path / "proj").resolve())
    assert report.samples[0]["row"] == 7


def test_samples_need_their_sequencing_run(store, lab, tmp_path):
    rows = time_course(tmp_path, sequencing_run="run9")
    report = run(store, {"samples": rows}, lab=lab)
    unknown = issue(report, "unknown_sequencing_run")
    assert unknown.rows == [1, 2, 3, 4] and unknown.fix == {"action": "add_sequencing_run", "run_name": "run9"}


def test_reimporting_the_same_rows_changes_nothing(store, lab, tmp_path):
    inputs = {"sequencing_runs": [RUN], "samples": time_course(tmp_path)}
    first = run(store, inputs, lab=lab)
    assert first.written
    mtime = store.stat().st_mtime_ns
    again = run(store, inputs, lab=lab)
    assert again.ok and not again.written
    assert again.counts["samples"] == {"unchanged": 4} and again.counts["reaction_groups"] == {"unchanged": 1}
    assert [s["id"] for s in again.samples] == [s["id"] for s in first.samples]
    assert store.stat().st_mtime_ns == mtime  # not even opened for writing
    assert count(store, "samples") == 4


def test_a_changed_value_on_an_existing_sample_is_an_issue_not_an_overwrite(store, lab, tmp_path):
    rows = time_course(tmp_path)
    assert run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab).written
    rows[1]["reaction_time_s"] = 75
    report = run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab)
    changed = issue(report, "sample_changed")
    assert changed.name == "s1" and changed.rows == [2]
    assert "reaction_time_s 60.0 vs 75.0" in changed.message and "never changes" in changed.hint
    assert query(store, "SELECT reaction_time_s FROM samples WHERE sample_name = 's1'")[0][0] == 60.0


def test_a_sample_can_join_a_further_group_but_not_leave_one(store, lab, tmp_path):
    rows = time_course(tmp_path)
    assert run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab).written
    more = time_course(tmp_path / "b", label="g2", prefix="t", temperature_c=25)
    control = dict(rows[3], reaction_group="g1;g2", temperature_c=37)
    # The shared control has temperature 37 but g2 is at 25: a control_differs.
    report = run(store, {"sequencing_runs": [RUN], "samples": more[:3] + [control]}, lab=lab, dry_run=True)
    assert "control_differs" in codes(report)

    more = time_course(tmp_path / "b", label="g2", prefix="t")
    report = run(store, {"sequencing_runs": [RUN], "samples": more[:3] + [control]}, lab=lab)
    assert report.ok and report.written, [i.line() for i in report.issues]
    assert report.counts["samples"] == {"new": 3, "unchanged": 1}
    # Four links into g2, and g1's four links (the control's group) as they were.
    assert report.counts["reaction_group_members"] == {"new": 4, "unchanged": 4}

    report = run(store, {"sequencing_runs": [RUN], "samples": [dict(rows[3], reaction_group="g2")]}, lab=lab)
    left = issue(report, "sample_changed")
    assert "in reaction group g1 in the experiment, which this import leaves out" in left.message


def test_new_samples_may_join_an_existing_group(store, lab, tmp_path):
    rows = time_course(tmp_path)
    assert run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab).written
    folder = fastq_dir(tmp_path, ["s9"])
    late = sample("s9", folder, reaction_time_s=240)
    report = run(store, {"sequencing_runs": [RUN], "samples": [late]}, lab=lab)
    assert report.ok and report.written
    assert report.reaction_groups[0]["members"] == 5
    # A new member that would change what the group shares is refused.
    wrong = sample("s9", folder, sample_name="s10", reaction_time_s=480, temperature_c=25)
    report = run(store, {"sequencing_runs": [RUN], "samples": [wrong]}, lab=lab)
    assert "group_condition_differs" in codes(report)


def test_a_changed_sequencing_run_is_an_issue(store, lab, tmp_path):
    assert run(store, {"sequencing_runs": [RUN], "samples": time_course(tmp_path)}, lab=lab).written
    report = run(store, {"sequencing_runs": [dict(RUN, sequencer="NextSeq")]}, lab=lab)
    assert "sequencer MiSeq" in issue(report, "sequencing_run_changed").message


def test_two_rows_for_one_sample_with_different_values(store, lab, tmp_path):
    rows = time_course(tmp_path)
    rows.append(dict(rows[0], reaction_time_s=999, row=9))
    report = run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab)
    duplicate = issue(report, "duplicate_sample")
    assert duplicate.rows == [1, 9] and "reaction_time_s 30.0 vs 999.0" in duplicate.message


def test_only_the_owner_writes_the_inputs_store(store, lab, tmp_path):
    assert run(store, {"sequencing_runs": [RUN], "samples": time_course(tmp_path)}, lab=lab).written
    with pytest.raises(RoleError, match="only the experiment owner imports inputs"):
        create_inputs(store, {"sequencing_runs": [RUN]}, owner="someone", project_uuid=PROJECT, lab=lab)


def test_issues_serialise(store, lab, tmp_path):
    rows = time_course(tmp_path, probe="nope", control=False)
    report = run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab)
    data = report.to_dict()
    assert data["ok"] is False and (data["error_count"], data["warning_count"]) == (1, 0)
    (item,) = data["issues"]
    assert set(item) >= {"severity", "code", "message", "hint", "section", "rows", "file", "field", "value",
                         "kind", "name", "fix"}
    assert item["rows"] == [1, 2, 3]
