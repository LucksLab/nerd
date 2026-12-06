"""check_references: every ID that points into another file resolves somewhere in the project."""

import shutil
import sqlite3

import pytest

from nerd.read import check_references
from nerd.steps.stores import results_dir

from tests.read_helpers import copy_project, demo_project, snapshot


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return demo_project(tmp_path_factory)


def _write(path, sql, *params):
    # Tests break a copied project on purpose; nerd itself never writes like this.
    conn = sqlite3.connect(path)
    with conn:
        conn.execute(sql, params)
    conn.close()


def _codes(report):
    return sorted((i.severity, i.code) for i in report.issues)


def test_the_demo_project_is_whole(demo):
    before = snapshot(demo.root)
    report = check_references(demo.root)
    assert report.ok and report.issues == []
    assert report.counts["results"] == 104 and report.counts["tasks"] == 1 and report.counts["samples"] == 78
    assert snapshot(demo.root) == before
    assert report.to_dict()["ok"] is True


def test_a_dangling_use_is_reported(demo, tmp_path):
    project = copy_project(demo, tmp_path)
    smf = results_dir(project.root) / "smf.sqlite"
    _write(smf, "INSERT INTO result_uses (result_id, used_kind, used_id, role) VALUES (?, 'result', ?, 'counts')",
           project.results["smf_tc_37_4"], "res_" + "0" * 32)
    _write(smf, "INSERT INTO result_uses (result_id, used_kind, used_id, role) VALUES (?, 'sample', ?, '')",
           project.results["smf_count_37_4"], "smp_" + "0" * 32)
    report = check_references(project.root)
    assert not report.ok and _codes(report) == [("error", "dangling_use"), ("error", "dangling_use")]
    issue = next(i for i in report.errors if i.ref_kind == "result")
    assert (issue.file, issue.table, issue.column, issue.row, issue.ref_id) == (
        str(smf.resolve()), "result_uses", "used_id", project.results["smf_tc_37_4"], "res_" + "0" * 32)
    assert "in no file of the experiment" in issue.message and issue.hint
    assert "error:" in issue.line() and "smf.sqlite" in issue.line()


def test_a_missing_subject_task_or_person_is_reported(demo, tmp_path):
    project = copy_project(demo, tmp_path)
    nerd = project.root / ".nerd"
    _write(results_dir(project.root) / "abc.sqlite", "DELETE FROM core_tasks")
    conn = sqlite3.connect(nerd / "inputs.sqlite")  # foreign keys are off: the trace files stay
    with conn:
        conn.execute("DELETE FROM nmr_reactions WHERE id = ?", (project.nmr[30.0],))
        conn.execute("UPDATE samples SET done_by = 'Somebody Else' WHERE sample_name = ?",
                     (sorted(project.samples)[0],))
    conn.close()
    report = check_references(project.root)
    codes = _codes(report)
    assert ("error", "dangling_task") in codes and ("error", "dangling_subject") in codes
    assert ("warning", "unknown_person") in codes
    subject = next(i for i in report.issues if i.code == "dangling_subject")
    assert subject.ref_id == project.nmr[30.0] and subject.row == project.results["ekc_nmr_30"]
    # The NMR fit also uses the reaction: the same gap, seen from result_uses.
    assert any(i.code == "dangling_use" and i.ref_id == project.nmr[30.0] for i in report.issues)
    person = next(i for i in report.issues if i.code == "unknown_person")
    assert person.ref_id == "Somebody Else" and person.table == "samples"


def test_a_result_in_two_files_and_a_skipped_copy(demo, tmp_path):
    project = copy_project(demo, tmp_path)
    folder = results_dir(project.root)
    shutil.copy(folder / "smf.sqlite", folder / "smf (conflicted copy).sqlite")
    conn = sqlite3.connect(folder / "abc.sqlite")
    with conn:
        conn.execute("ATTACH DATABASE ? AS smf", (str(folder / "smf.sqlite"),))
        conn.execute("INSERT INTO results SELECT * FROM smf.results WHERE id = ?", (project.results["smf_nmr_37"],))
    conn.close()
    report = check_references(project.root)
    duplicate = next(i for i in report.issues if i.code == "duplicate_result")
    assert duplicate.ref_id == project.results["smf_nmr_37"] and "abc.sqlite" in duplicate.message
    skipped = next(i for i in report.issues if i.code == "skipped_file")
    assert skipped.severity == "info" and "conflicted copy" in skipped.file
