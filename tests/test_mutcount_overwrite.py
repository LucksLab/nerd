"""Rerunning mut_count with ``force`` (0.2's overwrite) never loses the counts it would replace.

0.2 deleted a sample's old values when the new ones imported cleanly. 0.3
keeps every version: a forced rerun is a new version, and a failed one
leaves the previous version the one later steps read.
"""

from nerd.read import open_project_reader, select_rows
from tests.helpers_workflows import demo_project, mut_count_config, query, run
from tests.tasks_store_helpers import results_file


def _read_versions(root):
    conn = open_project_reader(root)
    try:
        return {(row["version"], row["status"]) for row in select_rows(conn, "v_mut_count")}
    finally:
        conn.close()


def _versions(root):
    return [tuple(r) for r in query(results_file(root), "SELECT version, status, COUNT(*) FROM results "
                                                        "WHERE step = 'mut_count' GROUP BY version, status "
                                                        "ORDER BY version")]


def test_a_failed_forced_rerun_keeps_the_previous_counts_and_a_good_one_replaces_them(tmp_path, monkeypatch):
    root = demo_project(tmp_path, monkeypatch, counted=["70_3"])
    broken = tmp_path / "broken_shapemapper"  # exits cleanly and writes no profile
    broken.write_text("#!/bin/sh\nexit 0\n")
    broken.chmod(0o755)
    cfg = mut_count_config(["70_3"], force=True)
    cfg["mut_count"]["tool"] = dict(cfg["mut_count"]["tool"], bin=str(broken))

    failed = run(root, "mut_count", cfg, name="broken.yaml")

    assert failed.status == "failed"
    assert all("No profile for sample" in item.message for item in failed.summary.failures)
    assert _versions(root) == [(1, "completed", 7), (2, "failed", 7)]
    assert _read_versions(root) == {(1, "completed")}  # later steps still read the first counts

    replaced = run(root, "mut_count", mut_count_config(["70_3"], force=True), name="again.yaml")

    assert replaced.status == "completed"
    assert _versions(root) == [(1, "completed", 7), (2, "failed", 7), (3, "completed", 7)]
    assert _read_versions(root) == {(3, "completed")}
