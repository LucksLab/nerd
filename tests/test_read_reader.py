"""One read-only connection over a project's stores: attached, or merged when there are too many."""

import shutil
import sqlite3

import pytest

from nerd.query.sql import UnsafeQueryError, run_query
from nerd.read import files as read_files
from nerd.read import open_project_reader, open_reader, project_files, store_file, views
from nerd.read.reader import ATTACHED, MERGED, describe_files
from nerd.steps import stores as step_stores
from nerd.store.connect import open_store
from nerd.store.errors import StoreError

from tests.read_helpers import copy_project, demo_project, side_files, snapshot


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return demo_project(tmp_path_factory)


def _every_view(conn):
    return {name: sorted(tuple(row) for row in conn.execute("SELECT * FROM %s" % name))
            for name in views.PUBLIC_VIEWS}


def test_a_reader_reads_the_inputs_and_everyones_results(demo):
    with open_project_reader(demo.root) as reader:
        assert reader.mode == ATTACHED and reader.attach_limit >= 4
        assert reader.owners == ["ppl_abc", "ppl_ekc", "ppl_smf"]
        assert [(f["schema_name"], f["role"]) for f in describe_files(reader)] == [
            ("inputs", "inputs"), ("results_abc", "results"), ("results_ekc", "results"), ("results_smf", "results")]
        by_owner = dict(reader.execute("SELECT owner, COUNT(*) FROM results GROUP BY owner").fetchall())
        assert by_owner == {"ppl_abc": 2, "ppl_ekc": 93, "ppl_smf": 9}
        assert reader.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == 78
        assert reader.execute("SELECT COUNT(*) FROM core_tasks").fetchone()[0] == 1


def test_the_merged_fallback_gives_the_same_rows(demo, tmp_path):
    with open_project_reader(demo.root) as attached:
        expected = _every_view(attached)
    # Two attachments allowed, four files: copy one store at a time into a temporary database.
    with open_project_reader(demo.root, attach_limit=2, merge_dir=tmp_path) as merged:
        assert merged.mode == MERGED and merged.attach_limit == 2
        assert merged.merge_path is not None and merged.merge_path.parent == tmp_path
        assert _every_view(merged) == expected
        assert {f["schema_name"] for f in describe_files(merged)} == {"main"}
    assert list(tmp_path.iterdir()) == []  # the merged file goes on close
    # No attachments at all: rows are copied through each store's own connection.
    with open_project_reader(demo.root, attach_limit=0) as copied:
        assert copied.mode == MERGED and copied.merge_path is None
        assert _every_view(copied) == expected


def test_the_attach_limit_decides_the_mode(demo):
    with open_project_reader(demo.root, attach_limit=4) as reader:
        assert reader.mode == ATTACHED
    with open_project_reader(demo.root, attach_limit=3) as reader:
        assert reader.mode == MERGED


def test_reading_writes_nothing(demo, tmp_path):
    project = copy_project(demo, tmp_path)
    before = snapshot(project.root)
    for limit in (None, 2, 0):
        with open_project_reader(project.root, attach_limit=limit) as reader:
            for name in views.PUBLIC_VIEWS:
                reader.execute("SELECT * FROM %s" % name).fetchall()
            assert side_files(project.root) == []
    assert snapshot(project.root) == before
    assert side_files(project.root) == []


def test_the_connection_refuses_writes(demo):
    with open_project_reader(demo.root) as reader:
        for sql in ("DELETE FROM inputs.samples", "CREATE TEMP TABLE x (a)", "INSERT INTO results_ekc.people "
                    "(id, netid) VALUES ('ppl_zz', 'zz')"):
            with pytest.raises(sqlite3.OperationalError, match="readonly|read-only"):
                reader.execute(sql)
    with open_project_reader(demo.root, attach_limit=0) as merged:
        with pytest.raises(sqlite3.OperationalError, match="readonly|read-only"):
            merged.execute("DELETE FROM main.samples")


def test_a_sync_conflict_copy_is_skipped_and_reported(demo, tmp_path):
    project = copy_project(demo, tmp_path)
    folder = step_stores.results_dir(project.root)
    shutil.copy(folder / "ekc.sqlite", folder / "ekc (Edric's conflicted copy 2026-12-05).sqlite")
    with open_project_reader(project.root) as reader:
        assert [f.path.name for f in reader.files] == ["inputs.sqlite", "abc.sqlite", "ekc.sqlite", "smf.sqlite"]
        (skipped,) = reader.skipped
        assert "conflicted copy" in skipped.path.name and "sync copy" in skipped.reason
        assert reader.execute("SELECT COUNT(*) FROM v_results").fetchone()[0] == 104


def test_project_files_follows_the_steps_rule(demo, tmp_path):
    """nerd.read repeats ResultsFiles' rule (to avoid importing nerd.steps); both must agree."""
    project = copy_project(demo, tmp_path)
    folder = step_stores.results_dir(project.root)
    shutil.copy(folder / "smf.sqlite", folder / "smf (1).sqlite")
    (folder / "notes.sqlite").write_bytes(b"not a store")
    found = project_files(project.root)
    steps = step_stores.ResultsFiles(folder, project_uuid=found.project_uuid)
    try:
        assert [(f.owner, f.path) for f in found.results] == [(o, p.resolve()) for o, p, _ in steps.files()]
    finally:
        steps.close()
    assert sorted(s.path.name for s in found.skipped) == ["notes.sqlite", "smf (1).sqlite"]
    assert read_files.inputs_path(project.root) == step_stores.inputs_path(project.root)
    assert read_files.netid_of("ppl_ekc") == step_stores.netid_of("ppl_ekc") == "ekc"


def test_owners_reads_only_their_results(demo):
    with open_project_reader(demo.root, owners=["smf", "ppl_abc"]) as reader:
        assert reader.owners == ["ppl_abc", "ppl_smf"]
        assert reader.execute("SELECT COUNT(*) FROM v_results").fetchone()[0] == 11


def test_a_project_with_no_results_yet(demo, tmp_path):
    project = copy_project(demo, tmp_path)
    shutil.rmtree(step_stores.results_dir(project.root))
    for limit in (None, 0):
        with open_project_reader(project.root, attach_limit=limit) as reader:
            assert reader.execute("SELECT COUNT(*) FROM v_results").fetchone()[0] == 0
            assert reader.execute("SELECT COUNT(*) FROM v_mut_count").fetchone()[0] == 0
            assert reader.execute("SELECT COUNT(*) FROM v_reaction_groups").fetchone()[0] == 11


def test_a_folder_without_inputs_is_refused(tmp_path):
    with pytest.raises(StoreError, match="No inputs store"):
        open_project_reader(tmp_path)


def test_stores_of_two_projects_are_refused(demo, tmp_path):
    found = project_files(demo.root)
    stranger = read_files.StoreFile(found.results[0].path, "results", "ppl_abc", "exp_" + "1" * 32)
    with pytest.raises(StoreError, match="different experiments"):
        open_reader([found.inputs, stranger])


def test_nerd_query_runs_on_a_reader(demo):
    with open_project_reader(demo.root) as reader:
        assert run_query(reader, "SELECT COUNT(*) AS n FROM v_tempgrad_points").rows == [{"n": 18}]
        points = run_query(reader, "SELECT COUNT(*) AS n FROM tempgrad_params p, json_each(p.param_text) "
                                   "WHERE p.param_name = 'meta:points'")
        assert points.rows == [{"n": 18}]
        assert run_query(reader, "WITH x AS (SELECT * FROM v_probe_site_rates) SELECT COUNT(*) AS n FROM x"
                         ).rows == [{"n": 48}]
        with pytest.raises(UnsafeQueryError):
            run_query(reader, "SELECT * FROM pragma_table_info('samples')")
        with pytest.raises(UnsafeQueryError):
            run_query(reader, "DELETE FROM results")


def _save(project, result_id, path):
    """A saved store holding one result and the registry rows it needs, as A6 will write one."""
    found = project_files(project.root)
    open_store(path, "saved", create=True, owner="ekc", project_uuid=found.project_uuid).close()
    conn = sqlite3.connect(path)
    conn.execute("ATTACH DATABASE ? AS src", (str(step_stores.results_path(project.root, "ekc")),))
    conn.execute("ATTACH DATABASE ? AS inp", (str(found.inputs.path),))
    with conn:
        for table in ("constructs", "nucleotides", "buffers", "probes", "people", "reaction_groups"):
            conn.execute("INSERT INTO main.%s SELECT * FROM inp.%s" % (table, table))
        conn.execute("INSERT INTO main.results SELECT * FROM src.results WHERE id = ?", (result_id,))
        for table in ("result_uses", "timecourse_fits", "timecourse_params"):
            conn.execute("INSERT INTO main.%s SELECT * FROM src.%s WHERE result_id = ?" % (table, table),
                         (result_id,))
    conn.close()
    return store_file(path, "saved", project_uuid=found.project_uuid)


def test_saved_stores_are_read_the_same_way(demo, tmp_path):
    result_id = demo.results["ekc_tc_45_3"]
    saved = _save(demo, result_id, tmp_path / "saved" / ("%s.sqlite" % result_id))
    found = project_files(demo.root)
    seen = []
    for limit in (None, 2, 1):
        with open_reader(found.files + [saved], project_root=found.root, attach_limit=limit) as reader:
            assert saved.path in [f.path for f in reader.files]
            seen.append(_every_view(reader))
            copies = reader.execute("SELECT source, is_latest FROM v_results WHERE result_id = ? ORDER BY source",
                                    (result_id,)).fetchall()
            # Both copies are listed; the default selection takes the working one.
            assert [tuple(r) for r in copies] == [("results", 1), ("saved", 0)]
            sources = reader.execute("SELECT DISTINCT source FROM v_timecourse_rates").fetchall()
            assert [r[0] for r in sources] == ["results"]
    assert seen[0] == seen[1] == seen[2]
    with open_project_reader(demo.root) as plain:
        assert seen[0]["v_timecourse_rates"] == _every_view(plain)["v_timecourse_rates"]
