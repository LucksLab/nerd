"""How steps open a project's stores: everyone's results read together, your own
written under the lease only while a transaction is open."""

import shutil
import sqlite3
import time

import pytest

from nerd import ids
from nerd.steps import common
from nerd.steps import mut_count as mc
from nerd.steps import timecourse as tc
from nerd.steps.stores import ResultsFiles, results_dir, results_path
from nerd.store.errors import LeaseError
from nerd.store.lease import WriterLease, lease_path

from tests.steps_helpers import Project, count, time_course, write_profile


@pytest.fixture
def project(tmp_path):
    proj = Project(tmp_path / "proj")
    yield proj
    proj.close()


def test_results_paths_are_per_person(project):
    assert results_path(project.root, "ekc") == project.root / ".nerd" / "results" / "ekc.sqlite"
    assert results_path(project.root, "ppl_abc").name == "abc.sqlite"


def test_two_peoples_results_files_are_read_together(project, tmp_path):
    sample = project.add_sample("s1")
    with project.workspace() as ekc, project.workspace("abc") as abc:
        rates = {sample: [0.01] * 12}
        mine = count(ekc, [sample], rates, tmp_path)[sample]
        time.sleep(0.01)
        theirs = count(abc, [sample], rates, tmp_path)[sample]
        # The same settings and uses in two files are two lineages, each version 1.
        assert (mine.version, theirs.version, mine.result_id != theirs.result_id) == (1, 1, True)

        reader = ResultsFiles(results_dir(project.root), project_uuid=project.uuid)
        assert [owner for owner, _, _ in reader.files()] == ["ppl_abc", "ppl_ekc"]
        assert reader.get(theirs.result_id).path.name == "abc.sqlite"
        assert reader.get(mine.result_id).result.owner == "ppl_ekc"
        assert reader.latest("mut_count", "sample", sample).id == theirs.result_id
        assert reader.latest("mut_count", "sample", sample, owner="ekc").id == mine.result_id
        unit = mc.select_mut_count(ekc, samples=[sample])[0]
        # Only your own file decides a cache hit.
        assert ekc.results.identical("ekc", unit.step, unit.subject_kind, unit.subject_id, unit.settings,
                                     unit.uses).id == mine.result_id
        reader.close()


def test_a_sync_conflict_copy_is_skipped(project, tmp_path):
    sample = project.add_sample("s1")
    with project.workspace() as ws:
        count(ws, [sample], {sample: [0.01] * 12}, tmp_path)
    folder = results_dir(project.root)
    shutil.copy(folder / "ekc.sqlite", folder / "ekc (Edric's conflicted copy 2026-12-05).sqlite")
    reader = ResultsFiles(folder, project_uuid=project.uuid)
    assert [path.name for _, path, _ in reader.files()] == ["ekc.sqlite"]
    reader.close()


def test_a_file_created_after_opening_is_read(project, tmp_path):
    sample = project.add_sample("s1")
    with project.workspace() as ekc:
        assert ekc.results.files() == []  # nobody has a results file yet
        with project.workspace("abc") as abc:
            theirs = count(abc, [sample], {sample: [0.01] * 12}, tmp_path)[sample]
        assert ekc.results.latest("mut_count", "sample", sample).id == theirs.result_id


def test_the_inputs_are_read_only_to_a_step(project):
    with project.workspace("abc") as ws:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ws.inputs.execute("DELETE FROM samples")


def test_the_lease_is_held_only_while_a_result_is_written(project, tmp_path):
    g = time_course(project, "tc37", 37.0)
    lease = lease_path(results_path(project.root, "ekc"))
    with project.workspace() as ws:
        count(ws, g["samples"], g["rates"], tmp_path)
        assert not lease.exists()

        # Another computer writing ekc's file does not stop selecting or fitting...
        other = WriterLease(results_path(project.root, "ekc"), host="laptop", pid=4242, heartbeat_every=0)
        other.acquire()
        unit = tc.select_timecourse(ws, reaction_groups=["tc37"])[0]
        fit = tc.run_timecourse(unit)
        # ...only recording, which writes nothing.
        with pytest.raises(LeaseError, match="being written by .* on laptop"):
            tc.record_timecourse(ws, unit, fit)
        assert ws.results.latest("timecourse", "reaction_group", g["id"]) is None
        other.release()

        seen = []
        recorded = common.record(ws, unit, workflow=tc.QC_WORKFLOW,
                                 payload=lambda conn, result_id: seen.append(lease.exists()))
        assert seen == [True] and not lease.exists() and recorded.status == "completed"


def test_a_claim_is_filled_by_the_same_task(project, tmp_path):
    sample = project.add_sample("s1")
    task = ids.new_id("task")
    with project.workspace() as ws:
        unit = mc.select_mut_count(ws, samples=[sample])[0]
        [claimed] = common.claim(ws, [unit], task_id=task)
        assert (claimed.status, claimed.cached, claimed.version) == ("pending", False, 1)
        # A second launch finds the claim: a cache hit, so it does not run the sample again.
        assert common.claim(ws, [unit], task_id=ids.new_id("task"))[0].cached is True
        assert mc.select_mut_count(ws, samples=[sample])[0].existing.id == claimed.result_id

        write_profile(tmp_path / "s1", "s1", [nt["base"] for nt in unit.data.nucleotides], [0.01] * 12)
        recorded = mc.record_mut_count(ws, unit, tmp_path / "s1", task_id=task)
        assert (recorded.result_id, recorded.cached, recorded.status) == (claimed.result_id, False, "completed")
        assert ws.results.latest("mut_count", "sample", sample).result.task_id == task
