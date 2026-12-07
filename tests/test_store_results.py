"""The result header: versions, cache hits, uses, picks and lookups."""

import sqlite3
import uuid

import pytest

from nerd import ids
from nerd.store import PickError, StoreError, open_store, seal
from nerd.store import results as R
from nerd.store.connect import transaction

PROJECT = str(uuid.uuid4())
SM = {"plugin": "shapemapper", "params": {"dms_mode": True, "min_depth": 5000}}


@pytest.fixture
def conn(tmp_path):
    connection = open_store(tmp_path / "ekc.sqlite", "results", create=True, owner="ekc", project_uuid=PROJECT)
    yield connection
    connection.close()


def _mut_count(conn, sample, *, owner="ekc", settings=SM, uses=None, **kwargs):
    return R.new_result(conn, step="mut_count", subject_kind="sample", subject_id=sample, owner=owner,
                        settings=settings, uses=uses if uses is not None else [("sample", sample)], **kwargs)


def test_first_result_is_version_one(conn):
    sample = ids.new_id("sample")
    result_id, version, cached = _mut_count(conn, sample)
    assert ids.kind_of(result_id) == "result"
    assert (version, cached) == (1, False)
    result = R.get_result(conn, result_id)
    assert result.lineage == ("ppl_ekc", "mut_count", "sample", sample)
    assert result.status == "pending" and result.pick is None
    assert result.settings == SM
    assert result.uses == (R.Use("sample", sample),)
    assert result.created_at.endswith("Z")


def test_same_settings_and_uses_is_a_cache_hit(conn):
    sample = ids.new_id("sample")
    first = _mut_count(conn, sample)
    # Key order and use order do not matter.
    reordered = {"params": {"min_depth": 5000, "dms_mode": True}, "plugin": "shapemapper"}
    assert _mut_count(conn, sample, settings=reordered) == (first[0], 1, True)
    assert conn.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 1


def test_new_settings_make_the_next_version(conn):
    sample = ids.new_id("sample")
    _mut_count(conn, sample)
    stricter = {**SM, "params": {**SM["params"], "min_depth": 10000}}
    _, version, cached = _mut_count(conn, sample, settings=stricter)
    assert (version, cached) == (2, False)
    # Going back to the first settings is a cache hit on v1, not a v3.
    assert _mut_count(conn, sample)[1:] == (1, True)


def test_new_uses_make_the_next_version(conn):
    group = ids.new_id("reaction_group")
    counts = [ids.new_id("result") for _ in range(3)]

    def timecourse(used):
        return R.new_result(conn, step="timecourse", subject_kind="reaction_group", subject_id=group,
                            owner="ekc", settings={"engine": "python_baseline"},
                            uses=[{"kind": "result", "id": rid, "role": "counts"} for rid in used])

    assert timecourse(counts)[1:] == (1, False)
    assert timecourse(list(reversed(counts)))[1:] == (1, True)
    assert timecourse(counts[1:])[1:] == (2, False)


def test_roles_are_part_of_the_uses(conn):
    sample = ids.new_id("sample")
    group = ids.new_id("reaction_group")
    rid = ids.new_id("result")
    base = dict(step="timecourse", subject_kind="reaction_group", subject_id=group, owner="ekc", settings={})
    R.new_result(conn, uses=[("result", rid, "counts")], **base)
    _, version, cached = R.new_result(conn, uses=[("result", rid, "counts"), ("sample", sample, "excluded")], **base)
    assert (version, cached) == (2, False)


def test_versions_are_per_owner(conn):
    sample = ids.new_id("sample")
    _mut_count(conn, sample)
    _mut_count(conn, sample, settings={"plugin": "other"})
    _, version, cached = _mut_count(conn, sample, owner="smf")
    assert (version, cached) == (1, False)
    owners = [(r.owner, r.version) for r in R.list_results(conn, subject_id=sample)]
    assert owners == [("ppl_ekc", 1), ("ppl_ekc", 2), ("ppl_smf", 1)]


def test_force_makes_a_new_version_with_the_same_settings(conn):
    sample = ids.new_id("sample")
    first, _, _ = _mut_count(conn, sample)
    second, version, cached = _mut_count(conn, sample, force=True)
    assert (version, cached) == (2, False) and second != first
    # The newest matching version is the cache hit from now on.
    assert _mut_count(conn, sample) == (second, 2, True)


def test_failed_result_is_retried_in_place(conn):
    sample = ids.new_id("sample")
    task1, task2 = ids.new_id("task"), ids.new_id("task")
    result_id, _, _ = _mut_count(conn, sample, task_id=task1)
    with conn:
        conn.execute("INSERT INTO mut_count_values (result_id, valtype, site, fmod, read_depth) "
                     "VALUES (?, 'modrate', 1, 0.01, 100)", (result_id,))
    R.set_status(conn, result_id, "failed", "node died")
    assert _mut_count(conn, sample, task_id=task2) == (result_id, 1, False)
    result = R.get_result(conn, result_id)
    assert (result.status, result.message, result.task_id) == ("pending", None, task2)
    assert conn.execute("SELECT COUNT(*) FROM mut_count_values").fetchone()[0] == 0


@pytest.mark.parametrize("status", ["pending", "running", "completed", "completed_with_warnings", "failed_qc"])
def test_other_statuses_are_cache_hits(conn, status):
    sample = ids.new_id("sample")
    result_id, _, _ = _mut_count(conn, sample)
    R.set_status(conn, result_id, status)
    assert _mut_count(conn, sample) == (result_id, 1, True)


def test_hashes_are_sha256_of_canonical_json(conn):
    sample = ids.new_id("sample")
    result = R.get_result(conn, _mut_count(conn, sample)[0])
    assert R.canonical_json({"b": [1, 2], "a": "é"}) == '{"a":"é","b":[1,2]}'
    assert result.settings_hash == R.settings_hash(SM)
    assert len(result.settings_hash) == 64
    assert result.uses_hash == R.uses_hash([{"kind": "sample", "id": sample}])
    stored = conn.execute("SELECT settings_json FROM results WHERE id = ?", (result.id,)).fetchone()[0]
    assert stored == R.canonical_json(SM)


def test_settings_must_be_plain_json(conn):
    with pytest.raises(StoreError, match="plain JSON"):
        _mut_count(conn, ids.new_id("sample"), settings={"x": float("nan")})


@pytest.mark.parametrize("kwargs, message", [
    (dict(step="melt"), "Unknown step"),
    (dict(subject_kind="reaction_group"), "covers a sample or derived_sample"),
    (dict(subject_id="049-fourU-WT"), "not a sample ID"),
    (dict(subject_id=ids.new_id("reaction_group")), "not a sample ID"),
    (dict(uses=[("sample", "smp_123")]), "not a sample ID"),
    (dict(uses=[("tempgrad", "x")]), "Unknown used kind"),
    (dict(uses=[("result", ids.new_id("result"), "counts")] * 2), "twice"),
    (dict(task_id="42"), "not a task ID"),
])
def test_bad_headers_are_refused(conn, kwargs, message):
    sample = ids.new_id("sample")
    args = dict(step="mut_count", subject_kind="sample", subject_id=sample, owner="ekc", settings=SM,
                uses=[("sample", sample)])
    args.update(kwargs)
    with pytest.raises(StoreError, match=message):
        R.new_result(conn, **args)
    assert conn.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 0


def test_a_series_subject_is_any_key(conn):
    uses = [("result", ids.new_id("result"), "point:%d C" % t) for t in (25, 37)]
    result_id, version, _ = R.new_result(conn, step="tempgrad", subject_kind="series",
                                         subject_id="4U_wt|pH6.5_A|dms|10-80C", owner="ekc",
                                         settings={"mode": "two_state_melt"}, uses=uses)
    assert version == 1
    assert {u.role for u in R.get_result(conn, result_id).uses} == {"point:25 C", "point:37 C"}
    with pytest.raises(StoreError, match="non-empty"):
        R.new_result(conn, step="tempgrad", subject_kind="series", subject_id=" ", owner="ekc",
                     settings={}, uses=uses)


def test_new_result_joins_the_callers_transaction(conn):
    sample = ids.new_id("sample")
    try:
        with transaction(conn):
            result_id, _, _ = _mut_count(conn, sample)
            conn.execute("INSERT INTO mut_count_values (result_id, valtype, site, read_depth) "
                         "VALUES (?, 'modrate', 1, 10)", (result_id,))
            raise RuntimeError("payload failed")
    except RuntimeError:
        pass
    assert conn.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 0


def test_only_the_owner_picks(conn):
    sample = ids.new_id("sample")
    mine, _, _ = _mut_count(conn, sample)
    theirs, _, _ = _mut_count(conn, sample, owner="smf")
    R.set_pick(conn, mine, "picked", by="ekc")
    result = R.get_result(conn, mine)
    assert result.pick == "picked" and result.picked_at
    R.set_pick(conn, mine, "rejected", by="ppl_ekc")
    assert R.get_result(conn, mine).pick == "rejected"
    R.set_pick(conn, mine, None, by="ekc")
    assert (R.get_result(conn, mine).pick, R.get_result(conn, mine).picked_at) == (None, None)
    with pytest.raises(PickError, match="Only ppl_smf can pick or reject"):
        R.set_pick(conn, theirs, "picked", by="ekc")
    assert R.get_result(conn, theirs).pick is None


def test_pick_values_and_missing_results(conn):
    mine, _, _ = _mut_count(conn, ids.new_id("sample"))
    with pytest.raises(StoreError, match="picked, rejected or None"):
        R.set_pick(conn, mine, "flagged", by="ekc")
    with pytest.raises(StoreError, match="No result"):
        R.set_pick(conn, ids.new_id("result"), "picked", by="ekc")
    with pytest.raises(StoreError, match="No result"):
        R.set_status(conn, ids.new_id("result"), "completed")
    with pytest.raises(StoreError, match="Unknown result status"):
        R.set_status(conn, mine, "done")
    assert R.get_result(conn, ids.new_id("result")) is None


def test_picks_cannot_change_in_a_sealed_saved_store(tmp_path):
    conn = open_store(tmp_path / "saved.sqlite", "saved", create=True, owner="ekc", project_uuid=PROJECT)
    result_id, _, _ = _mut_count(conn, ids.new_id("sample"))
    R.set_pick(conn, result_id, "picked", by="ekc")
    seal(conn)
    with pytest.raises(sqlite3.IntegrityError, match="sealed"):
        R.set_pick(conn, result_id, "rejected", by="ekc")
    assert R.get_result(conn, result_id).pick == "picked"
    conn.close()


def test_results_cannot_be_written_in_an_inputs_store(tmp_path):
    conn = open_store(tmp_path / "inputs.sqlite", "inputs", create=True, owner="ekc", project_uuid=PROJECT)
    with pytest.raises(sqlite3.IntegrityError, match="results cannot be written in an inputs store"):
        _mut_count(conn, ids.new_id("sample"))
    conn.close()


def test_list_results_filters(conn):
    a, b = ids.new_id("sample"), ids.new_id("sample")
    a1, _, _ = _mut_count(conn, a)
    a2, _, _ = _mut_count(conn, a, settings={"plugin": "x"})
    b1, _, _ = _mut_count(conn, b, owner="smf")
    R.set_status(conn, a2, "completed")
    R.set_pick(conn, a2, "picked", by="ekc")
    assert [r.id for r in R.list_results(conn, owner="ekc")] == [a1, a2]
    assert [r.id for r in R.list_results(conn, status="completed")] == [a2]
    assert [r.id for r in R.list_results(conn, status=["pending", "completed"], owner="smf")] == [b1]
    assert [r.id for r in R.list_results(conn, pick="picked")] == [a2]
    assert {r.id for r in R.list_results(conn, pick="none")} == {a1, b1}
    assert {r.id for r in R.list_results(conn, pick=["picked", "none"])} == {a1, a2, b1}
    assert [r.id for r in R.list_results(conn, step="timecourse")] == []
    assert [r.version for r in R.list_results(conn, subject_kind="sample", subject_id=a)] == [1, 2]


def test_latest(conn):
    sample = ids.new_id("sample")
    ekc1, _, _ = _mut_count(conn, sample)
    ekc2, _, _ = _mut_count(conn, sample, settings={"plugin": "x"})
    smf1, _, _ = _mut_count(conn, sample, owner="smf")
    assert R.latest(conn, "mut_count", "sample", sample) is None  # nothing usable yet
    for rid in (ekc1, ekc2, smf1):
        R.set_status(conn, rid, "completed")
    assert R.latest(conn, "mut_count", "sample", sample).id == smf1
    assert R.latest(conn, "mut_count", "sample", sample, owner="ekc").id == ekc2
    R.set_status(conn, ekc2, "failed")
    assert R.latest(conn, "mut_count", "sample", sample, owner="ekc").id == ekc1
    assert R.latest(conn, "mut_count", "sample", sample, owner="ekc", statuses=None).id == ekc2
    assert R.latest(conn, "mut_count", "sample", ids.new_id("sample")) is None


def test_derived_samples_are_mut_count_subjects(conn):
    derived = ids.new_id("sample")
    result_id, _, _ = R.new_result(conn, step="mut_count", subject_kind="derived_sample", subject_id=derived,
                                   owner="ekc", settings=SM, uses=[("derived_sample", derived)])
    assert R.get_result(conn, result_id).subject_kind == "derived_sample"
