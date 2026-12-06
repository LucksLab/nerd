"""Staged drops, the append-only history, and notes kept out of settings_hash."""

import sqlite3
import uuid

import pytest

from nerd import ids
from nerd.errors import NotOwnerError
from nerd.store import StoreError, open_store
from nerd.store import results as R
from nerd.store import review as V
from nerd.store import schema

PROJECT = "exp_" + uuid.uuid4().hex[:31] + "b"


@pytest.fixture
def conn(tmp_path):
    connection = open_store(tmp_path / "ekc.sqlite", "results", create=True, owner="ekc", project_uuid=PROJECT)
    yield connection
    connection.close()


def test_events_are_append_only(conn):
    event_id = V.add_event(conn, owner="ekc", kind="accept", subject_kind="reaction_group",
                           subject_id=ids.new_id("reaction_group"), result_id=ids.new_id("result"),
                           detail={"version": 2})
    assert ids.kind_of(event_id) == "event"
    [event] = V.list_events(conn)
    assert event["owner"] == "ppl_ekc" and event["detail"] == {"version": 2}
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE events SET kind = 'reject'")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM events")


def test_unknown_event_kind_is_refused(conn):
    with pytest.raises(StoreError, match="Unknown event kind"):
        V.add_event(conn, owner="ekc", kind="run")


def test_staged_drop_is_deduplicated_and_owned(conn):
    group, sample = ids.new_id("reaction_group"), ids.new_id("sample")
    first = V.add_staged(conn, owner="ekc", group_id=group, kind="point", sample_id=sample, site=31,
                         valtype="modrate", reason="spike")
    again = V.add_staged(conn, owner="ekc", group_id=group, kind="point", sample_id=sample, site=31,
                         valtype="modrate")
    assert first["created"] and not again["created"] and again["id"] == first["id"]
    assert [row["id"] for row in V.list_staged(conn, group_id=group)] == [first["id"]]
    with pytest.raises(NotOwnerError):
        V.delete_staged(conn, first["id"], by="smf")
    assert V.delete_staged(conn, first["id"], by="ekc")["reason"] == "spike"
    assert V.list_staged(conn) == []


def test_staged_shape_is_checked(conn):
    group, sample = ids.new_id("reaction_group"), ids.new_id("sample")
    with pytest.raises(StoreError, match="needs a site"):
        V.add_staged(conn, owner="ekc", group_id=group, kind="point", sample_id=sample)
    with pytest.raises(StoreError, match="whole time point"):
        V.add_staged(conn, owner="ekc", group_id=group, kind="sample", sample_id=sample, site=3)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO staged_exclusions (id, owner, group_id, kind, sample_id) "
                     "VALUES (?, 'ppl_ekc', ?, 'point', ?)", (ids.new_id("staged_exclusion"), group, sample))


def test_clear_staged_removes_only_the_owners_rows(conn):
    group, sample = ids.new_id("reaction_group"), ids.new_id("sample")
    row = V.add_staged(conn, owner="ekc", group_id=group, kind="sample", sample_id=sample)
    assert V.clear_staged(conn, [row["id"]], by="smf") == 0
    assert V.clear_staged(conn, [row["id"]], by="ekc") == 1


def test_notes_do_not_change_the_settings_hash(conn):
    group = ids.new_id("reaction_group")
    settings = {"engine": "baseline", "outliers": ["s:31:A:modrate"]}
    noted = {**settings, "notes": {"drops": [{"reason": "spike"}]}}
    assert R.settings_hash(settings) == R.settings_hash(noted)
    first = R.new_result(conn, step="timecourse", subject_kind="reaction_group", subject_id=group, owner="ekc",
                         settings=noted, uses=[])
    # The same fit with other words is a cache hit; settings_json keeps the notes it was made with.
    assert R.new_result(conn, step="timecourse", subject_kind="reaction_group", subject_id=group, owner="ekc",
                        settings={**settings, "notes": {"drops": []}}, uses=[])[0] == first[0]
    assert R.get_result(conn, first[0]).settings["notes"] == {"drops": [{"reason": "spike"}]}


def _without_review_tables(path):
    """Make ``path`` look like a store written before B3b: no staged_exclusions or events."""
    raw = sqlite3.connect(str(path))
    try:
        triggers = [str(row[0]) for row in raw.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name IN ('events', 'staged_exclusions')")]
        for name in triggers:
            raw.execute("DROP TRIGGER %s" % name)
        raw.execute("DROP TABLE events")
        raw.execute("DROP TABLE staged_exclusions")
        raw.commit()
    finally:
        raw.close()


@pytest.mark.parametrize("role", ["results", "inputs"])
def test_a_store_written_before_the_tables_gets_them_on_its_next_write(tmp_path, role):
    path = tmp_path / ("ekc.sqlite" if role == "results" else "inputs.sqlite")
    open_store(path, role, create=True, owner="ekc", project_uuid=PROJECT).close()
    _without_review_tables(path)
    reader = open_store(path, role, read_only=True)
    try:
        assert set(schema.missing_tables(reader)) == {"events", "staged_exclusions"}
    finally:
        reader.close()
    writer = open_store(path, role, owner="ekc", project_uuid=PROJECT)
    try:
        assert schema.missing_tables(writer) == ()
        names = {row[0] for row in writer.execute("SELECT name FROM sqlite_master")}
        assert {"idx_events_at", "nerd_append_events_update", "idx_staged_exclusions_group"} <= names
    finally:
        writer.close()


def test_the_reader_reads_a_results_file_without_the_tables_as_empty(tmp_path):
    from nerd.read import open_reader, store_file

    inputs = tmp_path / ".nerd" / "inputs.sqlite"
    mine = tmp_path / ".nerd" / "results" / "ekc.sqlite"
    old = tmp_path / ".nerd" / "results" / "smf.sqlite"
    open_store(inputs, "inputs", create=True, owner="ekc", project_uuid=PROJECT).close()
    conn = open_store(mine, "results", create=True, owner="ekc", project_uuid=PROJECT)
    V.add_event(conn, owner="ekc", kind="accept")
    conn.commit()
    conn.close()
    open_store(old, "results", create=True, owner="smf", project_uuid=PROJECT).close()
    _without_review_tables(old)
    files = [store_file(inputs, "inputs"), store_file(mine, "results"), store_file(old, "results")]
    for limit in (None, 0):  # attached, then merged
        reader = open_reader(files, attach_limit=limit)
        try:
            assert [row["owner"] for row in reader.execute("SELECT owner FROM temp.events")] == ["ppl_ekc"]
            assert reader.execute("SELECT count(*) FROM temp.staged_exclusions").fetchone()[0] == 0
        finally:
            reader.close()
