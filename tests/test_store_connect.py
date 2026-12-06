"""open_store: create, verify the role, refuse 0.2 databases, read-only opens."""

import sqlite3
import uuid

import pytest

from nerd.store import LegacyDatabaseError, RoleError, StoreError, open_store, read_meta, roles, schema
from nerd.store import connect as store_connect

from tests.helpers_read import make_legacy_database

PROJECT = str(uuid.uuid4())


def _create(path, role="results", owner="ekc"):
    return open_store(path, role, create=True, owner=owner, project_uuid=PROJECT)


def _files(folder):
    return sorted(p.name for p in folder.iterdir())


def test_create_then_reopen(tmp_path):
    path = tmp_path / ".nerd" / "results" / "ekc.sqlite"
    _create(path).close()
    conn = open_store(path, "results", owner="ekc", project_uuid=PROJECT)
    assert read_meta(conn)["owner"] == "ppl_ekc"
    conn.close()
    # create=True on an existing store of the same role just opens it.
    created_at = read_meta(open_store(path, "results", read_only=True))["created_at"]
    conn = _create(path)
    assert read_meta(conn)["created_at"] == created_at
    conn.close()


def test_create_needs_owner_and_project(tmp_path):
    with pytest.raises(StoreError, match="needs an owner and an experiment ID"):
        open_store(tmp_path / "inputs.sqlite", "inputs", create=True, owner="ekc")
    assert _files(tmp_path) == []


def test_missing_store_is_not_created_without_create(tmp_path):
    with pytest.raises(StoreError, match="No nerd store at"):
        open_store(tmp_path / "nope.sqlite", "inputs")
    assert _files(tmp_path) == []


def test_empty_file_is_treated_as_missing(tmp_path):
    path = tmp_path / "inputs.sqlite"
    path.touch()
    _create(path, "inputs").close()
    assert read_meta(open_store(path, "inputs", read_only=True))["role"] == "inputs"


def test_refuses_a_0_2_database_without_touching_it(tmp_path):
    path = make_legacy_database(tmp_path / "nerd.sqlite")
    before = path.read_bytes()
    for read_only in (False, True):
        with pytest.raises(LegacyDatabaseError, match="nerd 0.2 database, which this nerd does not read or migrate"):
            open_store(path, "inputs", read_only=read_only)
    with pytest.raises(LegacyDatabaseError):
        open_store(path, "results", create=True, owner="ekc", project_uuid=PROJECT)
    assert path.read_bytes() == before
    assert _files(tmp_path) == ["nerd.sqlite"]


def test_refuses_a_0_2_database_that_predates_nerd_meta(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE sequencing_samples (id INTEGER PRIMARY KEY)")
    conn.close()
    with pytest.raises(LegacyDatabaseError):
        open_store(path, "inputs")


@pytest.mark.parametrize("released", [False, True])
def test_legacy_error_is_one_line_with_the_fix(tmp_path, released):
    # released: the 0.2 database shipped in tests/data (before nerd_meta); else one with nerd_meta.
    path = make_legacy_database(tmp_path / "nerd.sqlite", released=released)
    with pytest.raises(LegacyDatabaseError) as info:
        open_store(path, "inputs")
    message = str(info.value)
    assert "\n" not in message and message.startswith(str(path))
    assert "nerd experiment new" in info.value.hint and "re-import" in info.value.hint


def test_refuses_other_files(tmp_path):
    text = tmp_path / "notes.sqlite"
    text.write_text("hello, this is not a database")
    with pytest.raises(StoreError, match="not an SQLite database"):
        open_store(text, "inputs")
    other = tmp_path / "other.sqlite"
    conn = sqlite3.connect(other)
    conn.execute("CREATE TABLE things (x)")
    conn.close()
    with pytest.raises(StoreError, match="SQLite file but not a nerd store"):
        open_store(other, "inputs")


def test_role_must_match(tmp_path):
    path = tmp_path / "inputs.sqlite"
    _create(path, "inputs").close()
    with pytest.raises(RoleError, match="is an inputs store, not a results store; open it as inputs"):
        open_store(path, "results", read_only=True)
    with pytest.raises(RoleError):
        open_store(path, "results", create=True, owner="ekc", project_uuid=PROJECT)


def test_only_the_owner_opens_for_writing(tmp_path):
    path = tmp_path / "ekc.sqlite"
    _create(path).close()
    with pytest.raises(RoleError, match="belongs to ppl_ekc, so ppl_smf cannot write it"):
        open_store(path, "results", owner="smf")
    open_store(path, "results", owner="ppl_ekc").close()
    open_store(path, "results", owner="smf", read_only=True).close()


def test_project_must_match_when_given(tmp_path):
    path = tmp_path / "ekc.sqlite"
    _create(path).close()
    with pytest.raises(StoreError, match="belongs to experiment"):
        open_store(path, "results", project_uuid=str(uuid.uuid4()), read_only=True)


def test_newer_schema_is_refused(tmp_path):
    path = tmp_path / "ekc.sqlite"
    conn = _create(path)
    with conn:
        conn.execute("UPDATE nerd_meta SET value = ? WHERE key = 'schema_version'",
                     (str(schema.SCHEMA_VERSION + 1),))
    conn.close()
    with pytest.raises(StoreError, match="newer than this nerd.*upgrade nerd"):
        open_store(path, "results", read_only=True)


def test_read_only_open_cannot_write_and_makes_no_side_files(tmp_path):
    path = tmp_path / "ekc.sqlite"
    _create(path).close()
    conn = open_store(path, "results", read_only=True)
    assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
    with pytest.raises(sqlite3.OperationalError, match="readonly|read-only"):
        conn.execute("INSERT INTO nerd_meta (key, value) VALUES ('x', 'y')")
    conn.close()
    assert _files(tmp_path) == ["ekc.sqlite"]


def test_cannot_create_read_only(tmp_path):
    with pytest.raises(StoreError, match="read-only"):
        open_store(tmp_path / "x.sqlite", "inputs", create=True, read_only=True,
                   owner="ekc", project_uuid=PROJECT)


def test_write_open_refreshes_derived_objects_only_when_stale(tmp_path, monkeypatch):
    path = tmp_path / "ekc.sqlite"
    _create(path).close()
    conn = open_store(path, "results")
    changes = conn.total_changes
    conn.close()
    assert changes == 0  # an unchanged store is not rewritten on open

    conn = open_store(path, "results")
    with conn:
        conn.execute("DELETE FROM meta_dictionary")
        conn.execute("UPDATE nerd_meta SET value = 'stale' WHERE key = 'derived_fingerprint'")
    conn.close()
    reader = open_store(path, "results", read_only=True)
    assert reader.execute("SELECT COUNT(*) FROM meta_dictionary").fetchone()[0] == 0
    reader.close()
    conn = open_store(path, "results")
    assert conn.execute("SELECT COUNT(*) FROM meta_dictionary").fetchone()[0] > 0
    assert read_meta(conn)["derived_fingerprint"] == store_connect.derived_fingerprint("results")
    conn.close()


def test_store_opened_for_writing_stays_in_delete_journal_mode(tmp_path):
    path = tmp_path / "ekc.sqlite"
    _create(path).close()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.close()
    conn = open_store(path, "results")
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    with conn:
        conn.execute("INSERT INTO nerd_meta (key, value) VALUES ('note', 'x')")
    conn.close()
    assert _files(tmp_path) == ["ekc.sqlite"]


def test_guards_follow_the_role_of_the_opened_store(tmp_path):
    conn = _create(tmp_path / "ekc.sqlite")
    assert roles.guards_installed(conn, "results")
    assert not roles.guards_installed(conn, "inputs")
    conn.close()
