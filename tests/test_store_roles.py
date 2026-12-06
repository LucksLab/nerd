"""Role guards: each store role writes only its own tables; saved stores seal."""

import sqlite3
import uuid

import pytest

from nerd import ids
from nerd.store import RoleError, StoreError, open_store, read_meta, roles, schema, seal

PROJECT = str(uuid.uuid4())


def _create(tmp_path, role):
    return open_store(tmp_path / ("%s.sqlite" % role), role, create=True, owner="ekc", project_uuid=PROJECT)


def _add_registry(conn):
    conn.execute("INSERT INTO constructs (id, family, name, version, sequence, disp_name) "
                 "VALUES (?, 'fam', 'WT', '1', 'ggACGU', '4U_wt')", (ids.construct_id("ggACGU"),))
    conn.execute("INSERT INTO buffers (id, name, disp_name, pH, composition) "
                 "VALUES ('buf_schwalbe-bistris', 'Schwalbe_bistris', 'pH6.5_A', 6.5, '150 mM bis-tris')")
    conn.execute("INSERT INTO probes (id, name) VALUES ('prb_dms', 'dms')")


def _add_sample(conn):
    seq = ids.new_id("sequencing_run")
    smp = ids.new_id("sample")
    conn.execute("INSERT INTO sequencing_runs (id, run_name, date, sequencer, run_manager) "
                 "VALUES (?, 'run1', '230607', 'MiSeq', 'ekc')", (seq,))
    conn.execute(
        "INSERT INTO samples (id, sample_name, sequencing_run_id, fq_dir, r1_file, r2_file, construct_id, "
        "buffer_id, probe_id, temperature_c, probe_concentration_m, reaction_time_s, treated, replicate, "
        "rt_protocol, done_by) VALUES (?, 's1', ?, '/fq', 'r1.fq.gz', 'r2.fq.gz', ?, 'buf_schwalbe-bistris', "
        "'prb_dms', 25.0, 0.0159, 600.0, 1, 1, 'MRT', 'ekc')",
        (smp, seq, ids.construct_id("ggACGU")),
    )
    return smp


def _add_result(conn):
    rid = ids.new_id("result")
    conn.execute(
        "INSERT INTO results (id, step, subject_kind, subject_id, owner, version, settings_json, "
        "settings_hash, uses_hash) VALUES (?, 'mut_count', 'sample', ?, 'ppl_ekc', 1, '{}', 'h', 'u')",
        (rid, ids.new_id("sample")))
    return rid


def _add_task(conn):
    tid = ids.new_id("task")
    conn.execute("INSERT INTO core_tasks (id, task_name, scope_kind, output_dir, label) "
                 "VALUES (?, 'mut_count', 'sample', '/out', 'label')", (tid,))
    return tid


def test_writable_tables_partition_the_schema():
    inputs, results = roles.writable_tables("inputs"), roles.writable_tables("results")
    assert inputs & results == set(schema.tables_in(schema.META, schema.TASKS))
    assert inputs | results == set(schema.TABLE_NAMES)
    assert roles.writable_tables("saved") == set(schema.TABLE_NAMES)
    assert "samples" in inputs and "results" not in inputs
    assert "results" in results and "constructs" not in results


def test_inputs_store_writes_inputs_and_tasks_but_not_results(tmp_path):
    conn = _create(tmp_path, "inputs")
    with conn:
        _add_registry(conn)
        _add_sample(conn)
        _add_task(conn)
    with pytest.raises(sqlite3.IntegrityError, match="results cannot be written in an inputs store"):
        with conn:
            _add_result(conn)
    with pytest.raises(sqlite3.IntegrityError, match="mut_count_values cannot be written in an inputs store"):
        with conn:
            conn.execute("INSERT INTO mut_count_values (result_id, valtype, site, read_depth) "
                         "VALUES ('res_x', 'modrate', 1, 10)")
    conn.close()


def test_results_store_writes_results_and_tasks_but_not_inputs(tmp_path):
    conn = _create(tmp_path, "results")
    with conn:
        rid = _add_result(conn)
        _add_task(conn)
        conn.execute("UPDATE results SET pick = 'picked' WHERE id = ?", (rid,))
    for table, sql in (
        ("constructs", "INSERT INTO constructs (id, family, name, version, sequence, disp_name) "
                       "VALUES ('con_0123456789abcdef', 'f', 'n', '1', 'ACGU', 'd')"),
        ("samples", "INSERT INTO samples (id) VALUES ('smp_x')"),
        ("reaction_groups", "INSERT INTO reaction_groups (id, label, varies) VALUES ('grp_x', 'g', 'time')"),
        ("people", "INSERT INTO people (id, netid) VALUES ('ppl_smf', 'smf')"),
    ):
        with pytest.raises(sqlite3.IntegrityError, match="%s cannot be written in a results store" % table):
            with conn:
                conn.execute(sql)
    conn.close()


def test_results_store_refuses_updates_and_deletes_of_input_rows(tmp_path):
    # Row triggers fire only for rows that exist, so slip one row in first.
    conn = _create(tmp_path, "results")
    conn.execute("DROP TRIGGER nerd_guard_people_insert")
    with conn:
        conn.execute("INSERT INTO people (id, netid) VALUES ('ppl_smf', 'smf')")
    for sql in ("UPDATE people SET name = 'S'", "DELETE FROM people"):
        with pytest.raises(sqlite3.IntegrityError, match="people cannot be written in a results store"):
            with conn:
                conn.execute(sql)
    conn.close()


def test_guard_messages_name_the_table_the_role_and_where_to_write():
    messages = {sql for _, sql in roles.guard_triggers("results")}
    assert any("samples cannot be written in a results store; inputs belong in the experiment owner''s "
               ".nerd/inputs.sqlite" in sql for sql in messages)
    assert roles.guard_triggers("saved") == []


def test_saved_store_is_writable_until_sealed_then_read_only(tmp_path):
    conn = _create(tmp_path, "saved")
    with conn:
        _add_registry(conn)
        _add_sample(conn)
        rid = _add_result(conn)
        _add_task(conn)
    seal(conn)
    meta = read_meta(conn)
    assert meta["sealed"] == "1" and meta["sealed_at"]
    for sql, args in (
        ("UPDATE results SET pick = 'rejected' WHERE id = ?", (rid,)),
        ("DELETE FROM samples", ()),
        ("INSERT INTO probes (id, name) VALUES ('prb_x', 'x')", ()),
        ("UPDATE nerd_meta SET value = '0' WHERE key = 'sealed'", ()),
        ("DELETE FROM meta_dictionary", ()),
    ):
        with pytest.raises(sqlite3.IntegrityError, match="sealed"):
            with conn:
                conn.execute(sql, args)
    seal(conn)  # sealing twice is a no-op
    conn.close()


def test_sealed_store_opens_read_only_but_not_for_writing(tmp_path):
    path = tmp_path / "saved.sqlite"
    conn = _create(tmp_path, "saved")
    seal(conn)
    conn.close()
    with pytest.raises(RoleError, match="sealed"):
        open_store(path, "saved")
    reader = open_store(path, "saved", read_only=True)
    assert read_meta(reader)["sealed"] == "1"
    reader.close()


def test_only_saved_stores_can_be_sealed(tmp_path):
    conn = _create(tmp_path, "results")
    with pytest.raises(RoleError, match="Only a saved store can be sealed"):
        seal(conn)
    conn.close()


def test_seal_refuses_a_store_with_dangling_references(tmp_path):
    conn = _create(tmp_path, "saved")
    conn.execute("PRAGMA foreign_keys = OFF")
    with conn:
        conn.execute("INSERT INTO nucleotides (construct_id, site, base, base_region) "
                     "VALUES ('con_0123456789abcdef', 1, 'A', '1')")
    conn.execute("PRAGMA foreign_keys = ON")
    with pytest.raises(StoreError, match="nucleotides"):
        seal(conn)
    assert read_meta(conn)["sealed"] == "0"
    conn.close()


def test_missing_guards_are_reinstalled_on_the_next_write_open(tmp_path):
    path = tmp_path / "results.sqlite"
    conn = _create(tmp_path, "results")
    conn.execute("DROP TRIGGER nerd_guard_samples_insert")
    conn.close()
    conn = open_store(path, "results")
    assert roles.guards_installed(conn, "results")
    conn.close()


def test_unknown_role_is_refused(tmp_path):
    with pytest.raises(RoleError, match="Unknown store role"):
        open_store(tmp_path / "x.sqlite", "runs", create=True, owner="ekc", project_uuid=PROJECT)
