"""The 0.3 store schema: one DDL for every role, global IDs, dictionaries."""

import re
import sqlite3
import uuid
from pathlib import Path

import pytest

from nerd import ids
from nerd.store import dictionary, open_store, read_meta, schema

from tests.helpers_read import LEGACY_FIXTURE

PROJECT = str(uuid.uuid4())

#: 0.2's parameter dictionary, frozen when 0.2's code was deleted: param -> units
#: (or (units, log_base) for logged params). 0.3 keeps it, with probe_tc renamed timecourse.
PARAM_UNITS_0_2 = {
    "timecourse": {
        "kobs": "1/s", "kobs_err": "1/s", "kdeg": "1/s", "kdeg_err": "1/s", "kappa": "dimensionless",
        "kappa_err": "dimensionless", "fmod0": "dimensionless", "fmod0_err": "dimensionless",
        "log_kobs": ("ln(1/s)", "e"), "log_kobs_err": ("ln(1/s)", "e"), "log_kdeg": ("ln(1/s)", "e"),
        "log_kdeg_err": ("ln(1/s)", "e"), "log_kappa": ("ln(dimensionless)", "e"),
        "log_kappa_err": ("ln(dimensionless)", "e"), "log_fmod0": ("ln(dimensionless)", "e"),
        "log_fmod0_err": ("ln(dimensionless)", "e"), "diag:r2": "dimensionless",
    },
    "tempgrad.arrhenius": {
        "slope": "K", "slope_err": "K", "intercept": ("ln(1/s)", "e"), "intercept_err": ("ln(1/s)", "e"),
        "activation_energy_kcal_per_mol": "kcal/mol", "activation_energy_err_kcal_per_mol": "kcal/mol",
        "activation_energy_sd_kcal_per_mol": "kcal/mol", "activation_energy_q2_5_kcal_per_mol": "kcal/mol",
        "activation_energy_q97_5_kcal_per_mol": "kcal/mol", "fixed_activation_energy_kcal_per_mol": "kcal/mol",
        "diag:r2": "dimensionless",
    },
    "tempgrad.two_state_melt": {
        "a": "K", "a_err": "K", "b": ("ln(1/s)", "e"), "b_err": ("ln(1/s)", "e"), "c": "K", "c_err": "K",
        "d": ("ln(1/s)", "e"), "d_err": ("ln(1/s)", "e"), "f": "kcal/mol", "f_err": "kcal/mol", "g": "°C",
        "g_err": "°C",
    },
    "nmr.lmfit_deg": {
        "k_value": "1/s", "k_error": "1/s", "tau": "s", "decay_stderr": "s", "amplitude": None,
        "r2": "dimensionless", "chisq": None, "aic": None, "bic": None, "species": None, "model": None,
    },
    "nmr.ode_lsq_ntp_add": {
        "k_value": "1/(M·s)", "k_error": "1/(M·s)", "k_deg": "1/s", "S_factor": "dimensionless",
        "r2": "dimensionless", "chisq": None, "success": None, "message": None, "species": None, "model": None,
    },
}
#: Columns 0.2's later migrations added to the released 0.2 database in tests/data
#: (v0002: nerd_meta and the dictionaries; v0003: is_best; fit provenance: task_id).
COLUMNS_ADDED_IN_0_2 = {
    ("nerd_meta", "key"), ("nerd_meta", "value"), ("nerd_meta", "updated_at"),
    ("meta_dictionary", "table_name"), ("meta_dictionary", "column_name"), ("meta_dictionary", "meaning"),
    ("meta_dictionary", "units"), ("meta_dictionary", "allowed_values"),
    ("meta_param_dictionary", "domain"), ("meta_param_dictionary", "param_name"),
    ("meta_param_dictionary", "meaning"), ("meta_param_dictionary", "units"), ("meta_param_dictionary", "log_base"),
    ("probe_tc_fit_runs", "is_best"), ("probe_tc_fit_runs", "task_id"),
}


def _create(tmp_path, role, name=None):
    return open_store(tmp_path / (name or "%s.sqlite" % role), role, create=True, owner="ekc",
                      project_uuid=PROJECT)


def _tables(conn):
    return [str(row[0]) for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]


@pytest.mark.parametrize("role", schema.ROLES)
def test_every_role_gets_the_same_tables_and_metadata(tmp_path, role):
    conn = _create(tmp_path, role)
    assert _tables(conn) == sorted(schema.TABLE_NAMES)
    meta = read_meta(conn)
    assert meta["role"] == role
    assert meta["schema_version"] == str(schema.SCHEMA_VERSION)
    assert meta["experiment_id"] == PROJECT
    assert meta["owner"] == "ppl_ekc"
    assert meta["nerd_version"] and meta["created_at"].endswith("Z")
    assert ("sealed" in meta) == (role == "saved")
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA application_id").fetchone()[0] == schema.APPLICATION_ID
    assert conn.execute("PRAGMA user_version").fetchone()[0] == schema.SCHEMA_VERSION
    conn.close()
    # Built under a temporary name and renamed; nothing else is left behind.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["%s.sqlite" % role]


def test_no_table_uses_an_integer_key_that_could_cross_files(tmp_path):
    conn = _create(tmp_path, "saved")
    for name, sql in conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'"):
        assert "AUTOINCREMENT" not in sql.upper(), name
        pk = [row for row in conn.execute("PRAGMA table_info(%s)" % name) if row["pk"]]
        assert pk, "%s has no primary key" % name
        if len(pk) == 1:
            assert pk[0]["type"] == "TEXT", "%s has a single non-TEXT key" % name
    conn.close()


@pytest.mark.parametrize("table, kind", [
    ("constructs", "construct"), ("buffers", "buffer"), ("additives", "additive"), ("probes", "probe"),
    ("people", "person"), ("sequencing_runs", "sequencing_run"), ("samples", "sample"),
    ("reaction_groups", "reaction_group"), ("nmr_reactions", "nmr_reaction"), ("results", "result"),
    ("core_tasks", "task"),
])
def test_id_columns_refuse_the_wrong_prefix(tmp_path, table, kind):
    conn = _create(tmp_path, "saved")
    conn.execute("PRAGMA foreign_keys = OFF")
    # Fill every NOT NULL column so the id CHECK is the constraint that fails.
    filler = {"TEXT": "x", "INTEGER": 1, "REAL": 1.0}
    columns = [row for row in conn.execute("PRAGMA table_info(%s)" % table)
               if row["name"] != "id" and row["notnull"] and row["dflt_value"] is None]
    names = ["id"] + [row["name"] for row in columns]
    values = ["wrong_0123"] + [filler[row["type"]] for row in columns]
    with pytest.raises(sqlite3.IntegrityError, match=r"id GLOB '%s_\*'" % ids.PREFIXES[kind]):
        conn.execute("INSERT INTO %s (%s) VALUES (%s)" % (table, ", ".join(names), ", ".join("?" for _ in names)),
                     values)
    conn.close()


def test_every_column_is_in_the_dictionary(tmp_path):
    conn = _create(tmp_path, "inputs")
    documented = {(r[0], r[1]) for r in conn.execute("SELECT table_name, column_name FROM meta_dictionary")}
    actual = {
        (table, row[1]) for table in _tables(conn) for row in conn.execute("PRAGMA table_info(%s)" % table)
    }
    assert actual == documented
    conn.close()


def test_unit_columns_carry_their_units(tmp_path):
    conn = _create(tmp_path, "results")
    units = {(r[0], r[1]): r[2] for r in conn.execute(
        "SELECT table_name, column_name, units FROM meta_dictionary")}
    suffixes = {"_c": dictionary.CELSIUS, "_s": dictionary.SECONDS, "_m": dictionary.MOLAR,
                "_min": dictionary.MINUTES}
    for (table, column), unit in units.items():
        for suffix, expected in suffixes.items():
            if column.endswith(suffix) and column not in {"result_id", "task_id"}:
                assert unit == expected, (table, column)
    assert units[("samples", "temperature_c")] == "°C"
    assert units[("samples", "reaction_time_s")] == "s"
    assert units[("samples", "probe_concentration_m")] == "M"
    assert units[("mut_count_values", "fmod")] == "dimensionless"
    conn.close()


def test_param_dictionary_is_the_0_2_dictionary_with_timecourse_renamed():
    units = {domain: {name: (spec[1], spec[2]) if spec[2] else spec[1] for name, spec in params.items()}
             for domain, params in dictionary.PARAM_DICTIONARY.items()}
    assert units == PARAM_UNITS_0_2
    assert all(spec[0] for params in dictionary.PARAM_DICTIONARY.values() for spec in params.values())


def test_param_dictionary_rows_are_written(tmp_path):
    conn = _create(tmp_path, "results")
    row = conn.execute("SELECT units, log_base FROM meta_param_dictionary "
                       "WHERE domain = 'timecourse' AND param_name = 'log_kobs'").fetchone()
    assert tuple(row) == ("ln(1/s)", "e")
    assert dictionary.param_units("nmr.ode_lsq_ntp_add", "k_value") == "1/(M·s)"
    conn.close()


def test_enumerations_are_listed_as_allowed_values(tmp_path):
    conn = _create(tmp_path, "inputs")
    allowed = dict(conn.execute(
        "SELECT table_name || '.' || column_name, allowed_values FROM meta_dictionary "
        "WHERE allowed_values IS NOT NULL").fetchall())
    assert '"nmr_kinetic_fit"' in allowed["results.step"]
    assert '"additive:<additive id>"' in allowed["reaction_groups.varies"]
    assert '"picked"' in allowed["results.pick"]
    conn.close()


def test_payload_cascades_from_the_result_header(tmp_path):
    conn = _create(tmp_path, "results")
    rid = ids.new_id("result")
    with conn:
        conn.execute(
            "INSERT INTO results (id, step, subject_kind, subject_id, owner, version, settings_json, "
            "settings_hash, uses_hash) VALUES (?, 'timecourse', 'reaction_group', ?, 'ppl_ekc', 1, '{}', 'h', 'u')",
            (rid, ids.new_id("reaction_group")))
        conn.execute("INSERT INTO timecourse_fits (result_id, fit_index, fit_kind, site, valtype) "
                     "VALUES (?, 1, 'round3_constrained', 12, 'modrate')", (rid,))
        conn.execute("INSERT INTO timecourse_params (result_id, fit_index, param_name, param_numeric, units) "
                     "VALUES (?, 1, 'kobs', 0.001, '1/s')", (rid,))
        conn.execute("INSERT INTO result_qc (result_id, check_name, status, observed_numeric) "
                     "VALUES (?, 'r2_median', 'pass', 0.97)", (rid,))
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        with conn:
            conn.execute("INSERT INTO timecourse_params (result_id, fit_index, param_name) "
                         "VALUES (?, 2, 'kobs')", (rid,))
    with conn:
        conn.execute("DELETE FROM results WHERE id = ?", (rid,))
    for table in ("timecourse_fits", "timecourse_params", "result_qc"):
        assert conn.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0] == 0
    conn.close()


def test_payload_tables_list_every_result_child(tmp_path):
    conn = _create(tmp_path, "results")
    children = set()
    for table in _tables(conn):
        for fk in conn.execute("PRAGMA foreign_key_list(%s)" % table):
            if fk["table"] == "results":
                children.add(table)
    assert children == set(schema.PAYLOAD_TABLES) | {"result_uses"}
    conn.close()


@pytest.mark.parametrize("value, ok", [
    ("time", True), ("temperature", True), ("probe_concentration", True),
    ("additive:add_ztp", True), ("additive:ZTP", False), ("additive:", False), ("ph", False), ("", False),
])
def test_varies_vocabulary(value, ok):
    assert schema.is_valid_varies(value) is ok


def test_person_id_accepts_a_netid_or_an_id():
    assert schema.person_id("ekc") == "ppl_ekc"
    assert schema.person_id("EKC") == "ppl_ekc"
    assert schema.person_id("ppl_smf") == "ppl_smf"


def test_utc_now_matches_the_sql_default(tmp_path):
    conn = _create(tmp_path, "inputs")
    sql_now = conn.execute("SELECT strftime('%Y-%m-%dT%H:%M:%fZ', 'now')").fetchone()[0]
    assert len(schema.utc_now()) == len(sql_now) == len("2026-12-05T10:00:00.123Z")
    conn.close()


# --- docs/design/store-schema.md stays complete ----------------------------------

DESIGN_DOC = Path(__file__).resolve().parents[1] / "docs" / "design" / "store-schema.md"


def _doc_section(heading):
    text = DESIGN_DOC.read_text(encoding="utf-8")
    start = text.index("\n## %s\n" % heading)
    end = text.find("\n## ", start + 1)
    return text[start:end if end != -1 else len(text)]


def _mapping_rows():
    rows = []
    for line in _doc_section("Mapping from the 0.2 schema").splitlines():
        match = re.match(r"^\| `(\w+)\.(\w+)` \| (.+?) \|", line)
        if match:
            rows.append((match.group(1), match.group(2), match.group(3)))
    return rows


def test_design_doc_maps_every_0_2_column():
    conn = sqlite3.connect("%s?mode=ro" % LEGACY_FIXTURE.resolve().as_uri(), uri=True)
    old = {
        (table, row[1])
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                                     "AND name NOT LIKE 'sqlite_%'").fetchall()
        for row in conn.execute("PRAGMA table_info(%s)" % table)
    } | COLUMNS_ADDED_IN_0_2
    conn.close()
    mapped = {(table, column) for table, column, _ in _mapping_rows()}
    assert old - mapped == set(), "0.2 columns missing from the mapping"
    assert mapped - old == set(), "mapping names columns 0.2 does not have"


def test_design_doc_mapping_targets_exist(tmp_path):
    conn = _create(tmp_path, "saved")
    new = {(t, row[1]) for t in schema.TABLE_NAMES for row in conn.execute("PRAGMA table_info(%s)" % t)}
    conn.close()
    for table, column, home in _mapping_rows():
        if home.strip() == "dropped":
            continue
        target = re.fullmatch(r"`(\w+)\.(\w+)`", home.strip())
        assert target, "%s.%s: home must be `table.column` or dropped, not %r" % (table, column, home)
        assert target.groups() in new, "%s.%s maps to missing %s" % (table, column, home)


def test_design_doc_lists_every_store_table_by_role():
    section = _doc_section("Tables by role")
    listed = set(re.findall(r"^\| `(\w+)` \|", section, re.M))
    assert listed == set(schema.TABLE_NAMES)


def test_design_doc_has_no_yaml_blocks():
    # tests/test_generated_docs.py validates ```yaml blocks as workflow configs.
    assert "```yaml" not in DESIGN_DOC.read_text(encoding="utf-8")
