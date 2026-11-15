"""nerd_meta and the data dictionaries written by init_schema."""

import shutil
import uuid
from pathlib import Path

import pytest

import nerd
from nerd.db import api as db_api
from nerd.db import dictionary
from nerd.db import metadata as db_metadata
from nerd.db.migrations import LATEST_VERSION
from nerd.project import load_project, render_project_toml

LEGACY_FIXTURE = Path(__file__).parent / "data" / "legacy_v0.sqlite"


def _meta(conn):
    return {row[0]: row[1] for row in conn.execute("SELECT key, value FROM nerd_meta")}


def _fresh(tmp_path, name="nerd.sqlite"):
    conn = db_api.connect(tmp_path / name)
    db_api.init_schema(conn)
    return conn


def test_nerd_meta_is_filled(tmp_path):
    conn = _fresh(tmp_path)
    meta = _meta(conn)
    assert meta["schema_version"] == str(LATEST_VERSION)
    assert meta["nerd_version"] == nerd.__version__
    uuid.UUID(meta["db_uuid"])
    assert meta["created_at"]
    # Outside a project the project keys exist but are NULL.
    assert meta["project_id"] is None
    assert meta["project_name"] is None
    assert meta["owner"] is None
    conn.close()


def test_db_uuid_and_created_at_are_set_once(tmp_path):
    conn = _fresh(tmp_path)
    first = _meta(conn)
    conn.execute("UPDATE nerd_meta SET value = 'stale' WHERE key = 'nerd_version'")
    conn.commit()
    db_api.init_schema(conn)
    second = _meta(conn)
    assert second["nerd_version"] == nerd.__version__
    assert second["db_uuid"] == first["db_uuid"]
    assert second["created_at"] == first["created_at"]
    conn.close()


def test_project_name_is_recorded_and_owner_is_null(tmp_path):
    root = tmp_path / "proj"
    (root / ".nerd").mkdir(parents=True)
    (root / ".nerd" / "project.toml").write_text(render_project_toml("EKC.07.00.001"))
    project = load_project(root)
    conn = db_api.connect(project.database)
    db_api.init_schema(conn)  # project discovered from the database path
    meta = _meta(conn)
    assert meta["project_id"] == "EKC.07.00.001"
    assert meta["project_name"] == "EKC.07.00.001"
    assert meta["owner"] is None
    conn.close()


def test_explicit_project_with_owner(tmp_path):
    class Project:
        name = "demo"
        owner = "lab"

    conn = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(conn, project=Project())
    meta = _meta(conn)
    assert (meta["project_id"], meta["owner"]) == ("demo", "lab")
    # A later open without a project keeps the recorded project.
    db_api.init_schema(conn)
    assert _meta(conn)["project_id"] == "demo"
    conn.close()


def test_database_outside_its_project_is_not_attributed(tmp_path):
    root = tmp_path / "proj"
    (root / ".nerd").mkdir(parents=True)
    (root / ".nerd" / "project.toml").write_text(render_project_toml("EKC.07.00.001"))
    conn = db_api.connect(root / "other.sqlite")
    db_api.init_schema(conn)
    assert _meta(conn)["project_id"] is None
    conn.close()


def test_every_column_is_in_the_dictionary(tmp_path):
    """Every table and view column has a meta_dictionary row, and nothing else does."""
    conn = _fresh(tmp_path)
    tables = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
        )
    ]
    documented = {
        (row[0], row[1]) for row in conn.execute("SELECT table_name, column_name FROM meta_dictionary")
    }
    actual = {
        (table, row[1]) for table in tables for row in conn.execute("PRAGMA table_info(%s)" % table)
    }
    assert actual == documented
    conn.close()


def test_dictionary_units(tmp_path):
    conn = _fresh(tmp_path)

    def col(table, column):
        return conn.execute(
            "SELECT units FROM meta_dictionary WHERE table_name = ? AND column_name = ?",
            (table, column),
        ).fetchone()[0]

    def param(domain, name):
        return tuple(
            conn.execute(
                "SELECT units, log_base FROM meta_param_dictionary WHERE domain = ? AND param_name = ?",
                (domain, name),
            ).fetchone()
        )

    assert col("probe_reactions", "reaction_time") == "s"
    assert col("probe_reactions", "temperature") == "°C"
    assert col("probe_reactions", "probe_concentration") == "M"
    assert col("nmr_reactions", "probe_conc") == "M"
    for unknown in ("time_per_read", "total_kinetic_time", "substrate_conc"):
        assert col("nmr_reactions", unknown) is None
    assert param("probe_tc", "kobs") == ("1/s", None)
    assert param("probe_tc", "kdeg") == ("1/s", None)
    assert param("probe_tc", "kappa") == ("dimensionless", None)
    assert param("probe_tc", "fmod0") == ("dimensionless", None)
    assert param("probe_tc", "log_kobs") == ("ln(1/s)", "e")
    assert param("tempgrad.two_state_melt", "g") == ("°C", None)
    assert param("tempgrad.two_state_melt", "f") == ("kcal/mol", None)
    assert param("tempgrad.two_state_melt", "f_err") == ("kcal/mol", None)
    assert param("tempgrad.arrhenius", "activation_energy_kcal_per_mol") == ("kcal/mol", None)
    assert param("tempgrad.arrhenius", "activation_energy_err_kcal_per_mol") == ("kcal/mol", None)
    assert param("tempgrad.arrhenius", "slope") == ("K", None)
    assert param("tempgrad.arrhenius", "intercept") == ("ln(1/s)", "e")
    assert param("nmr.lmfit_deg", "k_value") == ("1/s", None)
    assert param("nmr.ode_lsq_ntp_add", "k_value") == ("1/(M·s)", None)
    for domain, params in dictionary.PARAM_DICTIONARY.items():
        for name in params:
            if name.startswith("log_"):
                assert params[name][2] == "e", (domain, name)
    conn.close()


def test_current_database_is_not_rewritten(tmp_path):
    conn = _fresh(tmp_path)
    before = conn.total_changes
    assert db_api.init_schema(conn) == []
    assert conn.total_changes == before
    conn.close()


def test_dictionary_change_triggers_refresh(tmp_path, monkeypatch):
    conn = _fresh(tmp_path)
    patched = dict(dictionary.PARAM_DICTIONARY)
    patched["probe_tc"] = {**patched["probe_tc"], "new_param": ("New.", "1/s", None)}
    monkeypatch.setattr(dictionary, "PARAM_DICTIONARY", patched)
    db_api.init_schema(conn)
    row = conn.execute(
        "SELECT units FROM meta_param_dictionary WHERE param_name = 'new_param'"
    ).fetchone()
    assert row[0] == "1/s"
    assert _meta(conn)["derived_fingerprint"] == db_metadata.derived_fingerprint()
    conn.close()


def test_legacy_upgrade_fills_metadata(tmp_path):
    target = tmp_path / "nerd.sqlite"
    shutil.copy(LEGACY_FIXTURE, target)
    conn = db_api.connect(target)
    assert db_api.init_schema(conn) == [1, 2, 3]
    meta = _meta(conn)
    assert meta["schema_version"] == "3"
    assert conn.execute("SELECT COUNT(*) FROM meta_param_dictionary").fetchone()[0] > 0
    conn.close()
