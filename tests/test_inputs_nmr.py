"""NMR reactions in the inputs store: additives, trace files and the path rule."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from tests.inputs_helpers import codes, issue, query, run, standard_lab


@pytest.fixture
def project(tmp_path):
    """A configs/ folder with one trace file, and where the YAML would be."""
    data = tmp_path / "data" / "dms_25C_rep1"
    data.mkdir(parents=True)
    (tmp_path / "data" / "dms_25C_rep1.csv").write_text("time,peak\n0,1.0\n300,0.9\n")
    (tmp_path / "data" / "ztp_25C_rep1.csv").write_text("time,peak\n0,1.0\n")
    configs = tmp_path / "configs"
    configs.mkdir()
    return configs / "create_nmr.yaml"


def _reaction(**overrides: Any) -> Dict[str, Any]:
    reaction = {
        "reaction_type": "deg", "temperature": 25.0, "replicate": 1, "num_scans": 64, "time_per_read": 5.0,
        "total_kinetic_reads": 96, "total_kinetic_time": 28800.0, "probe": "dms", "probe_conc": 0.01585,
        "probe_solvent": "etoh", "substrate": "none", "substrate_conc": 0.0, "buffer": "pH7",
        "nmr_machine": "A600", "kinetic_data_dir": "../data/dms_25C_rep1",
        "trace_files": {"decay_trace": "../data/dms_25C_rep1.csv"},
    }
    reaction.update(overrides)
    return reaction


def test_a_reaction_with_additives_and_traces(tmp_path, project):
    store = tmp_path / "inputs.sqlite"
    reaction = _reaction(additives="ZTP:50uM", trace_files={
        "decay_trace": "../data/dms_25C_rep1.csv",
        "adduct_trace": {"path": "../data/ztp_25C_rep1.csv", "species": "ZTP"}})
    report = run(store, {"nmr_reactions": [reaction]}, lab=standard_lab(tmp_path), origin=project)
    assert report.ok and report.written, [i.line() for i in report.issues]
    assert report.counts["nmr_reactions"] == {"new": 1} and report.counts["nmr_trace_files"] == {"new": 2}

    (stored,) = query(store, "SELECT * FROM nmr_reactions")
    # Paths resolve against the YAML they are written in, and are stored relative to the
    # project root (the store's folder here).
    assert stored["kinetic_data_dir"] == "experiment:data/dms_25C_rep1"
    assert (stored["time_per_read_min"], stored["total_kinetic_time_s"]) == (5.0, 28800.0)
    assert (stored["probe_id"], stored["buffer_id"]) == ("prb_dms", "buf_ph7")
    traces = query(store, "SELECT role, path, species, checksum FROM nmr_trace_files ORDER BY role")
    assert [(t["role"], t["species"]) for t in traces] == [("adduct_trace", "ZTP"), ("decay_trace", None)]
    assert traces[1]["path"] == "experiment:data/dms_25C_rep1.csv"
    assert all(t["checksum"].startswith("sha256:") for t in traces)
    (additive,) = query(store, "SELECT additive_id, concentration, unit FROM nmr_reaction_additives")
    assert tuple(additive) == ("add_ztp", 50.0, "uM")


def test_reimporting_a_reaction_changes_nothing(tmp_path, project):
    store, lab = tmp_path / "inputs.sqlite", standard_lab(tmp_path)
    assert run(store, {"nmr_reactions": [_reaction()]}, lab=lab, origin=project).written
    again = run(store, {"nmr_reactions": [_reaction()]}, lab=lab, origin=project)
    assert again.ok and not again.written and again.counts["nmr_reactions"] == {"unchanged": 1}


def test_a_new_trace_role_is_added_to_an_existing_reaction(tmp_path, project):
    store, lab = tmp_path / "inputs.sqlite", standard_lab(tmp_path)
    assert run(store, {"nmr_reactions": [_reaction()]}, lab=lab, origin=project).written
    more = _reaction(trace_files={"decay_trace": "../data/dms_25C_rep1.csv",
                                  "adduct_trace": "../data/ztp_25C_rep1.csv"})
    report = run(store, {"nmr_reactions": [more]}, lab=lab, origin=project)
    assert report.written and report.counts["nmr_trace_files"] == {"new": 1}
    assert len(query(store, "SELECT * FROM nmr_trace_files")) == 2


def test_a_changed_reaction_is_an_issue(tmp_path, project):
    store, lab = tmp_path / "inputs.sqlite", standard_lab(tmp_path)
    assert run(store, {"nmr_reactions": [_reaction()]}, lab=lab, origin=project).written
    report = run(store, {"nmr_reactions": [_reaction(temperature=37)]}, lab=lab, origin=project)
    changed = issue(report, "nmr_reaction_changed")
    assert "temperature_c 25.0 vs 37.0" in changed.message and changed.section == "nmr_reactions"


def test_a_trace_file_edited_since_import_warns(tmp_path, project):
    store, lab = tmp_path / "inputs.sqlite", standard_lab(tmp_path)
    assert run(store, {"nmr_reactions": [_reaction()]}, lab=lab, origin=project).written
    (tmp_path / "data" / "dms_25C_rep1.csv").write_text("time,peak\n0,1.0\n")
    report = run(store, {"nmr_reactions": [_reaction()]}, lab=lab, origin=project)
    assert report.ok and issue(report, "trace_changed").severity == "warning"


def test_a_missing_trace_file_is_an_error(tmp_path, project):
    reaction = _reaction(trace_files={"decay_trace": "../data/nope.csv"})
    report = run(tmp_path / "inputs.sqlite", {"nmr_reactions": [reaction]}, lab=standard_lab(tmp_path),
                 origin=project)
    missing = issue(report, "missing_file")
    assert missing.field == "trace_files.decay_trace" and "resolves to" in missing.message
    assert "relative path resolves against the file it is written in" in missing.hint


def test_nmr_reactions_need_registered_probes_and_buffers(tmp_path, project):
    reaction = _reaction(probe="bzcn", buffer="pH9")
    report = run(tmp_path / "inputs.sqlite", {"nmr_reactions": [reaction]}, lab=standard_lab(tmp_path),
                 origin=project)
    assert sorted((i.kind, i.name) for i in report.issues if i.code == "not_in_registry") == \
        [("buffer", "pH9"), ("probe", "bzcn")]


def test_whole_number_fields_must_be_whole(tmp_path, project):
    report = run(tmp_path / "inputs.sqlite", {"nmr_reactions": [_reaction(num_scans=6.5)]},
                 lab=standard_lab(tmp_path), origin=project)
    assert "not a whole number" in issue(report, "bad_value").message
    assert codes(report) == ["bad_value"]
