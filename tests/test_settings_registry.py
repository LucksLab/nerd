"""Lab registry entries: IDs from content, idempotent adds, conflicts that show the difference."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from nerd import ids
from nerd.settings import registry
from nerd.settings.errors import SettingsError
from nerd.settings.lab import init_lab


@pytest.fixture
def lab(tmp_path):
    return init_lab(tmp_path / "lab", name="Test Lab").root


@pytest.mark.parametrize(("text", "molar"), [
    ("10mM", 0.01), ("10 mM", 0.01), ("1M", 1.0), ("0.5 M", 0.5), ("50uM", 5e-05),
    ("50µM", 5e-05), ("1e3uM", 1e-03),
])
def test_parse_concentration(text, molar):
    assert registry.parse_concentration(text) == molar


@pytest.mark.parametrize(("text", "message"), [
    ("10mm", "use M, mM or uM. Did you mean 'mM'"), ("10", "is not a concentration"),
    ("ten mM", "is not a concentration"), ("10 nM", "use M, mM or uM"),
])
def test_bad_concentrations_say_how_to_write_one(text, message):
    with pytest.raises(SettingsError, match=message) as info:
        registry.parse_concentration(text)
    assert "10mM" in info.value.hint


def test_parse_component():
    assert registry.parse_component("MgCl2=10mM") == {"name": "MgCl2", "concentration_m": 0.01}
    with pytest.raises(SettingsError, match="NAME=CONC"):
        registry.parse_component("MgCl2")


def test_construct_from_fasta_or_sequence_gets_the_sequence_hash_id(lab, tmp_path):
    fasta = tmp_path / "wt.fa"
    fasta.write_text(">ZTP WT\nGGAUCC aaguu\nACGT\n")
    header, sequence = registry.read_fasta(fasta)
    assert header == "ZTP WT" and sequence == "GGAUCCaaguuACGT"
    entry = registry.construct_entry(name="ZTP_WT", disp_name="WT", sequence=sequence)
    assert entry["id"] == ids.construct_id("ggatccaagttacgt")
    first = registry.add_entry(lab, entry, added_by="abc123", now="t1")
    assert first.status == "added"
    stored = yaml.safe_load(first.path.read_text())
    assert stored == dict(entry, added_by="abc123", added_at="t1")
    assert first.path == lab / "registry" / "constructs" / ("%s.yaml" % entry["id"])
    # Same content again: nothing is written, the first adder is kept.
    again = registry.add_entry(lab, dict(entry), added_by="zz9", now="t2")
    assert again.status == "unchanged" and again.entry["added_by"] == "abc123"
    assert yaml.safe_load(first.path.read_text())["added_at"] == "t1"


def test_same_sequence_under_another_name_is_a_conflict(lab):
    registry.add_entry(lab, registry.construct_entry(name="WT", sequence="ACGU"), added_by="a")
    with pytest.raises(SettingsError) as info:
        registry.add_entry(lab, registry.construct_entry(name="other", sequence="acgt"), added_by="a")
    message = str(info.value)
    assert "name: 'WT' in the registry, 'other' here" in message
    # The sequences match once normalized, so only the name is a difference.
    assert "sequence" not in message
    assert "already registered as 'WT'" in info.value.hint


def test_same_sequence_in_another_case_or_with_t_is_unchanged(lab):
    first = registry.add_entry(lab, registry.construct_entry(name="WT", sequence="GGAUCC"),
                               added_by="a", now="2026-01-01T00:00:00Z")
    for spelling in ("ggaucc", "GGATCC", "gga tcc", "GgAuCc"):
        again = registry.add_entry(lab, registry.construct_entry(name="WT", sequence=spelling),
                                   added_by="b")
        assert again.status == "unchanged" and again.id == first.id
    stored = registry.read_entry(first.path)
    assert stored["sequence"] == "GGAUCC" and stored["added_by"] == "a"


def test_a_different_sequence_is_still_a_different_construct(lab):
    first = registry.add_entry(lab, registry.construct_entry(name="WT", sequence="GGAUCC"),
                               added_by="a")
    other = registry.add_entry(lab, registry.construct_entry(name="WT", sequence="GGAUCA"),
                               added_by="a")
    assert other.status == "added" and other.id != first.id


def test_fasta_with_several_records_is_refused(tmp_path):
    fasta = tmp_path / "two.fa"
    fasta.write_text(">a\nACGT\n>b\nACGT\n")
    with pytest.raises(SettingsError, match="has 2 records"):
        registry.read_fasta(fasta)


def test_buffer_components_in_any_order_are_the_same_buffer(lab):
    first = registry.buffer_entry(name="Schwalbe_bistris", ph=6.5,
                                  components=["MgCl2=10mM", "bistris=50mM"])
    second = registry.buffer_entry(name="Schwalbe_bistris", ph="6.5",
                                   components=["bistris=0.05M", "MgCl2=10000uM"])
    assert first == second and first["id"] == "buf_schwalbe-bistris"
    assert [c["name"] for c in first["components"]] == ["bistris", "MgCl2"]
    assert registry.add_entry(lab, first, added_by="a").status == "added"
    assert registry.add_entry(lab, second, added_by="a").status == "unchanged"
    different = registry.buffer_entry(name="Schwalbe_bistris", ph=7, components=["MgCl2=10mM"])
    with pytest.raises(SettingsError, match=r"ph: 6.5 in the registry, 7.0 here; "
                                            r"components: \[50 mM bistris, 10 mM MgCl2\]"):
        registry.add_entry(lab, different, added_by="a")


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"ph": 15}, "outside 0-14"), ({"ph": "x"}, "not a number"),
    ({"ph": 7, "components": ["A=1mM", "a=2mM"]}, "given twice"),
])
def test_bad_buffers(kwargs, message):
    with pytest.raises(SettingsError, match=message):
        registry.buffer_entry(name="b", **kwargs)


def test_additives_probes_and_people(lab):
    ztp = registry.additive_entry(name="ZTP", kind="ligand")
    assert ztp == {"id": "add_ztp", "type": "additive", "name": "ZTP", "kind": "ligand"}
    with pytest.raises(SettingsError, match="Did you mean 'metal'"):
        registry.additive_entry(name="Mg", kind="metl")
    assert registry.probe_entry(name="DMS")["id"] == "prb_dms"
    person = registry.person_entry(name="Ada Lovelace", netid="abc123")
    assert person["id"] == "ppl_abc123"
    registry.add_entry(lab, ztp, added_by="a")
    with pytest.raises(SettingsError, match="kind: 'ligand' in the registry, 'metal' here") as info:
        registry.add_entry(lab, registry.additive_entry(name="ztp", kind="metal"), added_by="a")
    assert "pick another name" in info.value.hint


def test_list_entries_sorted_by_type_and_tolerates_bad_files(lab):
    registry.add_entry(lab, registry.probe_entry(name="DMS"), added_by="a")
    registry.add_entry(lab, registry.buffer_entry(name="zeta", ph=7), added_by="a")
    registry.add_entry(lab, registry.buffer_entry(name="alpha", ph=7), added_by="a")
    registry.add_entry(lab, registry.construct_entry(name="WT", sequence="ACGT"), added_by="a")
    (lab / "registry" / "probes" / "prb_broken.yaml").write_text("id: something_else\n")
    (lab / "registry" / "probes" / ".~prb_dms.yaml.1.tmp").write_text("partial")
    entries = registry.list_entries(lab)
    assert [(e["type"], e.get("name")) for e in entries] == [
        ("construct", "WT"), ("buffer", "alpha"), ("buffer", "zeta"),
        ("probe", None), ("probe", "DMS")]
    broken = [e for e in entries if e["id"] == "prb_broken"][0]
    assert "malformed" in broken["error"]
    assert [e["id"] for e in registry.list_entries(lab, "buffers")] == [
        "buf_alpha", "buf_zeta"]
    with pytest.raises(SettingsError, match="Did you mean 'probe'"):
        registry.list_entries(lab, "prob")
    assert registry.describe(entries[1]) == "pH 7.0"

