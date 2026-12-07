import time

import pytest

from nerd import ids


def test_uuid7_layout_and_order():
    a = ids.uuid7_hex(ms=1_700_000_000_000, rand=bytes(10))
    b = ids.uuid7_hex(ms=1_700_000_000_001, rand=bytes(10))
    assert len(a) == 32 and a < b
    assert a[12] == "7"  # version nibble
    assert int(a[16], 16) >> 2 == 0b10  # variant bits
    assert int(a[:12], 16) == 1_700_000_000_000


def test_new_id_is_prefixed_and_timestamped():
    before = time.time_ns() // 1_000_000
    value = ids.new_id("sample")
    assert value.startswith("smp_")
    assert ids.kind_of(value) == "sample"
    assert before <= ids.created_ms(value) <= time.time_ns() // 1_000_000


def test_new_id_refuses_content_kinds():
    with pytest.raises(ids.IdError):
        ids.new_id("construct")


def test_construct_id_ignores_case_whitespace_and_u():
    seq = "ggtgtaAGGT TGAAC"
    assert ids.construct_id(seq) == ids.construct_id("GGUGUAAGGUUGAAC")
    assert ids.construct_id(seq) != ids.construct_id("GGTGTAAGGTTGAAA")
    assert ids.is_id(ids.construct_id(seq), "construct")


def test_construct_id_rejects_non_nucleotides():
    with pytest.raises(ids.IdError):
        ids.construct_id("ACGTX1")
    with pytest.raises(ids.IdError):
        ids.construct_id("  ")


def test_named_ids():
    assert ids.named_id("buffer", "Schwalbe_bistris") == "buf_schwalbe-bistris"
    assert ids.named_id("additive", "MgCl2") == "add_mgcl2"
    assert ids.named_id("probe", " DMS ") == "prb_dms"
    with pytest.raises(ids.IdError):
        ids.named_id("sample", "x")
    with pytest.raises(ids.IdError):
        ids.named_id("buffer", "  ")


@pytest.mark.parametrize("bad", ["", "smp", "xyz_123", "smp_123", "con_abc", "SMP_" + "0" * 32])
def test_parse_id_rejects_malformed(bad):
    assert not ids.is_id(bad)


def test_project_ids_are_uuid7():
    value = ids.new_id("experiment")
    assert value.startswith("exp_") and ids.kind_of(value) == "experiment"
    assert ids.created_ms(value) > 0
    assert "experiment" in ids.GENERATED_KINDS
