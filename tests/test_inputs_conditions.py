"""Parsing the values a sample row is written with: additives, varies, replicates, units."""

from __future__ import annotations

import pytest

from nerd.inputs.conditions import (
    Amount, parse_additives, parse_amount, parse_replicate, parse_treated, parse_varies,
)


@pytest.mark.parametrize(("text", "value", "unit", "molar"), [
    ("10mM", 10.0, "mM", 0.01), ("1 M", 1.0, "M", 1.0), ("50uM", 50.0, "uM", 5e-05),
    ("50µM", 50.0, "uM", 5e-05), ("50μM", 50.0, "uM", 5e-05), ("250nM", 250.0, "nM", 2.5e-07),
    ("1e3uM", 1000.0, "uM", 1e-03), ("0mM", 0.0, "mM", 0.0),
])
def test_amounts_keep_the_unit_written_and_convert_to_molar(text, value, unit, molar):
    amount = parse_amount(text)
    assert (amount.value, amount.unit) == (value, unit)
    assert amount.molar == molar


@pytest.mark.parametrize(("text", "message"), [
    ("10mm", "Did you mean 'mM'"), ("10 pM", "not one of M, mM, uM, nM"),
    ("ten mM", "is not a concentration"), ("10", "has no unit"), ("-1mM", "negative"),
])
def test_bad_amounts_say_how_to_write_one(text, message):
    with pytest.raises(ValueError, match=message):
        parse_amount(text)


def test_additives_cell_lists_each_additive_and_its_amount():
    parsed = parse_additives("ZTP:1mM;MgCl2:10mM")
    assert [(a.ref, a.amount) for a in parsed] == [("ZTP", Amount(1.0, "mM")), ("MgCl2", Amount(10.0, "mM"))]
    # = works as well as :, spaces and a trailing ; are fine, and blank is no additives.
    assert [a.ref for a in parse_additives(" ZTP = 1 mM ; ")] == ["ZTP"]
    assert parse_additives("") == [] and parse_additives(None) == [] and parse_additives("NaN") == []


def test_additives_without_a_unit_wait_for_the_default_unit():
    (parsed,) = parse_additives("ZTP:5")
    assert parsed.amount == Amount(5.0, None) and parsed.amount.molar is None


def test_additives_from_the_dict_api():
    assert [(a.ref, a.amount.molar) for a in parse_additives({"ZTP": "1mM"})] == [("ZTP", 0.001)]
    listed = parse_additives([{"additive": "ZTP", "concentration": 2, "unit": "uM"}])
    assert [(a.ref, a.amount) for a in listed] == [("ZTP", Amount(2.0, "uM"))]
    with pytest.raises(ValueError, match="unknown additive key 'conc'"):
        parse_additives([{"additive": "ZTP", "conc": 2}])


@pytest.mark.parametrize(("text", "message"), [
    ("ZTP", "is not NAME:CONCENTRATION"), ("ZTP:1mM;ztp:2mM", "listed twice"),
    ("ZTP:1MM", "additive ZTP: unit 'MM'"), (":1mM", "is not NAME:CONCENTRATION"),
])
def test_bad_additives(text, message):
    with pytest.raises(ValueError, match=message):
        parse_additives(text)


@pytest.mark.parametrize(("text", "value"), [
    ("time", "time"), ("Temperature", "temperature"), ("probe_concentration", "probe_concentration"),
    ("reaction_time", "time"), ("probe_conc", "probe_concentration"),
    ("additive:ZTP", "additive:ZTP"), ("additive: add_ztp", "additive:add_ztp"), ("", None),
])
def test_varies(text, value):
    assert parse_varies(text) == value


@pytest.mark.parametrize(("text", "message"), [
    ("tiem", "Did you mean 'time'"), ("additive:", "names no additive"), ("buffer", "is not a condition"),
])
def test_bad_varies(text, message):
    with pytest.raises(ValueError, match=message):
        parse_varies(text)


@pytest.mark.parametrize(("text", "value"), [
    ("a", 1), ("b", 2), ("C", 3), ("1", 1), (2, 2), ("3.0", 3), (4.0, 4),
])
def test_replicate_letters_count_from_a(text, value):
    assert parse_replicate(text) == value


@pytest.mark.parametrize("text", ["0", "1.5", "ab", "", "-1"])
def test_bad_replicates(text):
    with pytest.raises(ValueError, match="replicate"):
        parse_replicate(text)


@pytest.mark.parametrize(("text", "value"), [("1", 1), ("0", 0), ("true", 1), ("No", 0), (True, 1), (0, 0)])
def test_treated(text, value):
    assert parse_treated(text) == value


def test_treated_refuses_anything_else():
    with pytest.raises(ValueError, match="must be 1 or 0"):
        parse_treated("maybe")
