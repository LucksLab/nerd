"""The name patterns: a number joined to a word, several patterns in order, and suggestions."""

from __future__ import annotations

import pytest

from nerd.sheetbuilder import fillers
from nerd.sheetbuilder.model import MANUAL, Sheet
from nerd.sheetbuilder.pattern import TokenRegistry, compile_pattern, parse_name
from nerd.sheetbuilder.pattern.suggest import suggest_pattern

REGISTRY = TokenRegistry.load()
DASH = "[id]-[construct]-[temp]c-[replicate]-[tp_num]-[treated]"
UNDERSCORE = "[id]_[construct]_[temp]C_rep[replicate]_tp[tp_num]_[treated]"


def test_a_number_joined_to_a_word_is_read_without_a_warning():
    compiled = compile_pattern("[id]_[construct_family]_[construct_name][temp]c_[replicate]", REGISTRY)
    assert compiled.warnings == []
    parsed = parse_name("001_fourU_WT10c_a", compiled, REGISTRY)
    assert parsed["matched"] and parsed["values"]["temperature"] == 10
    assert parsed["values"]["construct"] == "fourU_WT"
    decimal = parse_name("001_fourU_A8C52.5c_b", compiled, REGISTRY)
    assert decimal["values"]["temperature"] == 52.5 and decimal["values"]["construct"] == "fourU_A8C"


def test_two_text_tokens_joined_are_still_ambiguous():
    assert compile_pattern("[construct][doneby]", REGISTRY).warnings


def _sheet(*names):
    sheet = Sheet()
    for name in names:
        sheet.add_row({"sample_name": name})
    return sheet


def test_the_first_pattern_that_reads_a_name_wins_and_is_recorded():
    sheet = _sheet("01-wt-25c-a-1-p", "04_wt_37C_rep2_tp1_m", "unreadable")
    result = fillers.apply_patterns(sheet, [compile_pattern(DASH, REGISTRY), compile_pattern(UNDERSCORE, REGISTRY)],
                                    REGISTRY)
    assert [entry["matched"] for entry in result["patterns"]] == [1, 1]
    assert (result["matched"], result["unmatched"], result["unmatched_uids"]) == (2, 1, [3])
    first, second, third = sheet.rows
    assert (first.pattern, second.pattern, third.pattern) == (DASH, UNDERSCORE, None)
    assert third.unmatched and not first.unmatched
    assert second.get("temperature") == 37 and second.get("treated") == 0
    assert second.context == {"id": "04", "tp_num": 1}


def test_reading_again_clears_what_the_last_patterns_wrote_but_keeps_hand_edits():
    sheet = _sheet("01-wt-25c-a-1-p", "04_wt_37C_rep2_tp1_m")
    both = [compile_pattern(DASH, REGISTRY), compile_pattern(UNDERSCORE, REGISTRY)]
    fillers.apply_patterns(sheet, both, REGISTRY)
    sheet.rows[1].set("construct", "typed", MANUAL, force=True)
    fillers.apply_patterns(sheet, both[:1], REGISTRY)
    row = sheet.rows[1]
    assert row.unmatched and row.pattern is None and row.context == {}
    assert row.get("temperature") == "" and row.get("construct") == "typed"
    # Only some rows, and force to overwrite the hand edit.
    result = fillers.apply_patterns(sheet, both, REGISTRY, uids=[2], force=True)
    assert result["matched"] == 1 and row.get("construct") == "wt"


@pytest.mark.parametrize(("name", "pattern"), [
    ("04_wt_37C_rep2_tp1_p", "[id]_[construct]_[temp]C_[replicate]_[tp_num]_[treated]"),
    ("01-wt-25c-a-1", "[id]-[construct]-[temp]c-[replicate]-[tp_num]"),
    ("01-wt-52.5c-a-1-p", DASH),
])
def test_a_suggestion_edits_the_nearest_pattern(name, pattern):
    found = suggest_pattern(name, [DASH], REGISTRY)
    assert found is not None and found.pattern == pattern and found.based_on == DASH
    assert parse_name(name, compile_pattern(found.pattern, REGISTRY), REGISTRY)["matched"]


@pytest.mark.parametrize(("name", "pattern"), [
    ("001-fourU-WT-25c-a-3-p", "[id]-[construct_family]-[construct_name]-[temp]c-[replicate]-[tp_num]-[treated]"),
    ("001_fourU_WT10c_a_1_p", "[id]_[construct_family]_[construct_name][temp]c_[replicate]_[tp_num]_[treated]"),
    ("sampleX_25c_30min_p_S12", "[construct]_[temp]c_[time_min]min_[treated]_[*]"),
    ("wt-25C-1-2-p", "[construct]-[temp]C-[replicate]-[tp_num]-[treated]"),
])
def test_without_a_close_pattern_one_is_guessed_from_the_name(name, pattern):
    found = suggest_pattern(name, [], REGISTRY)
    assert found is not None and found.pattern == pattern and found.based_on is None


def test_nothing_is_suggested_for_an_empty_name():
    assert suggest_pattern("", [DASH], REGISTRY) is None


def test_validate_caps_the_issues_it_lists():
    from nerd.sheetbuilder.catalog import EntityCatalog
    from nerd.sheetbuilder.validate import validate

    sheet = _sheet(*["s%d" % n for n in range(5)])
    capped = validate(sheet, EntityCatalog(), issue_limit=3)
    assert len(capped["issues"]) == 3 and capped["truncated"] is True
    every = validate(sheet, EntityCatalog(), issue_limit=None)
    assert len(every["issues"]) == every["error_count"] + every["warning_count"] and every["truncated"] is False
