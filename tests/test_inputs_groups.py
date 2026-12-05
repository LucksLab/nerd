"""Reaction groups: varies declared or inferred, and checked against the members."""

from __future__ import annotations

from typing import Any, Dict, List

from tests.inputs_helpers import RUN, codes, fastq_dir, issue, query, run, sample, standard_lab


def _series(tmp_path, values: List[Dict[str, Any]], label: str = "g1",
            control: Dict[str, Any] = None, **common: Any) -> List[Dict[str, Any]]:
    """Treated samples with the given per-row values (plus an optional untreated control)."""
    names = ["s%d" % i for i in range(len(values) + (1 if control is not None else 0))]
    folder = fastq_dir(tmp_path, names)
    rows = [sample(names[i], folder, reaction_group=label, **dict(common, **v)) for i, v in enumerate(values)]
    if control is not None:
        rows.append(sample(names[-1], folder, reaction_group=label, treated=0, probe="etoh",
                           probe_concentration_m=0, **dict(common, **control)))
    return rows


def _import(tmp_path, rows, *, groups=None, dry_run=False):
    inputs = {"sequencing_runs": [RUN], "samples": rows}
    if groups is not None:
        inputs["reaction_groups"] = groups
    return run(tmp_path / "inputs.sqlite", inputs, lab=standard_lab(tmp_path), dry_run=dry_run)


def _group(report, label="g1"):
    return next(g for g in report.reaction_groups if g["label"] == label)


def test_a_time_course_is_inferred_and_stores_its_fixed_conditions(tmp_path):
    rows = _series(tmp_path, [{"reaction_time_s": t} for t in (30, 60, 120.5)], control={"reaction_time_s": 120.5})
    report = _import(tmp_path, rows)
    assert report.ok and report.written, [i.line() for i in report.issues]
    group = _group(report)
    assert (group["varies"], group["varies_from"], group["members"]) == ("time", "inferred", 4)

    (stored,) = query(tmp_path / "inputs.sqlite", "SELECT * FROM reaction_groups")
    assert stored["varies"] == "time" and stored["reaction_time_s"] is None
    assert (stored["temperature_c"], stored["probe_concentration_m"]) == (37.0, 0.0158)
    assert (stored["probe_id"], stored["buffer_id"], stored["rt_protocol"]) == ("prb_dms", "buf_ph7", "MRT")
    # reaction_time stays a float, as written.
    times = [r["reaction_time_s"] for r in query(tmp_path / "inputs.sqlite",
                                                  "SELECT reaction_time_s FROM samples ORDER BY sample_name")]
    assert times == [30.0, 60.0, 120.5, 120.5]


def test_a_temperature_series_is_inferred(tmp_path):
    rows = _series(tmp_path, [{"temperature_c": t} for t in (25, 37, 45)])
    report = _import(tmp_path, rows)
    assert _group(report)["varies"] == "temperature"
    assert query(tmp_path / "inputs.sqlite", "SELECT temperature_c FROM reaction_groups")[0][0] is None


def test_a_probe_titration_is_inferred_and_controls_may_differ_in_probe_concentration(tmp_path):
    rows = _series(tmp_path, [{"probe_concentration_m": c} for c in (0.01, 0.02)], control={})
    report = _import(tmp_path, rows)
    assert report.ok, [i.line() for i in report.issues]
    assert _group(report)["varies"] == "probe_concentration"


def test_an_additive_titration_is_inferred_from_the_additives_column(tmp_path):
    # No ZTP and ZTP:0mM are the same amount; the varying additive is named by its ID.
    rows = _series(tmp_path, [{"additives": "ZTP:0mM"}, {"additives": "ZTP:1mM;MgCl2:5mM"},
                              {"additives": "MgCl2:5mM;ZTP:2mM"}])
    rows[0]["additives"] = "MgCl2:5mM"
    report = _import(tmp_path, rows)
    assert report.ok, [i.line() for i in report.issues]
    assert _group(report)["varies"] == "additive:add_ztp"
    stored = query(tmp_path / "inputs.sqlite",
                   "SELECT s.sample_name, a.additive_id, a.concentration, a.unit FROM sample_additives a "
                   "JOIN samples s ON s.id = a.sample_id ORDER BY s.sample_name, a.additive_id")
    assert [tuple(r) for r in stored] == [("s0", "add_mgcl2", 5.0, "mM"), ("s1", "add_mgcl2", 5.0, "mM"),
                                          ("s1", "add_ztp", 1.0, "mM"), ("s2", "add_mgcl2", 5.0, "mM"),
                                          ("s2", "add_ztp", 2.0, "mM")]


def test_two_differing_conditions_need_a_varies(tmp_path):
    rows = _series(tmp_path, [{"reaction_time_s": 30, "temperature_c": 25},
                              {"reaction_time_s": 60, "temperature_c": 37}])
    report = _import(tmp_path, rows)
    needed = issue(report, "varies_needed")
    assert "reaction time and temperature all differ" in needed.message
    assert "varies column" in needed.hint and needed.rows == [1, 2]
    assert not (tmp_path / "inputs.sqlite").exists()


def test_no_differing_condition_needs_a_varies(tmp_path):
    rows = _series(tmp_path, [{}, {}])
    report = _import(tmp_path, rows)
    assert "no condition differs" in issue(report, "varies_needed").message


def test_a_declared_varies_settles_it_and_others_may_not_differ(tmp_path):
    rows = _series(tmp_path, [{"reaction_time_s": 30, "temperature_c": 25},
                              {"reaction_time_s": 60, "temperature_c": 37}], varies="time")
    report = _import(tmp_path, rows)
    differs = issue(report, "group_condition_differs")
    assert "it varies reaction time, but temperature also differs" in differs.message


def test_varies_declared_on_a_reaction_groups_entry(tmp_path):
    rows = _series(tmp_path, [{"reaction_time_s": 60}, {"reaction_time_s": 60}])
    rows[1]["replicate"] = "b"
    report = _import(tmp_path, rows, groups=[{"label": "g1", "varies": "temperature"}])
    assert report.ok
    group = _group(report)
    assert (group["varies"], group["varies_from"]) == ("temperature", "declared")
    # Declared but constant: a warning, not an error.
    assert issue(report, "varies_constant").severity == "warning"


def test_varies_additive_names_the_additive_as_written(tmp_path):
    rows = _series(tmp_path, [{"additives": "ZTP:%duM" % c} for c in (0, 10, 50)], varies="additive:ztp")
    report = _import(tmp_path, rows)
    assert report.ok and _group(report)["varies"] == "additive:add_ztp"


def test_rows_of_one_group_must_agree_on_varies(tmp_path):
    rows = _series(tmp_path, [{"reaction_time_s": 30, "varies": "time"},
                              {"reaction_time_s": 60, "varies": "temperature"}])
    conflict = issue(_import(tmp_path, rows), "varies_conflict")
    assert "different varies (time, temperature)" in conflict.message and conflict.rows == [1, 2]


def test_the_construct_never_varies_within_a_group(tmp_path):
    rows = _series(tmp_path, [{"reaction_time_s": 30}, {"reaction_time_s": 60, "buffer": "nope"}])
    report = _import(tmp_path, rows)
    # The unknown buffer is reported, and the group waits until it is fixed.
    assert codes(report) == ["not_in_registry"]


def test_treated_samples_with_two_probes_are_mixed(tmp_path):
    rows = _series(tmp_path, [{"reaction_time_s": 30}, {"reaction_time_s": 60, "probe": "etoh"}])
    mixed = issue(_import(tmp_path, rows), "group_mixed")
    assert "more than one probe (prb_dms, prb_etoh)" in mixed.message or "(dms, etoh)" in mixed.message


def test_an_untreated_control_may_differ_only_in_treatment_and_the_varied_condition(tmp_path):
    rows = _series(tmp_path, [{"reaction_time_s": 30}, {"reaction_time_s": 60}],
                   control={"reaction_time_s": 60, "temperature_c": 25})
    differs = issue(_import(tmp_path, rows), "control_differs")
    assert "untreated control s2 differs from the treated samples in temperature 25 vs 37" in differs.message
    assert differs.rows == [3]


def test_a_group_of_controls_only_has_nothing_to_fit(tmp_path):
    rows = _series(tmp_path, [], control={})
    assert "no treated samples" in issue(_import(tmp_path, rows), "group_no_treated").message


def test_a_declared_group_without_samples_is_an_error(tmp_path):
    rows = _series(tmp_path, [{"reaction_time_s": 30}, {"reaction_time_s": 60}])
    report = _import(tmp_path, rows, groups=[{"label": "empty", "varies": "time"}])
    empty = issue(report, "group_empty")
    assert empty.name == "empty" and empty.section == "reaction_groups"


def test_a_control_shared_by_two_groups(tmp_path):
    folder = fastq_dir(tmp_path, ["a1", "a2", "b1", "b2", "ctl"])
    rows = [sample("a1", folder, reaction_time_s=30, reaction_group="A"),
            sample("a2", folder, reaction_time_s=60, reaction_group="A"),
            sample("b1", folder, reaction_time_s=30, temperature_c=37, replicate=2, reaction_group="B"),
            sample("b2", folder, reaction_time_s=60, replicate=2, reaction_group="B"),
            # One row listing both groups ...
            sample("ctl", folder, reaction_time_s=60, treated=0, probe="etoh", probe_concentration_m=0,
                   reaction_group="A;B")]
    report = _import(tmp_path, rows)
    assert report.ok and report.written, [i.line() for i in report.issues]
    assert [(g["label"], g["members"]) for g in report.reaction_groups] == [("A", 3), ("B", 3)]
    assert len(query(tmp_path / "inputs.sqlite", "SELECT * FROM samples")) == 5
    assert len(query(tmp_path / "inputs.sqlite", "SELECT * FROM reaction_group_members")) == 6


def test_a_control_shared_by_two_groups_on_two_identical_rows(tmp_path):
    folder = fastq_dir(tmp_path, ["a1", "a2", "b1", "b2", "ctl"])
    control = dict(reaction_time_s=60, treated=0, probe="etoh", probe_concentration_m=0)
    rows = [sample("a1", folder, reaction_time_s=30, reaction_group="A"),
            sample("a2", folder, reaction_time_s=60, reaction_group="A"),
            sample("ctl", folder, reaction_group="A", **control),
            sample("b1", folder, reaction_time_s=30, replicate=2, reaction_group="B"),
            sample("b2", folder, reaction_time_s=60, replicate=2, reaction_group="B"),
            # ... or the old way: the same sample on a second row, in the other group.
            sample("ctl", folder, reaction_group="B", **control)]
    report = _import(tmp_path, rows)
    assert report.ok, [i.line() for i in report.issues]
    assert report.counts["samples"] == {"new": 5}
    assert report.counts["reaction_group_members"]["new"] == 6
