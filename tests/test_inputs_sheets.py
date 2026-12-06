"""Sample sheets and create configs into the inputs store, and the sheets' optional columns."""

from __future__ import annotations

import csv
from collections import Counter

import pytest

from nerd.inputs import (
    InputsConfigError, inputs_from_sheet, load_sheet_inputs, read_create_config, resolve_input_path,
)
from nerd.samples.check import check_sheet, load_sheet
from nerd.sheetbuilder.catalog import EntityCatalog
from nerd.sheetbuilder.export import export
from nerd.sheetbuilder.model import SAMPLE_COLUMNS, Sheet, columns_for
from nerd.sheetbuilder.validate import validate
from tests.inputs_helpers import (
    DEMO_CONFIGS, DEMO_SHEET, REPO, RUN, count, fastq_dir, make_lab, query, run, standard_lab,
)

HEADER = ["sequencing_run_name", "sample_name", "fq_dir", "r1_file", "r2_file", "reaction_group",
          "temperature", "replicate", "reaction_time", "probe", "probe_concentration", "RT", "treated",
          "buffer", "construct", "done_by"]


def _write_sheet(path, rows, extra=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER + list(extra))
        writer.writerows(rows)
    return path


def _row(name, time, *extra, replicate="a", treated=1, group="g1", temperature=37):
    probe, conc = ("dms", 0.0158) if treated else ("etoh", 0)
    return ["run1", name, "../fastq", "%s_R1.fastq.gz" % name, "%s_R2.fastq.gz" % name, group, temperature,
            replicate, time, probe, conc, "MRT", treated, "pH7", "wt", "ekc", *extra]


def test_the_demo_sheet_imports_end_to_end(tmp_path):
    lab = make_lab(tmp_path)  # the demo's probes; its construct and buffer come from create_meta.yaml
    store = tmp_path / "proj" / ".nerd" / "inputs.sqlite"
    inputs = read_create_config(DEMO_CONFIGS / "create_meta.yaml")
    inputs.update(read_create_config(DEMO_CONFIGS / "create_probing_samples.yaml"))
    assert len(inputs["samples"]) == 78
    # The demo project is demo_folder/, which holds demo_data/.
    report = run(store, inputs, lab=lab, project_root=REPO / "demo_folder")
    assert report.ok and report.written, [i.line() for i in report.issues[:5]]
    assert not report.warnings

    assert count(store, "samples") == 78 and count(store, "reaction_groups") == 11
    groups = query(store, "SELECT varies, reaction_time_s FROM reaction_groups")
    assert Counter(g["varies"] for g in groups) == {"time": 11}
    assert all(g["reaction_time_s"] is None for g in groups)
    assert {g["varies_from"] for g in report.reaction_groups} == {"inferred"}
    # Every sample is in a group; the demo's controls each belong to one.
    assert count(store, "reaction_group_members") == 78
    # Paths in the sheet resolve against the sheet, and are stored relative to the project.
    (fq_dir,) = {r["fq_dir"] for r in query(store, "SELECT DISTINCT fq_dir FROM samples")}
    assert fq_dir == "experiment:demo_data/probe_data"
    assert resolve_input_path(REPO / "demo_folder", fq_dir) == \
        (DEMO_SHEET.parent / "../../../demo_data/probe_data").resolve()
    # Issues point at sheet lines: the first data row is line 2.
    assert min(s["row"] for s in report.samples) == 2

    again = run(store, inputs, lab=lab, project_root=REPO / "demo_folder")
    assert again.ok and not again.written and again.counts["samples"] == {"unchanged": 78}


def test_a_sheet_with_additives_and_varies_columns(tmp_path):
    fastq_dir(tmp_path, ["s1", "s2", "s3", "c1"])
    sheet = _write_sheet(tmp_path / "sheets" / "samples.csv", [
        _row("s1", 60, "ZTP:0mM", "additive:ZTP"),
        _row("s2", 60, "ZTP:10uM", "", replicate="b"),
        _row("s3", 60, "ZTP:50uM", ""),
        _row("c1", 60, "ZTP:50uM", "", treated=0),
    ], extra=["Additive", "group_varies"])
    inputs = load_sheet_inputs(sheet)
    assert inputs["samples"][0]["additives"] == "ZTP:0mM" and inputs["samples"][0]["varies"] == "additive:ZTP"
    assert [s["row"] for s in inputs["samples"]] == [2, 3, 4, 5]

    store = tmp_path / "inputs.sqlite"
    report = run(store, dict(inputs, sequencing_runs=[RUN]), lab=standard_lab(tmp_path))
    assert report.ok and report.written, [i.line() for i in report.issues]
    (group,) = report.reaction_groups
    assert (group["varies"], group["varies_from"], group["members"]) == ("additive:add_ztp", "declared", 4)
    replicates = query(store, "SELECT sample_name, replicate FROM samples ORDER BY sample_name")
    assert [tuple(r) for r in replicates] == [("c1", 1), ("s1", 1), ("s2", 2), ("s3", 1)]


def test_issues_name_the_sheet_and_its_lines(tmp_path):
    fastq_dir(tmp_path, ["s1", "s2"])
    sheet = _write_sheet(tmp_path / "sheets" / "samples.csv", [
        _row("s1", 30, "ZTP:1mM"), _row("s2", 60, "ZTP:1mm")], extra=["additives"])
    report = run(tmp_path / "inputs.sqlite", dict(load_sheet_inputs(sheet), sequencing_runs=[RUN]),
                 lab=standard_lab(tmp_path))
    (bad,) = report.errors
    assert (bad.code, bad.rows, bad.field, bad.file) == ("bad_value", [3], "additives", str(sheet.resolve()))
    assert "Did you mean 'mM'" in bad.message


def test_read_create_config_reads_inline_rows_and_sheets(tmp_path):
    fastq_dir(tmp_path, ["s1"])
    _write_sheet(tmp_path / "configs" / "to_import" / "s.csv", [_row("s1", 30)])
    config = tmp_path / "configs" / "create.yaml"
    config.write_text(
        "create:\n"
        "  probes: [{name: dms}]\n"
        "  sequencing_run: [{run_name: run1, date: '240101', sequencer: MiSeq, run_manager: ekc}]\n"
        "  samples: to_import/s.csv\n"
        "  reaction_groups: [{label: g1, varies: time}]\n")
    inputs = read_create_config(config)
    assert sorted(inputs) == ["probes", "reaction_groups", "samples", "sequencing_runs"]
    assert inputs["probes"] == [{"name": "dms", "file": str(config.resolve())}]
    assert inputs["samples"][0]["file"] == str((tmp_path / "configs" / "to_import" / "s.csv").resolve())


def test_read_create_config_errors(tmp_path):
    config = tmp_path / "create.yaml"
    config.write_text("create:\n  samples: missing.csv\n")
    with pytest.raises(InputsConfigError, match="resolves to"):
        read_create_config(config)
    config.write_text("run: {label: x}\n")
    with pytest.raises(InputsConfigError, match="no create: or nmr_create: block"):
        read_create_config(config)


# ------------------------------------------------------------------ sheet support

def test_a_sheet_without_the_optional_columns_loads_as_before(tmp_path):
    sheet, info = load_sheet(_write_sheet(tmp_path / "s.csv", [_row("s1", 30)]))
    assert list(sheet.rows[0].values) == SAMPLE_COLUMNS
    assert columns_for(sheet.rows) == SAMPLE_COLUMNS
    assert "additives" not in inputs_from_sheet(sheet)["samples"][0]


def test_the_optional_columns_load_under_their_aliases(tmp_path):
    sheet, info = load_sheet(_write_sheet(tmp_path / "s.csv", [_row("s1", 30, "ZTP:1mM", "time")],
                                          extra=["additive", "Varies"]))
    assert info["unknown_columns"] == []
    assert (sheet.rows[0].get("additives"), sheet.rows[0].get("varies")) == ("ZTP:1mM", "time")
    assert columns_for(sheet.rows) == SAMPLE_COLUMNS + ["additives", "varies"]


def test_validate_checks_the_optional_columns(tmp_path):
    fastq_dir(tmp_path, ["s1", "s2", "s3"])
    path = _write_sheet(tmp_path / "sheets" / "s.csv", [
        _row("s1", 30, "ZTP:1mm", "time"), _row("s2", 60, "", "tiem"), _row("s3", 90, "", "temperature")],
        extra=["additives", "varies"])
    report = check_sheet(path, reference_severity=None)
    by_code = {i["code"]: i for i in report["issues"]}
    assert by_code["bad_additives"]["row_uid"] == 2 and "Did you mean 'mM'" in by_code["bad_additives"]["message"]
    assert by_code["bad_varies"]["row_uid"] == 3
    assert "different varies: temperature, time" in by_code["varies_conflict"]["message"]


def test_check_accepts_the_optional_columns_create_reads(tmp_path):
    # 0.3's create reads additives and varies, so they are ordinary columns.
    fastq_dir(tmp_path, ["s1"])
    path = _write_sheet(tmp_path / "sheets" / "s.csv", [_row("s1", 30, "ZTP:1mM")], extra=["additives"])
    report = check_sheet(path, reference_severity=None)
    assert not any(i["code"] in {"unknown_column", "inputs_only_column"} for i in report["issues"])


def test_a_bad_optional_cell_stops_nerd_run_create(tmp_path):
    from nerd.configuration import ConfigValidationError, resolve_config, validate_config

    fastq_dir(tmp_path, ["s1"])
    _write_sheet(tmp_path / "configs" / "s.csv", [_row("s1", 30, "ZTP:1mm", "tiem")],
                 extra=["additives", "varies"])
    config = tmp_path / "configs" / "c.yaml"
    config.write_text("run:\n  label: x\n  output_dir: out\ncreate:\n  samples: s.csv\n")
    cfg, _ = resolve_config(config)
    with pytest.raises(ConfigValidationError) as info:
        validate_config(cfg)
    assert "Did you mean 'mM'" in str(info.value) and "Did you mean 'time'" in str(info.value)
    assert "--dry-run" in info.value.hint
    report = check_sheet(tmp_path / "configs" / "s.csv", reference_severity=None)
    assert {"bad_additives", "bad_varies"} <= {i["code"] for i in report["issues"] if i["severity"] == "error"}


def test_export_writes_the_optional_columns_only_when_used(tmp_path):
    sheet = Sheet()
    sheet.add_row({"sample_name": "a", "fq_dir": "x"})
    export(sheet, EntityCatalog(), str(tmp_path), "import")
    written = tmp_path / "configs" / "to_import" / "probing_samples.csv"
    assert written.read_text().splitlines()[0].split(",") == SAMPLE_COLUMNS

    sheet.add_row({"sample_name": "b", "fq_dir": "x", "additives": "ZTP:1mM"})
    export(sheet, EntityCatalog(), str(tmp_path), "import")
    assert written.read_text().splitlines()[0].split(",") == SAMPLE_COLUMNS + ["additives"]
    assert validate(sheet, EntityCatalog(), check_files=False)["by_code"].get("bad_additives") is None
