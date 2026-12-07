"""The create task end to end: definitions, sheets, path rules and derived samples, without a lab.

dms and etoh are built-in probes, so a create config that defines its
construct and buffer imports with no lab joined.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nerd.inputs import InputsConfigError, load_sheet_inputs, read_create_config
from tests.helpers_workflows import config, inputs_store, new_project, query, run, write_csv
from tests.inputs_helpers import RUN, SEQUENCE, fastq_dir

SHEET_HEADER = ["sequencing_run_name", "sample_name", "fq_dir", "r1_file", "r2_file", "reaction_group",
                "temperature", "replicate", "reaction_time", "probe", "probe_concentration", "RT", "treated",
                "buffer", "construct", "done_by"]
SUBSAMPLE = "seqtk sample -s {seed} {R1} {count} > {OUT_R1} && seqtk sample -s {seed} {R2} {count} > {OUT_R2}"


def _definitions():
    return {
        "constructs": [{"family": "Salm_4U", "name": "WT", "version": 2, "sequence": SEQUENCE, "disp_name": "4U_wt"}],
        "buffers": [{"name": "Schwalbe_bistris", "pH": 6.5, "composition": "150 mM bis-tris", "disp_name": "pH6.5_A"}],
        "sequencing_runs": [{"run_name": "run1", "date": "20250607", "sequencer": "MiSeq", "run_manager": "EKC"}],
    }


def _sample_row(name="s1", **overrides):
    row = {"sample_name": name, "sequencing_run": "run1", "fq_dir": "../fastq", "r1_file": "%s_R1.fastq.gz" % name,
           "r2_file": "%s_R2.fastq.gz" % name, "reaction_group": "65_1", "temperature": 65, "replicate": 1,
           "reaction_time": 20, "probe": "dms", "probe_concentration": 0.01585, "RT": "MRT", "treated": 1,
           "buffer": "pH6.5_A", "construct": "4U_wt", "done_by": "EKC"}
    row.update(overrides)
    return row


@pytest.fixture
def project(tmp_path):
    root = new_project(tmp_path)
    fastq_dir(root, ["s1", "s2"])
    return root


def _count(root, table):
    return query(inputs_store(root), "SELECT COUNT(*) FROM %s" % table)[0][0]


def test_create_imports_its_own_definitions_without_a_lab(project):
    block = dict(_definitions(), samples=[_sample_row()], reaction_groups=[{"label": "65_1", "varies": "time"}])
    outcome = run(project, "create", config("create", block))
    assert outcome.status == "completed", outcome.summary.failures
    counts = {table: _count(project, table) for table in
              ("constructs", "nucleotides", "buffers", "probes", "sequencing_runs", "samples", "reaction_groups")}
    assert counts == {"constructs": 1, "nucleotides": len(SEQUENCE), "buffers": 1, "probes": 1,
                      "sequencing_runs": 1, "samples": 1, "reaction_groups": 1}
    # The built-in dms probe is copied into the project, as a lab entry would be.
    assert [tuple(r) for r in query(inputs_store(project), "SELECT id, name FROM probes")] == [("prb_dms", "dms")]
    (member,) = query(inputs_store(project), "SELECT g.label, s.sample_name, s.fq_dir FROM reaction_group_members m "
                                             "JOIN reaction_groups g ON g.id = m.group_id "
                                             "JOIN samples s ON s.id = m.sample_id")
    assert tuple(member) == ("65_1", "s1", "experiment:fastq")
    issues = [item["message"] for item in outcome.summary.metrics["inputs"]["issues"]]
    assert any("No lab is joined" in message for message in issues)
    # The same config again changes nothing.
    assert run(project, "create", config("create", block)).status == "cached"


def test_a_fractional_reaction_time_is_stored_as_real(project):
    block = dict(_definitions(), samples=[_sample_row(reaction_time="2.5", reaction_group="")])
    assert run(project, "create", config("create", block)).status == "completed"
    assert query(inputs_store(project), "SELECT reaction_time_s FROM samples")[0][0] == 2.5


def test_a_derived_sample_is_stored_with_its_parent_and_settings(project):
    block = dict(_definitions(), samples=[_sample_row(reaction_group="")], derived_samples=[{
        "child_name": "s1__subsample-n1000-s7", "parent_sample": "s1", "kind": "subsample", "tool": "seqtk",
        "params": {"count": 1000, "seed": 7}, "cmd_template": SUBSAMPLE}])
    assert run(project, "create", config("create", block)).status == "completed"
    (row,) = query(inputs_store(project), "SELECT d.child_name, d.kind, d.tool, d.cmd_template, d.params_json, "
                                          "d.cache_key, s.sample_name FROM derived_samples d "
                                          "JOIN samples s ON s.id = d.parent_sample_id")
    assert (row["child_name"], row["kind"], row["tool"], row["sample_name"]) == (
        "s1__subsample-n1000-s7", "subsample", "seqtk", "s1")
    assert "{R1}" in row["cmd_template"] and "{OUT_R2}" in row["cmd_template"]
    assert json.loads(row["params_json"]) == {"count": 1000, "seed": 7}
    assert len(row["cache_key"]) >= 40  # a content hash


def test_a_derived_sample_needs_its_parent(project):
    block = {"derived_samples": [{"child_name": "ghost__sub", "parent_sample": "missing_parent", "kind": "subsample",
                                  "tool": "seqtk", "params": {"count": 10, "seed": 1}, "cmd_template": SUBSAMPLE}]}
    outcome = run(project, "create", config("create", block))
    assert outcome.status == "failed"
    (failure,) = outcome.summary.failures
    assert failure.code == "unknown_sample" and "'missing_parent'" in failure.message
    # The store holds the failed task's record (create records its tasks there), and no derived sample.
    assert _count(project, "derived_samples") == 0


# ---------------------------------------------------------------------------
# Sheets and the path rule
# ---------------------------------------------------------------------------

def test_a_sheet_with_remote_fastqs_loads_every_row(tmp_path):
    sheet = tmp_path / "probing_samples.csv"
    rows = []
    for index in range(1, 15):
        name = "HIV_A27C_tp%d_p" % index
        rows.append(["260815_VH01990_81_AAHNF3NM5", name, "/projects/b1044/EKC/BCL_output", "%s_R1.fastq.gz" % name,
                     "%s_R2.fastq.gz" % name, "HIV_A27C_1", 23, 1, index * 900, "DMS", 0.01564, "uMRT", 1,
                     "pH6.4_HIV", "HIV_A27C", "EKC", "remote_hpc:quest"])
    write_csv(sheet, SHEET_HEADER + ["fq_source"], rows)

    samples = load_sheet_inputs(sheet)["samples"]

    assert len(samples) == 14
    first = samples[0]
    assert (first["sample_name"], first["fq_source"], first["rt_protocol"]) == (
        "HIV_A27C_tp1_p", "remote_hpc:quest", "uMRT")
    assert (first["sequencing_run"], first["reaction_time_s"], first["row"]) == (
        "260815_VH01990_81_AAHNF3NM5", "900", 2)


def _sheet_project(root: Path, fq_dir: str) -> Path:
    """configs/create.yaml naming configs/sheets/*.csv, whose paths are relative to the sheet."""
    write_csv(root / "configs" / "nt_info" / "wt.csv", ["site", "base", "base_region"],
              [[site, base.upper(), "1" if base.isupper() else ("0" if site <= 4 else "2")]
               for site, base in enumerate(SEQUENCE, start=1)])
    write_csv(root / "configs" / "sheets" / "samples.csv", SHEET_HEADER, [[
        "run1", "s1", fq_dir, "s1_R1.fastq.gz", "s1_R2.fastq.gz", "", 25, 1, 30, "dms", 0.01, "MRT", 1,
        "buf", "wt", "EKC"]])
    write_csv(root / "configs" / "sheets" / "constructs.csv",
              ["family", "name", "version", "sequence", "disp_name", "nt_info_csv"],
              [["fam", "WT", 1, SEQUENCE, "wt", "../nt_info/wt.csv"]])
    write_csv(root / "configs" / "sheets" / "buffers.csv", ["name", "pH", "composition", "disp_name"],
              [["buf", 7.0, "10 mM Tris", "buf"]])
    return root / "configs" / "create.yaml"


def test_sheet_paths_resolve_against_the_sheet_not_the_working_directory(project, tmp_path, monkeypatch):
    _sheet_project(project, "../../fastq")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # the working directory must not matter

    outcome = run(project, "create", config("create", {
        "samples": "sheets/samples.csv", "constructs": "sheets/constructs.csv", "buffers": "sheets/buffers.csv",
        "sequencing_runs": [RUN]}))

    assert outcome.status == "completed", outcome.summary.failures
    assert query(inputs_store(project), "SELECT fq_dir FROM samples")[0][0] == "experiment:fastq"
    regions = "".join(r[0] for r in query(inputs_store(project),
                                          "SELECT base_region FROM nucleotides ORDER BY site"))
    assert regions == "".join("1" if b.isupper() else ("0" if i < 4 else "2") for i, b in enumerate(SEQUENCE))


def test_a_missing_sheet_fq_dir_names_the_sheet_and_the_absolute_path(project):
    sheet = _sheet_project(project, "../fastq").parent / "sheets" / "samples.csv"  # one level short
    outcome = run(project, "create", config("create", {
        "samples": "sheets/samples.csv", "constructs": "sheets/constructs.csv", "buffers": "sheets/buffers.csv",
        "sequencing_runs": [RUN]}), dry_run=True)
    (missing,) = [item for item in outcome.plan["inputs"]["issues"] if item["code"] == "missing_file"]
    assert (missing["field"], missing["file"], missing["rows"]) == ("fq_dir", str(sheet.resolve()), [2])
    assert missing["message"] == "fq_dir '../fastq' resolves to %s, which does not exist." % (
        (project / "configs" / "fastq").resolve())
    assert missing["value"] == "../fastq"
    assert "resolves against the sheet" in missing["hint"]
    assert not inputs_store(project).exists()


def test_a_missing_sheet_names_the_config_the_value_and_the_absolute_path(tmp_path):
    config_path = tmp_path / "create.yaml"
    config_path.write_text("run:\n  label: x\ncreate:\n  samples: to_import/absent.csv\n")
    with pytest.raises(InputsConfigError) as excinfo:
        read_create_config(config_path)
    message = str(excinfo.value)
    assert str(config_path.resolve()) in message
    assert "'to_import/absent.csv'" in message
    assert str((tmp_path / "to_import" / "absent.csv").resolve()) in message


def test_a_sample_without_fq_source_is_local(project):
    # 0.2 gave existing rows fq_source local on migration; 0.3 stores it for every row.
    block = dict(_definitions(), samples=[_sample_row("s2", reaction_group="")])
    assert run(project, "create", config("create", block)).status == "completed"
    assert query(inputs_store(project), "SELECT fq_source FROM samples")[0][0] == "local"
