import csv
import json
import sqlite3
from pathlib import Path

import pytest
from nerd.db import api as db_api
from nerd.pipeline.tasks.create import CreateTask
from nerd.pipeline.tasks.base import TaskContext


def make_ctx(tmp_path, db_path: Path, label: str = "TestLabel", output_dir: Path = None):
    if output_dir is None:
        output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True, exist_ok=True)
    conn = db_api.connect(db_path)
    db_api.init_schema(conn)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = TaskContext(
        db=conn,
        backend="local",
        workdir=run_dir,
        threads=2,
        mem_gb=1,
        time="00:01:00",
        label=label,
        output_dir=str(output_dir),
    )
    return ctx, run_dir


def minimal_create_inputs(rg_label: str = "65_1"):
    return {
        "construct": {
            "family": "Salm_4U_thermometer",
            "name": "WT",
            "version": 2,
            "sequence": "ggtgtaagggtgaagtgtaAGGTTGAACTTTTGAATAGTGATTCAGGAGGTTAATGGAAgtaaaggtaatgaaggtgaag",
            "disp_name": "4U_wt",
        },
        "buffer": {
            "name": "Schwalbe_bistris",
            "pH": 6.5,
            "composition": "150 mM bis-tris, 15 mM Kx(HPO4)y, 25 mM KCl",
            "disp_name": "pH6.5_A",
        },
        "sequencing_run": {
            "run_name": "230607_M05164_0144_000000000-L3FLD",
            "date": "20250607",
            "sequencer": "Illumina_MiSeq",
            "run_manager": "EKC",
        },
        "samples": [
            {
                "sample_name": "fourU_WT_65c_rep1_tp1",
                "fq_dir": ".",  # not validated in consume_outputs
                "r1_file": "R1.fastq.gz",
                "r2_file": "R2.fastq.gz",
                "reaction_group": rg_label,
                "temperature": 65,
                "replicate": 1,
                "reaction_time": 20,
                "probe": "dms",
                "probe_concentration": 0.01585,
                "RT": "MRT",
                "treated": 1,
                "done_by": "EKC",
            }
        ],
    }


def test_sample_sheet_with_remote_fq_source_uses_csv_delimiter(tmp_path):
    sheet_path = tmp_path / "probing_samples.csv"
    fieldnames = [
        "sequencing_run_name", "sample_name", "fq_source", "fq_dir", "r1_file",
        "r2_file", "reaction_group", "temperature", "replicate", "reaction_time",
        "probe", "probe_concentration", "RT", "treated", "buffer", "construct",
        "done_by",
    ]
    with sheet_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(1, 15):
            sample_name = f"HIV_A27C_tp{index}_p"
            writer.writerow({
                "sequencing_run_name": "260815_VH01990_81_AAHNF3NM5",
                "sample_name": sample_name,
                "fq_source": "remote_hpc:quest",
                "fq_dir": "/projects/b1044/Sequencing/SHAPE-Seq/EKC/260815_VH01990_81_AAHNF3NM5/BCL_output",
                "r1_file": f"{sample_name}_S184_R1_001.fastq.gz",
                "r2_file": f"{sample_name}_S184_R2_001.fastq.gz",
                "reaction_group": "HIV_A27C_1",
                "temperature": 23,
                "replicate": 1,
                "reaction_time": index * 900,
                "probe": "DMS",
                "probe_concentration": 0.01564,
                "RT": "uMRT",
                "treated": 1,
                "buffer": "pH6.4_HIV",
                "construct": "HIV_A27C",
                "done_by": "EKC",
            })

    rows = CreateTask()._load_sheet_rows("samples", str(sheet_path))

    assert len(rows) == 14
    assert rows[0]["sample_name"] == "HIV_A27C_tp1_p"
    assert rows[0]["fq_source"] == "remote_hpc:quest"
    assert rows[0]["rt_protocol"] == "uMRT"


def test_create_task_inserts_core_entities(tmp_path):
    db_file = tmp_path / "test.sqlite"
    ctx, run_dir = make_ctx(tmp_path, db_file, label="TestLabel", output_dir=tmp_path / "out")

    task = CreateTask()
    inputs = minimal_create_inputs(rg_label="65_1")

    # Execute consume_outputs directly to avoid file validations in prepare()
    task.consume_outputs(ctx, inputs, {}, run_dir)

    # Assertions: constructs, buffers, seq run, samples
    cur = ctx.db.cursor()
    assert cur.execute("SELECT COUNT(*) FROM meta_constructs").fetchone()[0] == 1
    assert cur.execute("SELECT COUNT(*) FROM meta_buffers").fetchone()[0] == 1
    assert cur.execute("SELECT COUNT(*) FROM sequencing_runs").fetchone()[0] == 1
    assert cur.execute("SELECT COUNT(*) FROM sequencing_samples").fetchone()[0] == 1

    # reaction_groups row exists with correct label
    rg = cur.execute("SELECT rg_id, rg_label FROM probe_reaction_groups").fetchone()
    assert rg is not None
    assert rg[1] == "65_1"

    # probing_reactions linked to the group and sample
    row = cur.execute(
        """
        SELECT pr.rg_id, rg.rg_label, pr.s_id
        FROM probe_reactions pr
        JOIN probe_reaction_groups rg ON rg.rg_id = pr.rg_id
        """
    ).fetchone()
    assert row is not None
    assert row[1] == "65_1"


def test_reaction_group_label_reuse(tmp_path):
    db_file = tmp_path / "test.sqlite"
    ctx, run_dir = make_ctx(tmp_path, db_file, label="TestLabel", output_dir=tmp_path / "out")

    task = CreateTask()
    inputs = minimal_create_inputs(rg_label="65_1")

    # First insertion
    task.consume_outputs(ctx, inputs, {}, run_dir)
    cur = ctx.db.cursor()
    rg1 = cur.execute("SELECT rg_id FROM probe_reaction_groups WHERE rg_label=?", ("65_1",)).fetchone()[0]

    # Second insertion with same label should reuse rg_id
    task.consume_outputs(ctx, inputs, {}, run_dir)
    rg2 = cur.execute("SELECT rg_id FROM probe_reaction_groups WHERE rg_label=?", ("65_1",)).fetchone()[0]
    assert rg1 == rg2

    # There may be multiple probing_reactions now; ensure at least 2 after two runs
    count_rxn = cur.execute("SELECT COUNT(*) FROM probe_reactions").fetchone()[0]
    assert count_rxn >= 2

    # Cleanup
    ctx.db.close()


def test_derived_sample_inserts_with_parent(tmp_path):
    db_file = tmp_path / "test.sqlite"
    ctx, run_dir = make_ctx(tmp_path, db_file, label="TestLabel", output_dir=tmp_path / "out")

    # Seed a parent sequencing sample into the DB
    seqrun = {
        "run_name": "TEST_RUN",
        "date": "20250101",
        "sequencer": "Illumina_MiSeq",
        "run_manager": "EKC",
    }
    seqrun_id = db_api.upsert_sequencing_run(ctx.db, seqrun)
    samples = [
        {
            "sample_name": "parent_s1",
            "fq_dir": ".",
            "r1_file": "R1.fastq.gz",
            "r2_file": "R2.fastq.gz",
        }
    ]
    db_api.bulk_upsert_samples(ctx.db, seqrun_id, samples)

    task = CreateTask()
    inputs = {
        "derived_samples": [
            {
                "child_name": "parent_s1__subsample-n1000-s7",
                "parent_sample": "parent_s1",
                "kind": "subsample",
                "tool": "seqtk",
                "params": {"count": 1000, "seed": 7},
                "cmd_template": "seqtk sample -s {seed} {R1} {count} > {OUT_R1} && seqtk sample -s {seed} {R2} {count} > {OUT_R2}",
            }
        ]
    }

    # Execute consume_outputs for derived-only config
    task.consume_outputs(ctx, inputs, {}, run_dir)

    # Assert one derived_sample row exists and links to the parent
    cur = ctx.db.cursor()
    row = cur.execute(
        """
        SELECT parent_sample_id, child_name, kind, tool, cmd_template, params_json, cache_key
        FROM sequencing_derived_samples
        """
    ).fetchone()
    assert row is not None
    parent_sample_id = cur.execute(
        "SELECT id FROM sequencing_samples WHERE sample_name = ?",
        ("parent_s1",),
    ).fetchone()[0]
    assert row[0] == parent_sample_id
    assert row[1] == "parent_s1__subsample-n1000-s7"
    assert row[2] == "subsample"
    assert row[3] == "seqtk"
    assert "{R1}" in row[4] and "{OUT_R2}" in row[4]
    params = json.loads(row[5])
    assert params["count"] == 1000 and params["seed"] == 7
    assert isinstance(row[6], str) and len(row[6]) >= 40  # cache_key looks like a long hash

    ctx.db.close()


def test_derived_sample_without_parent_raises(tmp_path):
    db_file = tmp_path / "test.sqlite"
    ctx, run_dir = make_ctx(tmp_path, db_file, label="TestLabel", output_dir=tmp_path / "out")

    task = CreateTask()
    inputs = {
        "derived_samples": [
            {
                "child_name": "missing_parent__subsample-n10-s1",
                "parent_sample": "missing_parent",
                "kind": "subsample",
                "tool": "seqtk",
                "params": {"count": 10, "seed": 1},
                "cmd_template": "seqtk sample -s {seed} {R1} {count} > {OUT_R1} && seqtk sample -s {seed} {R2} {count} > {OUT_R2}",
            }
        ]
    }

    with pytest.raises(ValueError) as exc:
        task.consume_outputs(ctx, inputs, {}, run_dir)
    assert "Could not resolve parent sample" in str(exc.value)
    ctx.db.close()


SAMPLE_COLUMNS = [
    "sample_name", "fq_dir", "r1_file", "r2_file", "reaction_group", "temperature",
    "replicate", "reaction_time", "probe", "probe_concentration", "rt_protocol",
    "treated", "buffer", "construct", "done_by",
]


def _write_csv(path: Path, header, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _create_project(tmp_path: Path, fq_dir: str = "../../fastq") -> Path:
    """configs/create.yaml -> configs/sheets/*.csv; sheet paths relative to the sheet."""
    fastq = tmp_path / "fastq"
    fastq.mkdir()
    (fastq / "s1_R1.fastq.gz").write_text("")
    (fastq / "s1_R2.fastq.gz").write_text("")
    nt = tmp_path / "configs" / "nt_info" / "wt.csv"
    _write_csv(nt, ["site", "base", "base_region"], [[1, "a", 0]])
    sheets = tmp_path / "configs" / "sheets"
    _write_csv(sheets / "samples.csv", SAMPLE_COLUMNS, [[
        "s1", fq_dir, "s1_R1.fastq.gz", "s1_R2.fastq.gz", "rg1", 25, 1, 30, "dms",
        0.01, "MRT", 1, "buf", "wt", "EKC",
    ]])
    _write_csv(sheets / "constructs.csv",
               ["family", "name", "version", "sequence", "disp_name", "nt_info_csv"],
               [["fam", "WT", 1, "a", "wt", "../nt_info/wt.csv"]])
    config = tmp_path / "configs" / "create.yaml"
    config.write_text(
        "run:\n  label: csv-relative\n  output_dir: %s\n"
        "create:\n  samples: sheets/samples.csv\n  constructs: sheets/constructs.csv\n"
        % (tmp_path / "out")
    )
    return config


def test_sheet_fq_dir_and_nt_info_resolve_against_the_csv(tmp_path, monkeypatch):
    from nerd.utils.config import load_config

    config = _create_project(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # cwd must not matter

    inputs, _ = CreateTask().prepare(load_config(config))

    assert inputs["samples"][0]["fq_dir"] == str((tmp_path / "fastq").resolve())
    assert inputs["construct"][0]["nt_info"] == str(
        (tmp_path / "configs" / "nt_info" / "wt.csv").resolve()
    )


def test_missing_sheet_fq_dir_names_written_value_sheet_and_absolute_path(tmp_path):
    from nerd.utils.config import load_config

    config = _create_project(tmp_path, fq_dir="../fastq")  # one level short
    with pytest.raises(FileNotFoundError) as excinfo:
        CreateTask().prepare(load_config(config))
    message = str(excinfo.value)
    assert "'../fastq'" in message
    assert str((tmp_path / "configs" / "sheets" / "samples.csv").resolve()) in message
    assert str((tmp_path / "configs" / "fastq").resolve()) in message


def test_missing_sheet_file_names_config_and_absolute_path(tmp_path):
    from nerd.utils.config import load_config

    config = tmp_path / "create.yaml"
    config.write_text("run:\n  label: x\ncreate:\n  samples: to_import/absent.csv\n")
    with pytest.raises(FileNotFoundError) as excinfo:
        CreateTask().prepare(load_config(config))
    message = str(excinfo.value)
    assert "'to_import/absent.csv' in %s" % config.resolve() in message
    assert str((tmp_path / "to_import" / "absent.csv").resolve()) in message


def test_fractional_reaction_time_is_stored_as_real(tmp_path):
    ctx, run_dir = make_ctx(tmp_path, tmp_path / "test.sqlite")
    inputs = minimal_create_inputs()
    inputs["samples"][0]["reaction_time"] = "2.5"
    CreateTask().consume_outputs(ctx, inputs, {}, run_dir)
    stored = ctx.db.execute("SELECT reaction_time FROM probe_reactions").fetchone()[0]
    assert stored == 2.5
