"""nerd samples infer/check/tokens, create samples SHEET.csv, and config validate sheets."""

import csv
import json
from pathlib import Path

import pytest

from nerd.cli import app
from nerd.configuration import ConfigValidationError, resolve_config, validate_config
from nerd.samples import check_sheet, infer_sheet, sheet_run_config
from nerd.sheetbuilder.model import REQUIRED_COLUMNS, SAMPLE_COLUMNS
from nerd.sheetbuilder.pattern import TokenRegistry

UNDERSCORE = "[id]_[construct_family]_[construct_name]_[temp]_[replicate]_[tp_num]_[treated]"
DASH = "[id]-[construct_family]-[construct_name]-[temp]-[replicate]-[tp_num]-[treated]"

# Both naming styles of the demo FASTQs, plus one name neither pattern fits.
FASTQ_STEMS = [
    "001_fourU_WT_18c_a_1_p_S97_R%d_001",
    "002_fourU_WT_18c_a_2_p_S98_R%d_001",
    "003_fourU_WT_18c_a_3_p_S99_R%d_001",
    "066-fourU-WT-15c-a-6-p_S66_L001_R%d_001",
    "067-fourU-WT-15c-a-1-p_S67_L001_R%d_001",
    "050_fourU_WT18c_a_6_m_S50_R%d_001",
]

CREATE_HEADER = (
    "sample_name,fq_source,fq_dir,r1_file,r2_file,reaction_group,temperature,replicate,"
    "reaction_time,probe,probe_concentration,rt_protocol,treated,buffer,construct,done_by\n"
)


def _fastqs(directory: Path, stems=FASTQ_STEMS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        for read in (1, 2):
            (directory / ("%s.fastq.gz" % (stem % read))).write_bytes(b"")
    return directory


def _rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _project(root: Path) -> Path:
    """A new project (with its empty inputs store), owned by whoever runs the tests."""
    from nerd.settings.services import project_new

    project_new(root, name="t6")
    return root


META = (
    "run:\n  label: meta\ncreate:\n"
    "  constructs:\n    - {family: f, name: WT, version: 1, sequence: ACGU, disp_name: wt}\n"
    "  buffers:\n    - {name: bis, pH: 6.5, composition: x, disp_name: buf}\n"
    "  sequencing_runs:\n    - {run_name: r1, date: '240101', sequencer: MiSeq, run_manager: EKC}\n"
)


def _import_meta(cli_runner, root: Path) -> None:
    """Import one construct (wt), buffer (buf) and sequencing run (r1) into the project."""
    meta = root / "meta.yaml"
    meta.write_text(META)
    result = cli_runner.invoke(app, ["create", "samples", str(meta)])
    assert result.exit_code == 0, result.output


def _inputs(root: Path, sql: str):
    from nerd.store.connect import open_store

    conn = open_store(root / ".nerd" / "inputs.sqlite", "inputs", read_only=True)
    try:
        return [tuple(row) for row in conn.execute(sql)]
    finally:
        conn.close()


# ---------------------------------------------------------------- infer

def test_infer_mixed_styles_first_pattern_wins_and_fq_dir_is_relative(tmp_path):
    fastq = _fastqs(tmp_path / "data" / "fastq")
    out = tmp_path / "configs" / "samples.csv"

    report = infer_sheet(str(fastq), out, [UNDERSCORE, DASH], sets=[("probe", "dms")])

    assert report["rows"] == 6 and report["matched"] == 5 and report["unmatched"] == 1
    assert [p["matched"] for p in report["patterns"]] == [3, 2]
    assert report["unmatched_names"] == ["050_fourU_WT18c_a_6_m"]
    assert report["fq_dir"] == "../data/fastq"
    rows = _rows(out)
    assert list(rows[0]) == SAMPLE_COLUMNS
    by_name = {r["sample_name"]: r for r in rows}
    assert by_name["066-fourU-WT-15c-a-6-p"]["temperature"] == "15"
    assert by_name["066-fourU-WT-15c-a-6-p"]["construct"] == "fourU_WT"
    assert by_name["001_fourU_WT_18c_a_1_p"]["treated"] == "1"
    assert all(r["probe"] == "dms" for r in rows)
    assert all(r["fq_source"] == "local" for r in rows)
    # fq_dir resolves against the sheet, as create resolves it.
    assert all((out.parent / r["fq_dir"] / r["r1_file"]).is_file() for r in rows)
    # No ladder: groups get labels, but reaction_time stays empty.
    assert by_name["001_fourU_WT_18c_a_1_p"]["reaction_group"]
    assert by_name["001_fourU_WT_18c_a_1_p"]["reaction_time"] == ""


def test_infer_ladder_maps_tp_num_to_reaction_time(tmp_path):
    fastq = _fastqs(tmp_path / "fastq")
    out = tmp_path / "samples.csv"

    report = infer_sheet(str(fastq), out, [UNDERSCORE, DASH], ladder="0,30,1min,120,240,480")

    by_name = {r["sample_name"]: r for r in _rows(out)}
    assert by_name["001_fourU_WT_18c_a_1_p"]["reaction_time"] == "0"
    assert by_name["002_fourU_WT_18c_a_2_p"]["reaction_time"] == "30"
    assert by_name["003_fourU_WT_18c_a_3_p"]["reaction_time"] == "60"
    assert by_name["066-fourU-WT-15c-a-6-p"]["reaction_time"] == "480"
    assert report["reaction_times_written"] == 5
    assert report["fq_dir"] == "fastq"


def test_infer_ladder_shorter_than_timepoints_is_reported(tmp_path):
    fastq = _fastqs(tmp_path / "fastq")
    report = infer_sheet(str(fastq), tmp_path / "s.csv", [UNDERSCORE, DASH], ladder="0,30")
    assert report["timepoints_out_of_range"] == 2  # tp 3 and tp 6


def test_infer_cli_json_and_exit_codes(cli_runner, tmp_path):
    fastq = _fastqs(tmp_path / "fastq")
    out = tmp_path / "s.csv"
    args = ["samples", "infer", str(fastq), "-o", str(out), "--pattern", UNDERSCORE,
            "--pattern", DASH, "--set", "rt=MRT", "--json"]

    result = cli_runner.invoke(app, args)
    assert result.exit_code == 3, result.output  # one unmatched name -> warnings
    payload = json.loads(result.stdout)
    assert payload["matched"] == 5 and payload["unmatched"] == 1
    assert all(r["RT"] == "MRT" for r in _rows(out))

    again = cli_runner.invoke(app, args)
    assert again.exit_code == 2 and "--force" in again.output

    clean = _fastqs(tmp_path / "clean", FASTQ_STEMS[:3])
    ok = cli_runner.invoke(app, ["samples", "infer", str(clean), "-o", str(tmp_path / "c.csv"),
                                 "-P", UNDERSCORE])
    assert ok.exit_code == 0, ok.output
    assert "matched: 3   unmatched: 0" in ok.output


@pytest.mark.parametrize("args, message", [
    (["--pattern", "[nope]_[id]"], "Unknown token"),
    (["--pattern", UNDERSCORE, "--set", "colour=red"], "unknown column"),
    (["--pattern", UNDERSCORE, "--source", "ftp"], "Unknown FASTQ source"),
    ([], "--pattern"),
])
def test_infer_usage_errors_exit_2(cli_runner, tmp_path, args, message):
    fastq = _fastqs(tmp_path / "fastq")
    result = cli_runner.invoke(app, ["samples", "infer", str(fastq), "-o", str(tmp_path / "s.csv"), *args])
    assert result.exit_code == 2, result.output
    assert message in result.output


def test_infer_missing_directory_fails(cli_runner, tmp_path):
    result = cli_runner.invoke(app, ["samples", "infer", str(tmp_path / "none"), "-o",
                                     str(tmp_path / "s.csv"), "-P", UNDERSCORE])
    assert result.exit_code == 1
    assert "Not a directory" in result.output


def test_tokens_lists_vocabulary(cli_runner):
    result = cli_runner.invoke(app, ["samples", "tokens", "--json"])
    assert result.exit_code == 0
    tokens = {entry["name"]: entry for entry in json.loads(result.stdout)}
    assert tokens["temp"]["column"] == "temperature"
    assert tokens["tp_num"]["column"] is None
    assert "Timepoint INDEX" in tokens["tp_num"]["description"]


def test_token_registry_save_requires_a_path(tmp_path):
    registry = TokenRegistry.load()
    with pytest.raises(TypeError):
        registry.save()  # type: ignore[call-arg]
    target = tmp_path / "tokens.yaml"
    registry.save(target)
    assert set(TokenRegistry.load(target).all()) == set(registry.all())


def test_fq_source_is_not_required():
    assert "fq_source" not in REQUIRED_COLUMNS
    assert len(REQUIRED_COLUMNS) == 15


# ---------------------------------------------------------------- check

def _sheet(path: Path, rows, header=CREATE_HEADER) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "".join(row + "\n" for row in rows), encoding="utf-8")
    return path


def _good_rows(fq_dir="fastq"):
    return [
        "s1,,%s,a_R1.fq.gz,a_R2.fq.gz,rg1,25,1,30,dms,0.01,MRT,1,buf,wt,EKC" % fq_dir,
        "s2,local,%s,b_R1.fq.gz,b_R2.fq.gz,rg1,25,1,60,dms,0.01,MRT,1,buf,wt,EKC" % fq_dir,
    ]


def _fq_files(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("a_R1.fq.gz", "a_R2.fq.gz", "b_R1.fq.gz", "b_R2.fq.gz"):
        (directory / name).write_bytes(b"")


def _entities(tmp_path: Path):
    constructs = tmp_path / "constructs.csv"
    constructs.write_text("family,name,version,sequence,disp_name\nf,WT,1,ACGU,wt\n")
    buffers = tmp_path / "buffers.csv"
    buffers.write_text("name,pH,composition,disp_name\nbis,6.5,x,buf\n")
    return constructs, buffers


def test_check_clean_sheet_exits_0(cli_runner, tmp_path):
    sheet = _sheet(tmp_path / "sheets" / "s.csv", _good_rows("../fastq"))
    _fq_files(tmp_path / "fastq")
    constructs, buffers = _entities(tmp_path)

    result = cli_runner.invoke(app, ["samples", "check", str(sheet), "--constructs", str(constructs),
                                     "--buffers", str(buffers)])
    assert result.exit_code == 0, result.output
    assert "0 error(s), 0 warning(s)" in result.output


def test_check_without_catalog_warns_exit_3(cli_runner, tmp_path):
    sheet = _sheet(tmp_path / "s.csv", _good_rows())
    _fq_files(tmp_path / "fastq")
    result = cli_runner.invoke(app, ["samples", "check", str(sheet), "--json"])
    assert result.exit_code == 3, result.output
    payload = json.loads(result.stdout)
    assert payload["by_code"] == {"references_unchecked": 1}
    assert payload["references_checked"] is False


def test_check_reports_every_issue(cli_runner, tmp_path):
    rows = _good_rows() + [
        "s1,,fastq,c_R1.fq.gz,c_R2.fq.gz,rg1,warm,1,30,dms,0.01,MRT,1,nobuf,wt,EKC",
        "s4,,elsewhere,a_R1.fq.gz,a_R2.fq.gz,rg1,25,1,30,dms,0.01,MRT,1,buf,mutant,",
    ]
    sheet = _sheet(tmp_path / "s.csv", rows)
    _fq_files(tmp_path / "fastq")
    constructs, buffers = _entities(tmp_path)

    result = cli_runner.invoke(app, ["samples", "check", str(sheet), "--constructs", str(constructs),
                                     "--buffers", str(buffers), "--json"])
    assert result.exit_code == 1, result.output
    by_code = json.loads(result.stdout)["by_code"]
    assert by_code == {
        "duplicate_sample_name": 1, "not_numeric": 1, "missing_fastq": 2,
        "missing_fq_dir": 1, "unresolved_entity": 2, "missing_required": 1,
    }
    human = cli_runner.invoke(app, ["samples", "check", str(sheet), "--constructs", str(constructs),
                                    "--buffers", str(buffers)])
    assert "line 4, sample_name: Duplicate sample_name 's1'" in human.output
    assert "No construct named 'mutant'" in human.output


def test_check_uses_the_project_inputs_store(tmp_path, monkeypatch, cli_runner):
    root = _project(tmp_path / "proj")
    monkeypatch.chdir(root)
    _import_meta(cli_runner, root)
    sheet = _sheet(root / "s.csv", _good_rows())
    _fq_files(root / "fastq")

    result = cli_runner.invoke(app, ["samples", "check", str(sheet)])
    assert result.exit_code == 0, result.output
    assert "references: checked against experiment %s (inputs store and lab)" % root.resolve() in result.output

    # A construct the inputs store does not hold is an error.
    bad = _sheet(root / "bad.csv", [_good_rows()[0].replace(",wt,", ",mutant,")])
    result = cli_runner.invoke(app, ["samples", "check", str(bad)])
    assert result.exit_code == 1, result.output
    assert "No construct named 'mutant'" in result.output


def test_check_reads_tsv_aliases_and_bom(tmp_path):
    header = "﻿sample_name\tfastq_dir\tr1\tr2\trxn_group\ttemperature\treplicate\treaction_time\t" \
             "probe\tprobe_conc\tRT\ttreated\tbuffer\tconstruct\tdone_by\tnotes\n"
    rows = ["s1\tfastq\ta_R1.fq.gz\ta_R2.fq.gz\trg\t25\t1\t30\tdms\t0.01\tMRT\t1\tbuf\twt\tEKC\thi"]
    sheet = _sheet(tmp_path / "s.tsv", rows, header=header)
    _fq_files(tmp_path / "fastq")
    report = check_sheet(sheet)
    assert report["error_count"] == 0
    assert report["by_code"] == {"references_unchecked": 1, "unknown_column": 1}


def test_validate_keeps_web_ui_base_without_sheet_path(tmp_path):
    """Without sheet_path, fq_dir still resolves against configs/to_import/."""
    from nerd.sheetbuilder.catalog import EntityCatalog
    from nerd.sheetbuilder.model import Sheet
    from nerd.sheetbuilder.validate import validate

    _fq_files(tmp_path / "configs" / "fastq")
    sheet = Sheet()
    sheet.add_row({"sample_name": "s1", "fq_source": "local", "fq_dir": "../fastq",
                   "r1_file": "a_R1.fq.gz", "r2_file": "a_R2.fq.gz"})
    report = validate(sheet, EntityCatalog(), project_dir=str(tmp_path), reference_severity=None)
    assert "missing_fq_dir" not in report["by_code"]
    assert "missing_fastq" not in report["by_code"]


# ---------------------------------------------------------------- create samples SHEET.csv

def test_sheet_run_config_defaults_label_to_stem(tmp_path):
    sheet = _sheet(tmp_path / "plate_7.csv", _good_rows())
    cfg = sheet_run_config(sheet)
    assert cfg["run"]["label"] == "plate_7"
    assert cfg["create"]["samples"] == str(sheet.resolve())
    assert cfg.source_path == sheet.resolve()
    assert cfg.hash_data == {"run": {"label": "plate_7"}, "create": {"samples": "plate_7.csv"}}
    assert sheet_run_config(sheet, "custom")["run"]["label"] == "custom"


def test_a_dry_run_that_finds_errors_exits_1(cli_runner, tmp_path, monkeypatch):
    # No constructs, buffers or sequencing runs imported yet: the plan has errors.
    root = _project(tmp_path / "proj")
    monkeypatch.chdir(root)
    header = "sequencing_run_name," + CREATE_HEADER
    sheet = _sheet(root / "sheets" / "plate_7.csv", ["r1," + r for r in _good_rows("../fastq")], header)
    _fq_files(root / "fastq")

    dry = cli_runner.invoke(app, ["create", "samples", str(sheet), "--dry-run"])
    assert dry.exit_code == 1, dry.output
    assert "create (dry run): nothing was written" in dry.output
    assert "ERROR  " in dry.output
    as_json = cli_runner.invoke(app, ["create", "samples", str(sheet), "--dry-run", "--json"])
    assert as_json.exit_code == 1
    payload = json.loads(as_json.stdout)
    assert payload["status"] == "dry_run"
    assert any(issue["severity"] == "error" for issue in payload["plan"]["inputs"]["issues"])
    assert _inputs(root, "SELECT COUNT(*) FROM samples") == [(0,)]


def test_create_samples_accepts_a_csv(cli_runner, tmp_path, monkeypatch):
    root = _project(tmp_path / "proj")
    monkeypatch.chdir(root)
    _import_meta(cli_runner, root)
    header = "sequencing_run_name," + CREATE_HEADER
    sheet = _sheet(root / "sheets" / "plate_7.csv", ["r1," + r for r in _good_rows("../fastq")], header)
    _fq_files(root / "fastq")

    dry = cli_runner.invoke(app, ["create", "samples", str(sheet), "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "create (dry run): nothing was written" in dry.output
    assert _inputs(root, "SELECT COUNT(*) FROM samples") == [(0,)]

    result = cli_runner.invoke(app, ["create", "samples", str(sheet), "--json"])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["workflow"] == "create" and summary["status"] == "completed"
    assert summary["task_id"].startswith("tsk_")

    # fq_dir resolves against the sheet and is kept relative to the project root.
    assert set(_inputs(root, "SELECT fq_dir FROM samples")) == {("experiment:fastq",)}
    labels = {row[0] for row in _inputs(root, "SELECT label FROM core_tasks")}
    assert {"meta", "plate_7"} <= labels

    labelled = cli_runner.invoke(app, ["create", "samples", str(sheet), "--label", "again"])
    assert labelled.exit_code == 0, labelled.output
    assert _inputs(root, "SELECT COUNT(*) FROM samples") == [(2,)]  # nothing imported twice


@pytest.mark.parametrize("args, message", [
    (["run", "mut_count", "{sheet}"], "s.csv is a sample sheet; `nerd run` takes a step config."),
    (["create", "samples", "{sheet}", "--detach"], "No such option: --detach"),
    (["create", "samples", "{yaml}", "--label", "x"], "--label is only used"),
])
def test_run_sheet_usage_errors(cli_runner, tmp_path, args, message):
    sheet = _sheet(tmp_path / "s.csv", _good_rows())
    yaml_path = tmp_path / "c.yaml"
    yaml_path.write_text("run:\n  label: x\ncreate:\n  samples: s.csv\n")
    argv = [a.format(sheet=sheet, yaml=yaml_path) for a in args]
    result = cli_runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
    assert message in result.output


# ---------------------------------------------------------------- config validate

def test_config_validate_catches_a_bad_row(cli_runner, tmp_path):
    rows = _good_rows()
    rows[1] = rows[1].replace(",25,", ",warm,")
    _sheet(tmp_path / "s.csv", rows)
    _fq_files(tmp_path / "fastq")
    config = tmp_path / "c.yaml"
    config.write_text("run:\n  label: x\n  output_dir: out\ncreate:\n  samples: s.csv\n")

    result = cli_runner.invoke(app, ["config", "validate", str(config)])
    assert result.exit_code == 1, result.output
    assert ("create inputs have 1 error(s): samples row 3 temperature_c: temperature 'warm' is not a number."
            in result.output)
    assert "hint: Run `nerd create samples c.yaml --dry-run` to see every issue" in result.output

    cfg, _ = resolve_config(config)
    with pytest.raises(ConfigValidationError, match="is not a number"):
        validate_config(cfg)


def test_config_validate_missing_fastq_and_bad_entity_sheet(tmp_path):
    _sheet(tmp_path / "s.csv", _good_rows())
    (tmp_path / "constructs.csv").write_text("family,name,disp_name\nf,WT,wt\n")
    config = tmp_path / "c.yaml"
    config.write_text("run:\n  label: x\n  output_dir: out\ncreate:\n"
                      "  samples: s.csv\n  constructs: constructs.csv\n")
    cfg, _ = resolve_config(config)
    with pytest.raises(ConfigValidationError) as info:
        validate_config(cfg)
    message = str(info.value)
    assert "construct WT has no sequence" in message
    assert "fq_dir" in message and "does not exist" in message


def test_config_validate_unknown_references_do_not_fail(tmp_path):
    _sheet(tmp_path / "s.csv", _good_rows())
    _fq_files(tmp_path / "fastq")
    config = tmp_path / "c.yaml"
    config.write_text("run:\n  label: x\n  output_dir: out\ncreate:\n  samples: s.csv\n")
    cfg, _ = resolve_config(config)
    assert validate_config(cfg) == "create"
