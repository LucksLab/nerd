"""Sheetbuilder writes and checks paths by the one path rule (no fastapi needed)."""

from __future__ import annotations

import csv

from nerd.pipeline.tasks.create import CreateTask
from nerd.sheetbuilder.catalog import EntityCatalog
from nerd.sheetbuilder.export import CSV_ONLY, HYBRID, export
from nerd.sheetbuilder.model import Sheet
from nerd.sheetbuilder.validate import validate
from nerd.utils.config import load_config

CONSTRUCT = {
    "family": "fam", "name": "WT", "version": 1, "sequence": "acgu",
    "disp_name": "wt", "nt_rows": [{"site": 1, "base": "a", "base_region": "1"}],
}


def _catalog() -> EntityCatalog:
    catalog = EntityCatalog()
    catalog.stage("construct", dict(CONSTRUCT))
    return catalog


def test_csv_export_references_nt_info_relative_to_constructs_csv(tmp_path):
    export(Sheet(), _catalog(), str(tmp_path), "import", mode=CSV_ONLY)

    with (tmp_path / "configs" / "to_import" / "constructs.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert row["nt_info"] == "../nt_info/wt.csv"

    cfg = load_config(tmp_path / "configs" / "create_meta.yaml")
    inputs, _ = CreateTask().prepare(cfg)
    assert inputs["construct"][0]["nt_info"] == str(
        (tmp_path / "configs" / "nt_info" / "wt.csv").resolve()
    )


def test_hybrid_export_references_nt_info_relative_to_the_yaml(tmp_path):
    export(Sheet(), _catalog(), str(tmp_path), "import", mode=HYBRID)

    cfg = load_config(tmp_path / "configs" / "create_meta.yaml")
    assert cfg["create"]["constructs"][0]["nt_info"] == str(
        (tmp_path / "configs" / "nt_info" / "wt.csv").resolve()
    )


def test_validate_resolves_fq_dir_against_the_exported_sample_sheet(tmp_path):
    fastq = tmp_path / "fastq"
    fastq.mkdir()
    for name in ("a_R1.fq.gz", "a_R2.fq.gz"):
        (fastq / name).write_text("")
    good, bad = Sheet(), Sheet()
    common = {"sample_name": "a", "fq_source": "local", "r1_file": "a_R1.fq.gz", "r2_file": "a_R2.fq.gz"}
    # The sheet lands in configs/to_import/, two levels below the project root.
    good.add_row({**common, "fq_dir": "../../fastq"})
    bad.add_row({**common, "fq_dir": "../fastq"})

    def codes(sheet):
        return {issue["code"] for issue in validate(sheet, EntityCatalog(), str(tmp_path))["issues"]}

    assert "missing_fq_dir" not in codes(good)
    assert "missing_fq_dir" in codes(bad)
