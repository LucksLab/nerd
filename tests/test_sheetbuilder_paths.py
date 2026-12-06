"""Sheetbuilder writes and checks paths by the one path rule (no fastapi needed)."""

from __future__ import annotations

import csv

import pytest

from nerd.inputs import create_inputs, read_create_config
from nerd.sheetbuilder.catalog import EntityCatalog
from nerd.sheetbuilder.export import CSV_ONLY, HYBRID, export
from nerd.sheetbuilder.model import Sheet
from nerd.sheetbuilder.validate import validate
from nerd.store.connect import open_store
from nerd.utils.config import load_config

#: Regions unlike the default ones, so a stored row shows its nt_info was read.
NT_ROWS = [{"site": i, "base": b, "base_region": "1"} for i, b in enumerate("ACGU", start=1)]
CONSTRUCT = {"family": "fam", "name": "WT", "version": 1, "sequence": "aCGu", "disp_name": "wt", "nt_rows": NT_ROWS}


def _catalog() -> EntityCatalog:
    catalog = EntityCatalog()
    catalog.stage("construct", dict(CONSTRUCT))
    return catalog


def _imported_nucleotides(project, config):
    """Import ``config`` into a fresh inputs store and return its stored nucleotides."""
    store = project / ".nerd" / "inputs.sqlite"
    report = create_inputs(store, read_create_config(config), owner="ekc", project_uuid="prj_" + "0" * 32,
                           lab=None, project_root=project)
    assert report.ok, [issue.line() for issue in report.errors]
    conn = open_store(store, "inputs", read_only=True)
    try:
        return [tuple(row) for row in conn.execute("SELECT site, base, base_region FROM nucleotides ORDER BY site")]
    finally:
        conn.close()


def test_csv_export_references_nt_info_relative_to_constructs_csv(tmp_path):
    export(Sheet(), _catalog(), str(tmp_path), "import", mode=CSV_ONLY)

    with (tmp_path / "configs" / "to_import" / "constructs.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert row["nt_info"] == "../nt_info/wt.csv"
    # The import resolves it against constructs.csv and reads the regions written there.
    assert _imported_nucleotides(tmp_path, tmp_path / "configs" / "create_meta.yaml") == [
        (1, "A", "1"), (2, "C", "1"), (3, "G", "1"), (4, "U", "1")]


def test_hybrid_export_references_nt_info_relative_to_the_yaml(tmp_path):
    export(Sheet(), _catalog(), str(tmp_path), "import", mode=HYBRID)

    cfg = load_config(tmp_path / "configs" / "create_meta.yaml")
    assert cfg["create"]["constructs"][0]["nt_info"] == str((tmp_path / "configs" / "nt_info" / "wt.csv").resolve())
    assert [r[2] for r in _imported_nucleotides(tmp_path, tmp_path / "configs" / "create_meta.yaml")] == ["1"] * 4


@pytest.mark.parametrize("mode", [CSV_ONLY, HYBRID])
def test_export_lists_the_configs_to_import_in_order(tmp_path, mode):
    result = export(Sheet(), _catalog(), str(tmp_path), "import", mode=mode)
    configs = tmp_path / "configs"
    assert result["configs"] == [str(configs / "create_meta.yaml"), str(configs / "create_probing_samples.yaml")]
    assert result["commands"][0].endswith("create samples %s" % (configs / "create_meta.yaml"))
    # Written relative to the YAML, so it resolves to the sheet beside it.
    assert load_config(configs / "create_probing_samples.yaml")["create"] == {
        "samples": str((configs / "to_import" / "probing_samples.csv").resolve())}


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
