"""CSV exports from the stores: 0.2's columns first, under the default selection or a filter."""

import csv
import io

import pytest

from nerd.exporting import MUT_COUNT_COLUMNS as OLD_MUT_COUNT_COLUMNS
from nerd.exporting import PROBE_TIMECOURSE_COLUMNS as OLD_TIMECOURSE_COLUMNS
from nerd.read import export as ex
from nerd.read import open_project_reader
from nerd.read.select import ReadError

from tests.read_helpers import FIT_SITES, demo_project


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return demo_project(tmp_path_factory)


@pytest.fixture(scope="module")
def reader(demo):
    conn = open_project_reader(demo.root)
    yield conn
    conn.close()


def test_the_0_2_columns_come_first():
    assert ex.MUT_COUNT_COLUMNS[:len(OLD_MUT_COUNT_COLUMNS)] == list(OLD_MUT_COUNT_COLUMNS)
    assert ex.TIMECOURSE_COLUMNS[:len(OLD_TIMECOURSE_COLUMNS)] == list(OLD_TIMECOURSE_COLUMNS)
    assert ex.MUT_COUNT_COLUMNS[len(OLD_MUT_COUNT_COLUMNS):] == ["owner", "version", "result_id"]
    assert ex.TIMECOURSE_COLUMNS[len(OLD_TIMECOURSE_COLUMNS):] == ["rg_label", "owner", "version", "result_id"]


def test_mut_count_export(reader, demo):
    first = sorted(demo.samples)[0]
    rows = ex.mut_count_rows(reader, samples=[first])
    assert len(rows) == 80 and {r["sample"] for r in rows} == {first}
    assert list(rows[0]) == ex.MUT_COUNT_COLUMNS and rows[0]["owner"] == "ppl_ekc"
    group = ex.mut_count_rows(reader, groups=["37_4"])
    assert len(group) == 7 * 80 and {r["owner"] for r in group} == {"ppl_smf"}
    assert {r["owner"] for r in ex.mut_count_rows(reader, groups=["37_4"], owner="ekc")} == {"ppl_ekc"}
    assert len(ex.mut_count_rows(reader, all_samples=True)) == 78 * 80
    every = ex.mut_count_rows(reader, groups=["25_4"], include_all_versions=True)
    assert {r["version"] for r in every} == {1, 2} and len(every) == 2 * 7 * 80


def test_timecourse_export(reader, demo):
    rows = ex.timecourse_rows(reader, all_groups=True)
    assert len(rows) == 3 * len(FIT_SITES) and list(rows[0]) == ex.TIMECOURSE_COLUMNS
    assert {r["rg_label"]: r["owner"] for r in rows} == {"25_4": "ppl_ekc", "37_4": "ppl_smf", "45_3": "ppl_ekc"}
    row = rows[0]
    assert row["kobs"] > 0 and row["kdeg"] > 0 and row["kappa"] == pytest.approx(row["kobs"] / row["kdeg"])
    assert row["best_round"] == "constrained" and row["temp"] == 25.0
    one = ex.timecourse_rows(reader, groups=[demo.groups["25_4"]], version=1)
    assert {r["result_id"] for r in one} == {demo.results["ekc_tc_25_4"]}
    assert ex.probe_timecourse_rows is ex.timecourse_rows


def test_tempgrad_and_nmr_exports(reader, demo):
    fits = ex.tempgrad_rows(reader, all_series=True)
    assert len(fits) == 6 and list(fits[0]) == ex.TEMPGRAD_COLUMNS
    assert all(r["fit_kind"] == "arrhenius" and r["ea_kcal_per_mol"] > 0 for r in fits)
    key = fits[0]["series_key"]
    assert len(ex.tempgrad_rows(reader, series=[key])) == 6
    nmr = ex.nmr_rows(reader, all_reactions=True)
    assert [(r["temperature_c"], r["owner"]) for r in nmr] == [(25.0, "ppl_ekc"), (30.0, "ppl_ekc"),
                                                               (37.0, "ppl_smf")]
    assert list(nmr[0]) == ex.NMR_COLUMNS and nmr[0]["k_units"] == "1/s"
    assert len(ex.nmr_rows(reader, reactions=["dms_schwalbe_37C_rep1"], include_all_versions=True)) == 2


def test_a_task_selects_its_results(reader, demo):
    # The task's only result is pending: not usable, and with no values even when every status counts.
    for statuses in ({}, {"statuses": None}):
        with pytest.raises(ReadError, match="No mut_count results for .*task %s" % demo.results["abc_task"]):
            ex.mut_count_rows(reader, task_id=demo.results["abc_task"], **statuses)
    with pytest.raises(ReadError, match="task ID or a Selection"):
        ex.mut_count_rows(reader, task_id="tsk_x", selection=ex.Selection.of(owner="ekc"))


def test_selectors_are_exclusive_and_checked(reader):
    with pytest.raises(ReadError, match="exactly one selector"):
        ex.mut_count_rows(reader)
    with pytest.raises(ReadError, match="exactly one selector"):
        ex.timecourse_rows(reader, groups=["25_4"], all_groups=True)
    with pytest.raises(ReadError, match="not both"):
        ex.mut_count_rows(reader, samples=["a"], groups=["25_4"])
    with pytest.raises(ReadError, match="No mut_count results .*: nope"):
        ex.mut_count_rows(reader, samples=["nope"])
    with pytest.raises(ReadError, match="No timecourse results .*: 10_1"):
        ex.timecourse_rows(reader, groups=["10_1"])
    with pytest.raises(ReadError, match="Unknown export"):
        ex.export_csv(reader, "fmod")


def test_csv_files_and_stdout(reader, tmp_path):
    path, count = ex.export_csv(reader, "probe_timecourse", tmp_path / "out" / "tc.csv", all_groups=True)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert count == len(rows) == 48 and list(rows[0]) == ex.TIMECOURSE_COLUMNS
    out = io.StringIO()
    assert ex.export_csv(reader, "nmr_kinetic_fit", stdout=out, all_reactions=True) == (None, 3)
    assert out.getvalue().splitlines()[0] == ",".join(ex.NMR_COLUMNS)
