"""CSV exports from the stores: 0.2's columns first, under the default selection or a filter."""

import csv
import io

import pytest

from nerd.read import export as ex
from nerd.read import open_project_reader
from nerd.read.select import ReadError

from tests.helpers_read import CONSTRAINED, FREE, GLOBAL, GROUP, RoundResult, fit_project, record_rounds, site_fit
from tests.read_helpers import FIT_SITES, demo_project

#: 0.2's ``nerd export mut_count|probe_timecourse`` columns, in order: a 0.2
#: script reading these CSVs by position keeps working.
OLD_MUT_COUNT_COLUMNS = ["sample", "site", "base", "valtype", "mutation_rate", "read_depth"]
OLD_TIMECOURSE_COLUMNS = [
    "site", "base", "construct", "temp", "rep", "buffer", "kappa", "kappa_err", "kobs", "kobs_err",
    "kdeg", "kdeg_err", "r2", "chisq", "best_fit_kind", "best_round", "reached_constrained", "round_note",
]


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
    path, count = ex.export_csv(reader, "timecourse", tmp_path / "out" / "tc.csv", all_groups=True)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert count == len(rows) == 48 and list(rows[0]) == ex.TIMECOURSE_COLUMNS
    out = io.StringIO()
    assert ex.export_csv(reader, "nmr_kinetic_fit", stdout=out, all_reactions=True) == (None, 3)
    assert out.getvalue().splitlines()[0] == ",".join(ex.NMR_COLUMNS)


@pytest.fixture
def fitted(tmp_path):
    """The small fit project with one result: site 1 constrained, with every error a fit stores."""
    project = fit_project(tmp_path)
    project["fit"] = record_rounds(project["root"], [
        RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=0.1),)),
        RoundResult(GLOBAL, "completed", global_params={"kdeg": 0.2, "kdeg_err": 0.05}),
        RoundResult(CONSTRAINED, "completed", per_nt=(site_fit(
            1, kobs=0.4, kobs_err=0.04, kappa=2.0, kappa_err=0.16, diagnostics={"r2": 0.98, "chisq": 0.03}),)),
    ]).result_id
    return project


def test_timecourse_export_maps_each_column(fitted):
    conn = open_project_reader(fitted["root"])
    try:
        (row,) = ex.timecourse_rows(conn, groups=[GROUP])
    finally:
        conn.close()
    assert list(row) == ex.TIMECOURSE_COLUMNS
    assert row == {
        "site": 1, "base": "A", "construct": "tiny", "temp": 25.0, "rep": 1, "buffer": "pH6.5_A",
        "kappa": pytest.approx(2.0), "kappa_err": pytest.approx(0.16), "kobs": pytest.approx(0.4),
        "kobs_err": pytest.approx(0.04), "kdeg": pytest.approx(0.2), "kdeg_err": pytest.approx(0.05),
        "r2": pytest.approx(0.98), "chisq": pytest.approx(0.03), "best_fit_kind": CONSTRAINED,
        "best_round": "constrained", "reached_constrained": 1, "round_note": None, "rg_label": GROUP,
        "owner": "ppl_ekc", "version": 1, "result_id": fitted["fit"],
    }


def test_export_cli_writes_csv_to_a_file_or_stdout(fitted, cli_runner, tmp_path):
    from nerd.cli import app

    out = tmp_path / "out" / "tc.csv"
    result = cli_runner.invoke(app, ["--experiment", str(fitted["root"]), "export", "timecourse", GROUP, "-o", str(out)])
    assert result.exit_code == 0, result.output
    with out.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames == ex.TIMECOURSE_COLUMNS
    assert [(r["site"], r["kobs"], r["result_id"]) for r in rows] == [("1", "0.4", fitted["fit"])]
    stdout = cli_runner.invoke(app, ["--experiment", str(fitted["root"]), "export", "mut_count", "time-30"])
    assert stdout.exit_code == 0, stdout.output
    lines = stdout.output.splitlines()
    assert lines[0] == ",".join(ex.MUT_COUNT_COLUMNS) and len(lines) == 1 + 12
    assert lines[1].startswith("time-30,1,A,modrate,")


@pytest.mark.parametrize("argv, names", [
    (["timecourse"], "reaction group labels"),
    (["timecourse", "70_3", "--all"], "reaction group labels"),
    (["mut_count", "time-30", "--group", "g"], "sample names, --group"),
])
def test_export_cli_needs_exactly_one_selector(fitted, cli_runner, argv, names):
    from nerd.cli import app

    result = cli_runner.invoke(app, ["--experiment", str(fitted["root"]), "export", *argv])
    assert result.exit_code == 2
    assert "Choose exactly one of %s, --all or --task-id." % names in result.stderr


def test_export_to_a_closed_pipe_is_quiet(fitted, cli_runner, monkeypatch):
    """`nerd export ... | head` stops reading early: no "Export failed", no traceback."""
    import nerd.read
    from nerd.cli import app

    def closed(*args, **kwargs):
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(nerd.read, "export_csv", closed)
    result = cli_runner.invoke(app, ["--experiment", str(fitted["root"]), "export", "mut_count", "--all"])
    assert result.exit_code == 0, result.output
    assert "Export failed" not in result.output and result.exception is None
