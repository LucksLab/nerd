"""The status matrix: reaction groups and NMR reactions by step, from everyone's results."""

import json
import sqlite3

import pytest
from rich.console import Console

from nerd.read import open_project_reader, render_status, status_matrix
from nerd.read.status import DONE, NOT_APPLICABLE, NOT_RUN, RUNNING
from nerd.steps.stores import Workspace

from tests.read_helpers import _count, _group_samples, copy_project, demo_project


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return demo_project(tmp_path_factory)


@pytest.fixture(scope="module")
def matrix(demo):
    with open_project_reader(demo.root) as reader:
        return status_matrix(reader)


def _rows(matrix):
    return {row.label: row for row in matrix.groups}


def test_every_group_and_nmr_reaction_has_a_row(matrix):
    labels = [row.label for row in matrix.groups]
    assert labels == ["10_1", "15_1", "18_1", "20_1", "25_4", "37_4", "45_3", "52_1", "70_3", "75_3", "80_3"]
    assert len(matrix.nmr) == 11 and matrix.owners == ["ppl_abc", "ppl_ekc", "ppl_smf"]
    json.dumps(matrix.to_dict())  # plain data


def test_cells_say_what_was_done_and_by_whom(matrix, demo):
    rows = _rows(matrix)
    counts = rows["37_4"].cells["mut_count"]
    assert (counts.state, counts.n_done, counts.n_subjects) == (DONE, 7, 7)
    assert counts.owners == ["ppl_ekc", "ppl_smf"] and counts.latest_owners == ["ppl_smf"]
    assert counts.versions == {"ppl_ekc": 1, "ppl_smf": 1} and counts.n_results == 14 and counts.qc == "pass"

    fit = rows["25_4"].cells["timecourse"]
    assert (fit.state, fit.symbol, fit.n_results, fit.versions) == (DONE, "✓C", 2, {"ppl_ekc": 2})
    assert fit.latest["result_id"] == demo.results["ekc_tc_25_4_v2"]
    assert fit.extra["round_reached"] == "constrained" and fit.extra["round_counts"]["C"] == 16
    assert fit.extra["stale"] is False

    assert rows["10_1"].cells["timecourse"].state == NOT_RUN
    for label in ("25_4", "37_4", "45_3"):
        tempgrad = rows[label].cells["tempgrad"]
        assert tempgrad.state == DONE and tempgrad.latest["result_id"] == demo.results["ekc_tempgrad"]
    assert rows["10_1"].cells["tempgrad"].state == NOT_RUN and rows["10_1"].cells["tempgrad"].n_subjects == 0


def test_failed_and_pending_results_do_not_hide_a_usable_one(matrix, demo):
    cell = _rows(matrix)["52_1"].cells["mut_count"]
    assert (cell.state, cell.n_done, cell.n_results) == (DONE, 8, 10)  # 8 ekc results plus abc's two
    assert cell.owners == ["ppl_abc", "ppl_ekc"] and cell.latest_owners == ["ppl_ekc"]


def test_a_filter_shows_one_persons_progress(demo):
    with open_project_reader(demo.root) as reader:
        abc = _rows(status_matrix(reader, owner="abc"))
        smf = status_matrix(reader, owner="smf")
    cell = abc["52_1"].cells["mut_count"]
    assert (cell.state, cell.n_done, cell.n_running, cell.n_failed, cell.n_not_run) == (RUNNING, 0, 1, 1, 6)
    assert abc["10_1"].cells["mut_count"].state == NOT_RUN
    rows = _rows(smf)
    assert rows["37_4"].cells["timecourse"].state == DONE and rows["25_4"].cells["timecourse"].state == NOT_RUN
    nmr = {row.info["temperature_c"]: row.cells["nmr_kinetic_fit"].state for row in smf.nmr
           if row.info["replicate"] == 1}
    assert nmr[37.0] == DONE and nmr[25.0] == NOT_RUN


def test_nmr_rows_carry_the_rate(matrix, demo):
    fits = {row.id: row.cells["nmr_kinetic_fit"] for row in matrix.nmr}
    fit = fits[demo.nmr[37.0]]
    assert fit.state == DONE and fit.latest_owners == ["ppl_smf"] and fit.n_results == 2
    assert fit.extra["k_units"] == "1/s" and fit.extra["k_value"] > 0
    rep1 = [row for row in matrix.nmr if row.info["replicate"] == 2]
    assert all(row.cells["nmr_kinetic_fit"].state == NOT_RUN for row in rep1)
    assert all(row.cells["tempgrad"].state == NOT_RUN for row in matrix.nmr)


def test_a_step_that_does_not_apply_is_marked(demo, tmp_path):
    with open_project_reader(demo.root) as reader:
        matrix = status_matrix(reader, groups=["25_4", demo.groups["10_1"]])
    assert [row.label for row in matrix.groups] == ["10_1", "25_4"]
    # Every demo group varies time; make one vary probe concentration in a copy.
    project = copy_project(demo, tmp_path)
    conn = sqlite3.connect(project.root / ".nerd" / "inputs.sqlite")
    with conn:
        conn.execute("UPDATE reaction_groups SET varies = 'probe_concentration', probe_concentration_m = NULL "
                     "WHERE label = '10_1'")
    conn.close()
    with open_project_reader(project.root) as reader:
        row = status_matrix(reader, groups=["10_1"]).groups[0]
    assert {step: cell.state for step, cell in row.cells.items()} == {
        "mut_count": DONE, "timecourse": NOT_APPLICABLE, "tempgrad": NOT_APPLICABLE}
    assert row.cells["timecourse"].symbol == "–"


def test_a_timecourse_on_older_counts_is_stale(demo, tmp_path):
    project = copy_project(demo, tmp_path)
    with Workspace(project.root, "ekc") as ekc:
        _count(ekc, project, _group_samples(ekc, "45_3")[:1], tmp_path / "work", params={"dms_mode": True})
    with open_project_reader(project.root) as reader:
        rows = _rows(status_matrix(reader))
    assert rows["45_3"].cells["timecourse"].extra["stale"] is True
    assert rows["45_3"].cells["timecourse"].symbol == "✓C*"
    assert rows["25_4"].cells["timecourse"].extra["stale"] is False


def test_the_matrix_renders(matrix):
    console = Console(record=True, width=160)
    render_status(matrix, console=console)
    text = console.export_text()
    assert "Reaction groups" in text and "NMR reactions" in text and "25_4" in text and "●C" in text
    assert "✓ 7/7" in text  # counts that passed QC are accepted (S2)
    assert "dms_schwalbe_37C_rep1" in text
