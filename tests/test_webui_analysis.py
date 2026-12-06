"""The Web UI's analysis and browse reads (nerd.webui.analysis), through a project reader."""

from __future__ import annotations

import math

import pytest

from nerd.read import open_project_reader
from nerd.webui.analysis import (
    Handles, analysis_catalog, browse_entities, construct_of, kinetic_rates, modification_rates,
    timecourse_data, timecourse_options,
)

from tests.helpers_read import CONSTRAINED, FREE, GLOBAL, GROUP, RATES, RoundResult, fit_project, record_rounds, site_fit


@pytest.fixture
def project(tmp_path):
    """Site 1 reached the constrained round; site 2 has no fit."""
    built = fit_project(tmp_path)
    built["fit"] = record_rounds(built["root"], [
        RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=0.01),)),
        RoundResult(GLOBAL, "completed", global_params={"kdeg": 0.01, "log_kdeg": math.log(0.01)}),
        RoundResult(CONSTRAINED, "completed", per_nt=(site_fit(
            1, kappa=1.2, log_kappa=math.log(1.2), kobs=0.012, log_kobs=math.log(0.012),
            log_kdeg=math.log(0.01), log_fmod0=math.log(0.01), diagnostics={"r2": 0.94}),)),
    ]).result_id
    return built


@pytest.fixture
def reader(project):
    conn = open_project_reader(project["root"])
    yield conn
    conn.close()


@pytest.fixture
def handles():
    return Handles()


def test_handles_stand_in_for_string_ids():
    handles = Handles()
    assert handles.handle("group", "grp_a") == 1 and handles.handle("group", "grp_b") == 2
    assert handles.handle("result", "res_a") == 1  # each kind counts on its own
    assert handles.handle("group", "grp_a") == 1 and handles.ident("group", 2) == "grp_b"
    assert handles.handle("group", None) is None
    with pytest.raises(ValueError, match="Unknown reaction group 9; reload the page"):
        handles.ident("reaction_group", 9)


def test_catalog_lists_constructs_runs_and_groups_with_reaction_metadata(reader, handles, project):
    catalog = analysis_catalog(reader, handles)

    tiny = next(c for c in catalog["constructs"] if c["disp_name"] == "tiny")
    assert tiny["sequence"] == "AACCAGCUAACG" and tiny["nucleotide_ids"] == list(range(1, 13))
    assert handles.ident("construct", tiny["construct_id"]) == project["construct_id"]

    assert {run["sample_name"] for run in catalog["fmod_runs"]} == set(RATES)
    run = next(item for item in catalog["fmod_runs"] if item["sample_name"] == "time-30")
    assert run["result_id"] == project["counts"]["time-30"]
    assert handles.ident("result", run["fmod_run_id"]) == run["result_id"]
    assert (run["construct_name"], run["construct_id"], run["buffer_name"]) == ("tiny", tiny["construct_id"], "pH6.5_A")
    assert (run["temperature"], run["replicate"], run["reaction_time"], run["treated"]) == (25.0, 1, 30.0, 1)
    assert run["valtypes"] == ["modrate"] and run["software_name"] == "shapemapper"
    assert handles.ident("group", run["rg_id"]) == project["group_id"]

    (group,) = catalog["reaction_groups"]
    assert (group["rg_label"], group["group_id"]) == (GROUP, project["group_id"])
    assert group["construct_id"] == tiny["construct_id"] and group["construct_count"] == 1
    assert (group["timepoint_count"], group["time_min"], group["time_max"]) == (2, 30.0, 60.0)
    assert (group["sample_count"], group["valtypes"], group["fit_valtypes"]) == (3, ["modrate"], ["modrate"])
    assert (group["kobs_site_count"], group["constrained_site_count"]) == (1, 1)


def test_modification_rates_for_any_number_of_runs_in_site_order(reader, handles):
    runs = {run["sample_name"]: run["fmod_run_id"] for run in analysis_catalog(reader, handles)["fmod_runs"]}
    result = modification_rates(reader, handles, list(runs.values()) + [runs["control"]], "modrate")

    assert result["valtype"] == "modrate" and result["run_ids"] == list(runs.values())
    control = [row for row in result["values"] if row["fmod_run_id"] == runs["control"]]
    assert [row["site_base"] for row in control][:4] == ["1A", "2A", "3C", "4C"]
    assert [row["fmod_val"] for row in control] == pytest.approx(RATES["control"])
    assert {row["outlier"] for row in result["values"]} == {0}
    with pytest.raises(ValueError, match="Choose at least one"):
        modification_rates(reader, handles, [], "modrate")
    with pytest.raises(ValueError, match="Choose a data type"):
        modification_rates(reader, handles, [runs["control"]], " ")
    with pytest.raises(ValueError, match="reload the page"):
        modification_rates(reader, handles, [99], "modrate")


def test_timecourse_options_and_data_include_the_stored_fit(reader, handles, project):
    rg_id = handles.handle("group", project["group_id"])
    options = timecourse_options(reader, handles, rg_id)
    assert [site["site_base"] for site in options["sites"]][:3] == ["1A", "2A", "3C"]
    assert options["sites"][0]["valtypes"] == ["modrate"]

    result = timecourse_data(reader, handles, rg_id, [1, 2], "modrate")
    first, second = result["series"]
    assert [row["plot_time"] for row in first["observations"]] == [0.0, 30.0, 60.0]
    assert [row["sample_name"] for row in first["observations"]] == ["control", "time-30", "time-60"]
    assert {row["to_drop"] for row in first["observations"]} == {0}
    assert first["fit"]["fit_run_id"] == project["fit"]
    assert (first["fit"]["fit_kind"], first["fit"]["best_round"], first["fit"]["reached_constrained"]) == (
        CONSTRAINED, "constrained", 1)
    assert first["fit"]["r2"] == pytest.approx(0.94) and first["fit"]["kobs"] == pytest.approx(0.012)
    assert len(first["fit"]["curve"]) == 200
    assert first["fit"]["curve"][0]["fmod_val"] == pytest.approx(0.01)  # fmod0 at t = 0
    assert second["fit"] is None
    assert timecourse_data(reader, handles, rg_id, [1], "modrate", include_fits=False)["series"][0]["fit"] is None
    with pytest.raises(ValueError, match="between one and three"):
        timecourse_data(reader, handles, rg_id, [1, 2, 3, 4], "modrate")


def test_a_fit_without_fmod0_has_rates_but_no_curve(reader, handles, project):
    reader.close()
    record_rounds(project["root"], [RoundResult(FREE, "completed", per_nt=(site_fit(1, kobs=0.3),))])
    conn = open_project_reader(project["root"])
    try:
        (series,) = timecourse_data(conn, handles, handles.handle("group", project["group_id"]), [1],
                                    "modrate")["series"]
    finally:
        conn.close()
    assert series["fit"]["kobs"] == pytest.approx(0.3) and series["fit"]["best_round"] == "free"
    assert series["fit"]["curve"] == []


def test_kinetic_rates_return_logged_and_linear_values(reader, handles, project):
    rg_id = handles.handle("group", project["group_id"])
    result = kinetic_rates(reader, handles, [rg_id, rg_id], "modrate")

    assert result["rg_ids"] == [rg_id] and result["valtype"] == "modrate"
    (value,) = result["values"]
    assert (value["site_base"], value["rg_label"], value["fit_kind"], value["fit_run_id"]) == (
        "1A", GROUP, CONSTRAINED, project["fit"])
    assert value["log_kappa"] == pytest.approx(math.log(1.2)) and value["kappa"] == pytest.approx(1.2)
    assert value["log_kobs"] == pytest.approx(math.log(0.012)) and value["kobs"] == pytest.approx(0.012)
    assert value["log_kdeg"] == pytest.approx(math.log(0.01)) and value["kdeg"] == pytest.approx(0.01)
    assert value["r2"] == pytest.approx(0.94)
    with pytest.raises(ValueError, match="Choose at least one reaction group"):
        kinetic_rates(reader, handles, [], "modrate")


def test_kinetic_rates_and_the_export_read_the_same_best_fit(reader, handles, project):
    from nerd.read.export import timecourse_rows

    (exported,) = timecourse_rows(reader, all_groups=True)
    (shown,) = kinetic_rates(reader, handles, [handles.handle("group", project["group_id"])], "modrate")["values"]
    for ui, export in (("kobs", "kobs"), ("kappa", "kappa"), ("kdeg", "kdeg"), ("r2", "r2")):
        assert shown[ui] == pytest.approx(exported[export])
    for field in ("best_round", "reached_constrained", "round_note"):
        assert shown[field] == exported[field]
    assert shown["fit_kind"] == exported["best_fit_kind"]


def test_browse_entities_lists_the_inputs_with_reference_counts(reader, project):
    browsed = browse_entities(reader)
    entities = browsed["entities"]
    tiny = next(c for c in entities["construct"] if c["id"] == project["construct_id"])
    assert (tiny["disp_name"], tiny["reference_count"]) == ("tiny", 3)
    assert [b["reference_count"] for b in entities["buffer"]] == [3]
    assert [r["reference_count"] for r in entities["sequencing_run"]] == [3]
    samples = {row["sample_name"]: row for row in entities["probe_sample"]}
    assert set(samples) == set(RATES)
    assert samples["time-30"]["sample_id"] == project["samples"]["time-30"]
    assert (samples["time-30"]["reaction_group"], samples["time-30"]["reaction_time"]) == (GROUP, 30.0)
    assert samples["time-30"]["reference_count"] == 1  # its mut_count result
    assert browsed["reaction_groups"] == [{"rg_id": project["group_id"], "rg_label": GROUP}]
    assert construct_of(reader, project["construct_id"])["sequence"] == "AACCAGCUAACG"
    assert construct_of(reader, "con_missing") is None
