"""The sample-input helper (nerd.sheetbuilder) and the web UI in a 0.3 project."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("fastapi")

from fastapi import BackgroundTasks, HTTPException

from nerd.cli import app
from nerd.commands.webui import WEBUI_DEFAULT_PORTS
from nerd.configuration import resolve_config, validate_config
from nerd.project import ProjectContext, load_project
from nerd.sheetbuilder import fillers
from nerd.sheetbuilder.catalog import EntityCatalog
from nerd.sheetbuilder.export import (
    copy_nt_row_annotations, default_nt_rows, export, validate_primer_annotations,
)
from nerd.sheetbuilder.groups import timepoint_index
from nerd.sheetbuilder.model import Sheet
from nerd.sheetbuilder.session import Session


def _init_project(cli_runner, root: Path, *, output: str = "outputs"):
    result = cli_runner.invoke(app, [
        "init", str(root), "--name", "EKC.07.00.000", "--output-dir", output,
    ])
    assert result.exit_code == 0, result.output
    return load_project(root)


def _stub_uvicorn_server(monkeypatch):
    observed = {}

    monkeypatch.setattr("nerd.commands.webui._ensure_webui_port_available", lambda *args: None)

    class FakeServer:
        def __init__(self, config):
            self.config = config
            self.should_exit = False
            observed["application"] = config.app
            observed["host"] = config.host
            observed["port"] = config.port

        def run(self):
            observed["ran"] = True

    monkeypatch.setattr("uvicorn.Server", FakeServer)
    return observed


def test_construct_primer_annotations_reject_all_target_labels():
    rows = [
        {"site": 1, "base": "A", "base_region": "1"},
        {"site": 2, "base": "C", "base_region": "1"},
    ]

    with pytest.raises(ValueError, match="cannot consist entirely of 1s"):
        validate_primer_annotations(rows)


def test_construct_primer_annotations_allow_target_and_rt_primer_without_five_prime_primer():
    rows = [
        {"site": 1, "base": "A", "base_region": "1"},
        {"site": 2, "base": "C", "base_region": "2"},
    ]

    validate_primer_annotations(rows)


def test_default_nt_rows_detects_lower_upper_lower_construct_regions():
    sequence = "ggcacctcataacataacTAAGGCAGATCTGAGCCTGGGAGCTCTCTGCCAATCCactaacctcactcacaatc"

    rows = default_nt_rows(sequence)

    first_target = sequence.index("T")
    first_rt_primer = first_target + len("TAAGGCAGATCTGAGCCTGGGAGCTCTCTGCCAATCC")
    assert [row["base_region"] for row in rows[:first_target]] == ["0"] * first_target
    assert [row["base_region"] for row in rows[first_target:first_rt_primer]] == ["1"] * (
        first_rt_primer - first_target
    )
    assert [row["base_region"] for row in rows[first_rt_primer:]] == ["2"] * (
        len(sequence) - first_rt_primer
    )


def test_copy_nt_row_annotations_keeps_template_labels_but_uses_form_sequence():
    template = [
        {"site": -1, "base": "A", "base_region": "0"},
        {"site": 1, "base": "C", "base_region": "1"},
        {"site": 3, "base": "G", "base_region": "2"},
    ]

    assert copy_nt_row_annotations("tga", template) == [
        {"site": -1, "base": "U", "base_region": "0"},
        {"site": 1, "base": "G", "base_region": "1"},
        {"site": 3, "base": "A", "base_region": "2"},
    ]


def test_copy_nt_row_annotations_requires_matching_lengths():
    with pytest.raises(ValueError, match="sequence has 2 positions.*template has 1"):
        copy_nt_row_annotations("AC", [{"site": 1, "base": "G", "base_region": "1"}])


def test_default_nt_rows_detects_target_and_rt_primer_without_five_prime_primer():
    rows = default_nt_rows("ACGUacgu")

    assert [row["base_region"] for row in rows] == ["1"] * 4 + ["2"] * 4


def test_autofill_down_continues_numeric_series_and_repeating_values():
    sheet = Sheet()
    for temperature, probe in [(10, "DMS"), (20, "NMIA"), ("", ""), ("", ""), ("", "")]:
        sheet.add_row({"temperature": temperature, "probe": probe})

    result = fillers.autofill_down(
        sheet,
        ["temperature", "probe"],
        [sheet.rows[0].uid, sheet.rows[1].uid],
    )

    assert [row.get("temperature") for row in sheet.rows] == [10, 20, 30, 40, 50]
    assert [row.get("probe") for row in sheet.rows] == ["DMS", "NMIA", "DMS", "NMIA", "DMS"]
    assert result == {
        "written": 6,
        "rows_filled": 3,
        "columns": ["temperature", "probe"],
    }


def test_autofill_down_requires_contiguous_two_row_source():
    sheet = Sheet()
    for value in (1, 2, 3):
        sheet.add_row({"replicate": value})

    with pytest.raises(ValueError, match="contiguous"):
        fillers.autofill_down(
            sheet,
            ["replicate"],
            [sheet.rows[0].uid, sheet.rows[2].uid],
        )


def test_autofill_down_avoids_floating_point_artifacts():
    sheet = Sheet()
    for value in ("0.1", "0.2", "", ""):
        sheet.add_row({"reaction_time": value})

    fillers.autofill_down(
        sheet,
        ["reaction_time"],
        [sheet.rows[0].uid, sheet.rows[1].uid],
    )

    assert [row.get("reaction_time") for row in sheet.rows] == ["0.1", "0.2", 0.3, 0.4]


def test_pattern_split_construct_fills_display_name_and_creation_context():
    sheet = Sheet()
    row = sheet.add_row({"sample_name": "HIV_A27C_tp1_p"})

    result = fillers.pattern_fill(
        sheet,
        "[construct_family]_[construct_name]_[tp_num]_[treated]",
        Session().registry,
    )

    assert row.get("construct") == "HIV_A27C"
    assert row.get("treated") == 1
    assert row.context["construct_family"] == "HIV"
    assert row.context["construct_name"] == "A27C"
    assert row.context["tp_num"] == 1
    assert result["columns_written"] == ["construct", "treated"]


def test_pattern_explicit_construct_takes_precedence_over_split_construct():
    sheet = Sheet()
    row = sheet.add_row({"sample_name": "existing_HIV_A27C"})

    fillers.pattern_fill(
        sheet,
        "[construct]_[construct_family]_[construct_name]",
        Session().registry,
    )

    assert row.get("construct") == "existing"
    assert row.context["construct_family"] == "HIV"
    assert row.context["construct_name"] == "A27C"


@pytest.mark.parametrize(
    ("sample_name", "expected"),
    [
        ("P4P6_A186U_5Mg_tp6_p", 6),
        ("P4P6_ArichU_0-2Mg_tp4_p", 4),
        ("P4P6_ArichU_0-2Mg_tp04_p_S251_R1_001.fastq.gz", 4),
    ],
)
def test_timepoint_index_falls_back_to_delimited_sample_name(sample_name, expected):
    row = Sheet().add_row({"sample_name": sample_name})

    assert timepoint_index(row) == expected


def test_timepoint_index_does_not_infer_undelimited_tp_text():
    row = Sheet().add_row({"sample_name": "P4P6_tpRNA_0-2Mg_control_p"})

    assert timepoint_index(row) is None


def test_session_uses_the_project_inputs_store_output_and_draft_location(cli_runner, tmp_path):
    root = tmp_path / "project"
    project = _init_project(cli_runner, root, output="results")

    session = Session()
    info = session.connect(str(root), "import-01")

    assert session.project_config == project
    assert session.project_dir == root.resolve()
    assert session.inputs_store == (root / ".nerd" / "inputs.sqlite").resolve()
    assert session.output_dir == (root / "results").resolve()
    assert session.draft_path == (root / ".nerd" / "sample-draft.json").resolve()
    assert info["experiment_name"] == "EKC.07.00.000"
    assert info["inputs_store"] == str(session.inputs_store) and info["is_new_store"] is False
    assert info["db_entity_counts"] == {"construct": 0, "buffer": 0, "sequencing_run": 0}
    assert not list(root.rglob("nerd.sqlite"))


def test_session_accepts_project_toml(cli_runner, tmp_path):
    root = tmp_path / "project"
    project = _init_project(cli_runner, root)
    session = Session()

    session.connect(str(project.source_path), "import-01")

    assert session.project_dir == root.resolve()
    assert session.project_config == project


def test_session_needs_a_project(tmp_path):
    folder = tmp_path / "not-a-project"
    folder.mkdir()
    with pytest.raises(ValueError, match="No nerd experiment at .*nerd experiment new"):
        Session().connect(str(folder), "import-01")
    assert list(folder.iterdir()) == []


def test_project_export_inherits_project_defaults_and_quotes_commands(cli_runner, tmp_path):
    root = tmp_path / "project with spaces"
    project = _init_project(cli_runner, root, output="analysis outputs")

    result = export(Sheet(), EntityCatalog(), str(root), "sample-import", project_config=project)
    config_path = root / "configs" / "create_probing_samples.yaml"
    authored = yaml.safe_load(config_path.read_text())
    resolved, selected_project = resolve_config(
        config_path, context=ProjectContext(project=root)
    )

    assert authored["run"] == {"label": "sample-import"}
    assert resolved["run"]["output_dir"] == str(project.output_dir)
    assert resolved["run"]["executor"] == project.default_executor
    assert selected_project == project
    assert validate_config(resolved, workflow="create", check_inputs=False) == "create"
    assert result["configs"] == [str(config_path)]
    assert "'" in result["commands"][-1]
    assert "--experiment" in result["commands"][-1]
    assert "--db" not in result["commands"][-1]


def test_export_without_a_project_is_self_contained_and_quoted(tmp_path):
    root = tmp_path / "loose folder"
    root.mkdir()

    result = export(Sheet(), EntityCatalog(), str(root), "sample-import")
    authored = yaml.safe_load((root / "configs" / "create_probing_samples.yaml").read_text())

    assert authored["run"]["output_dir"] == ".."
    assert "--experiment" not in result["commands"][-1]
    assert "'" in result["commands"][-1]


@pytest.mark.parametrize("mode", ["create", "edit", "view", "analyze"])
def test_webui_modes_use_global_project_context(
    cli_runner, tmp_path, monkeypatch, mode,
):
    root = tmp_path / "project"
    project = _init_project(cli_runner, root)
    observed = _stub_uvicorn_server(monkeypatch)
    result = cli_runner.invoke(app, [
        "--experiment", str(root), "webui", mode, "--no-open-browser",
    ])

    assert result.exit_code == 0, result.output
    assert "inputs_store: %s" % project.inputs_store in result.output
    assert "output_directory: %s" % project.output_dir in result.output
    assert observed["host"] == "127.0.0.1"
    assert observed["port"] == WEBUI_DEFAULT_PORTS[mode]
    assert observed["ran"] is True

    from nerd.webui.app import session
    import nerd.webui.app as webui_module
    assert session.project_config == project
    assert session.inputs_store == project.inputs_store
    state = webui_module._state(save=False)
    assert state["mode"] == mode and state["inputs_store"] == str(project.inputs_store)
    assert "db_path" not in state


def test_webui_create_discovers_project_from_nested_directory(
    cli_runner, tmp_path, monkeypatch,
):
    root = tmp_path / "project"
    project = _init_project(cli_runner, root)
    nested = root / "samples" / "batch-01"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    _stub_uvicorn_server(monkeypatch)

    result = cli_runner.invoke(app, ["webui", "create", "--no-open-browser"])

    assert result.exit_code == 0, result.output
    assert "experiment: %s" % root.resolve() in result.output
    assert "inputs_store: %s" % project.inputs_store in result.output


def test_webui_explicit_port_override_is_preserved(cli_runner, tmp_path, monkeypatch):
    root = tmp_path / "project"
    _init_project(cli_runner, root)
    observed = _stub_uvicorn_server(monkeypatch)

    result = cli_runner.invoke(app, [
        "--experiment", str(root), "webui", "edit", "--port", "9123",
        "--no-open-browser",
    ])

    assert result.exit_code == 0, result.output
    assert observed["port"] == 9123


def test_webui_refuses_an_occupied_port_before_starting(
    cli_runner, tmp_path, monkeypatch,
):
    root = tmp_path / "project"
    _init_project(cli_runner, root)

    class BusySocket:
        def bind(self, address):
            raise OSError("address already in use")

        def close(self):
            pass

    monkeypatch.setattr(
        "nerd.commands.webui.socket.socket", lambda *args, **kwargs: BusySocket()
    )
    port = 9124
    result = cli_runner.invoke(app, [
        "--experiment", str(root), "webui", "analyze", "--port", str(port),
        "--no-open-browser",
    ])

    assert result.exit_code == 1
    assert "Port %s is already in use" % port in result.output


def test_webui_serve_command_is_removed(cli_runner):
    result = cli_runner.invoke(app, ["webui", "serve"])

    assert result.exit_code != 0


# ---------------------------------------------------------------- web UI endpoints
# Called as plain functions: FastAPI's TestClient needs httpx, which nerd does not install.

@pytest.fixture
def webui():
    import nerd.webui.app as webui_module

    yield webui_module
    webui_module.set_mode("create")
    webui_module.session.last_export = None


def _middleware_status(webui_module, method, path):
    """What the workspace-mode middleware answers for a request (200 when it lets it through)."""
    request = SimpleNamespace(method=method, url=SimpleNamespace(path=path))

    async def call_next(_request):
        return SimpleNamespace(status_code=200, headers={})

    response = asyncio.run(webui_module.enforce_workspace_mode(request, call_next))
    return response.status_code, getattr(response, "body", b"").decode()


@pytest.mark.parametrize("mode", ["edit", "view", "analyze"])
def test_only_the_create_workspace_writes(webui, mode):
    webui.set_mode(mode)
    for method, path in [("POST", "/api/rows/add"), ("POST", "/api/import"), ("PATCH", "/api/database/probe-samples"),
                         ("DELETE", "/api/tokens/x")]:
        status, body = _middleware_status(webui, method, path)
        assert status == 403 and ("Web UI %s mode is read-only." % mode) in body
    for path in ("/api/session/connect", "/api/shutdown"):
        assert _middleware_status(webui, "POST", path)[0] == 200
    assert _middleware_status(webui, "GET", "/api/database/entities")[0] == 200
    webui.set_mode("create")
    assert _middleware_status(webui, "POST", "/api/import")[0] == 200


def test_the_edit_workspace_says_editing_returns_later(webui):
    webui.set_mode("edit")
    status, body = _middleware_status(webui, "PATCH", "/api/database/probe-samples")
    assert status == 403 and "Editing inputs returns in a later release" in body


def test_the_0_2_write_endpoints_are_gone(webui):
    routes = {(method, route.path) for route in webui.app.routes for method in getattr(route, "methods", ())}
    assert not {path for method, path in routes if method in {"PATCH", "PUT"}}
    for path in ("/api/database/probe-samples", "/api/database/probe-samples/bulk",
                 "/api/database/constructs/base-regions"):
        assert not any(p == path for _, p in routes)
    for name in ("ProbeSampleUpdate", "update_probe_sample", "update_construct_base_regions"):
        assert not hasattr(webui, name)
    assert ("POST", "/api/import") in routes


@pytest.mark.parametrize("mode", ["view", "edit"])
def test_browse_workspaces_read_the_project_inputs(webui, tmp_path, mode):
    from tests.helpers_read import GROUP, fit_project

    project = fit_project(tmp_path)
    webui.set_mode(mode)
    info = webui.connect(webui.ConnectRequest(experiment_dir=str(project["root"])))
    assert info["is_new_store"] is False and info["db_entity_counts"]["construct"] == 2

    browsed = webui.database_entities()
    assert browsed["mode"] == mode
    assert {c["disp_name"] for c in browsed["entities"]["construct"]} == {"4U_wt", "tiny"}
    assert sorted(s["sample_name"] for s in browsed["entities"]["probe_sample"]) == ["control", "time-30", "time-60"]
    assert [g["rg_label"] for g in browsed["reaction_groups"]] == [GROUP]

    rows = webui.nt_rows(construct_id=project["construct_id"])
    assert rows["source"] == "database"
    assert [(r["site"], r["base"]) for r in rows["nt_rows"]][:3] == [(1, "A"), (2, "A"), (3, "C")]
    with pytest.raises(HTTPException) as missing:
        webui.nt_rows(construct_id="con_missing")
    assert missing.value.status_code == 404


def test_analyze_endpoints_read_through_the_project_reader(webui, tmp_path):
    from tests.helpers_read import fit_project

    project = fit_project(tmp_path)
    webui.set_mode("analyze")
    webui.connect(webui.ConnectRequest(experiment_dir=str(project["root"])))
    catalog = webui.get_analysis_catalog()
    (group,) = catalog["reaction_groups"]
    run = catalog["fmod_runs"][0]
    rates = webui.get_modification_rates([run["fmod_run_id"]], "modrate")
    assert len(rates["values"]) == 12
    assert webui.get_timecourse_options(group["rg_id"])["sites"][0]["site_base"] == "1A"
    assert webui.get_kinetic_rates([group["rg_id"]], "modrate")["values"] == []  # no timecourse result yet
    with pytest.raises(HTTPException) as unknown:
        webui.get_kinetic_rates([999], "modrate")
    assert unknown.value.status_code == 400 and "reload the page" in unknown.value.detail


def test_an_empty_draft_has_nothing_to_import(webui, cli_runner, tmp_path):
    root = tmp_path / "project"
    _init_project(cli_runner, root)
    webui.set_mode("create")
    webui.connect(webui.ConnectRequest(experiment_dir=str(root)))
    with pytest.raises(HTTPException) as info:
        webui.import_generated()
    assert info.value.status_code == 400 and "nothing to import" in info.value.detail


def _fill_sheet(session, root):
    """A staged construct, buffer and sequencing run, and one time axis of three samples."""
    session.catalog.stage("construct", {
        "family": "fam", "name": "WT", "version": "1", "sequence": "aCGu", "disp_name": "wt",
        "nt_rows": [{"site": i, "base": b, "base_region": "1"} for i, b in enumerate("ACGU", start=1)]})
    session.catalog.stage("buffer", {"name": "hepes", "disp_name": "HEPES_7.5", "pH": 7.5, "composition": "50 mM HEPES"})
    session.catalog.stage("sequencing_run", {"run_name": "run1", "date": "260101", "sequencer": "MiSeq",
                                             "run_manager": "EKC"})
    fastq = root / "fastq"
    fastq.mkdir()
    for name, time_s, treated in (("s0", 0, 0), ("s30", 30, 1), ("s60", 60, 1)):
        for read in ("R1", "R2"):
            (fastq / ("%s_%s.fastq.gz" % (name, read))).write_text("@r\nA\n+\nI\n")
        session.sheet.add_row({
            "sequencing_run_name": "run1", "sample_name": name, "fq_source": "local", "fq_dir": "../../fastq",
            "r1_file": "%s_R1.fastq.gz" % name, "r2_file": "%s_R2.fastq.gz" % name, "reaction_group": "g25",
            "temperature": 25, "replicate": 1, "reaction_time": time_s, "probe": "dms",
            "probe_concentration": 0.0158 if treated else 0, "RT": "MRT", "treated": treated,
            "buffer": "HEPES_7.5", "construct": "wt", "done_by": "EKC"})


def test_generate_then_import_runs_the_create_task(webui, cli_runner, tmp_path):
    from nerd.read import open_project_reader

    root = tmp_path / "project"
    _init_project(cli_runner, root)
    webui.set_mode("create")
    webui.connect(webui.ConnectRequest(experiment_dir=str(root), label="webui-import"))
    _fill_sheet(webui.session, root)

    generated = webui.generate(webui.GenerateRequest())
    assert generated["validation"]["ok"] and len(generated["result"]["configs"]) == 2
    assert all(Path(path).is_file() for path in generated["result"]["paths"])
    imported = webui.import_generated()

    # One create task imports the staged entities and the samples together.
    assert imported["ok"] is True
    (outcome,) = imported["outcomes"]
    assert outcome["status"] == "completed" and outcome["task_id"].startswith("tsk_")
    assert outcome["counts"]["sequencing_runs"] == 1
    # The construct and buffer are kept in the project (no lab), and the built-in dms is copied.
    assert outcome["counts"]["registry"] == 3
    assert (outcome["counts"]["samples"], outcome["counts"]["reaction_groups"]) == (3, 1)
    assert any("No lab is joined" in issue["line"] for issue in outcome["issues"])
    assert all(issue["severity"] == "warning" for issue in outcome["issues"])
    # The catalog now comes from the store: the staged entities resolve to stored rows.
    assert imported["state"]["db_entity_counts"] == {"construct": 1, "buffer": 1, "sequencing_run": 1}
    conn = open_project_reader(root)
    try:
        assert [r[0] for r in conn.execute("SELECT sample_name FROM samples ORDER BY sample_name")] == [
            "s0", "s30", "s60"]
        assert conn.execute("SELECT COUNT(*) FROM core_tasks").fetchone()[0] == 1
    finally:
        conn.close()


def test_a_failed_import_imports_nothing(webui, cli_runner, tmp_path):
    from nerd.read import open_project_reader

    root = tmp_path / "project"
    _init_project(cli_runner, root)
    webui.set_mode("create")
    webui.connect(webui.ConnectRequest(experiment_dir=str(root)))
    _fill_sheet(webui.session, root)
    # nt_info bases that disagree with the sequence: the construct is refused, so nothing is imported.
    webui.session.catalog.staged["construct"][0]["sequence"] = "aCGg"

    imported = webui.import_generated()

    assert imported["ok"] is False
    (outcome,) = imported["outcomes"]
    assert outcome["status"] == "invalid" and outcome["task_id"] is None and outcome["counts"] == {}
    errors = [issue["line"] for issue in outcome["issues"] if issue["severity"] == "error"]
    assert errors == ["constructs row 1: construct WT: nt_info base 4 is U but the sequence has G there."]
    conn = open_project_reader(root)
    try:
        assert conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM sequencing_runs").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM core_tasks").fetchone()[0] == 0
    finally:
        conn.close()


def test_webui_create_table_applies_pasted_cells_as_one_batch(cli_runner, tmp_path):
    import nerd.webui.app as webui_module

    root = tmp_path / "project"
    _init_project(cli_runner, root)
    webui_module.set_mode("create")
    webui_module.session.connect(str(root), "sample_import")
    first = webui_module.session.sheet.add_row({"sample_name": "sample-1"})
    second = webui_module.session.sheet.add_row({"sample_name": "sample-2"})

    result = webui_module.edit_cells(webui_module.CellEdits(edits=[
        {"uid": first.uid, "column": "probe", "value": "DMS"},
        {"uid": first.uid, "column": "treated", "value": 1},
        {"uid": second.uid, "column": "probe", "value": "DMS"},
        {"uid": second.uid, "column": "treated", "value": 0},
    ]))

    assert result["edited"] == 4
    assert first.get("probe") == second.get("probe") == "DMS"
    assert first.get("treated") == 1
    assert second.get("treated") == 0
    assert first.origin("probe") == "manual"


def test_webui_shutdown_stops_registered_server_after_response():
    import nerd.webui.app as webui_module

    server = SimpleNamespace(should_exit=False)
    tasks = BackgroundTasks()
    webui_module.set_server(server)
    try:
        assert webui_module.shutdown_server(tasks) == {"ok": True}
        assert server.should_exit is False
        asyncio.run(tasks())
        assert server.should_exit is True
    finally:
        webui_module.set_server(None)
