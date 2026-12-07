"""Workflow specs: strict validation, canonical names, describe, templates,
--dry-run, error output and --version."""

import json
import sqlite3

import pytest
import yaml

import nerd
from nerd.cli import app
from nerd.commands.describe import WORKFLOW_SUMMARIES
from nerd.configuration import ConfigValidationError, validate_block
from nerd.errors import ConfigError
from nerd.specs import (
    ALIASES, REMOVED_WORKFLOWS, WORKFLOW_SPECS, block_errors, engine_specs, workflow_name, workflow_schema,
)
from nerd.tasks.service import TASKS


def test_every_registration_is_derived_from_the_specs():
    assert set(TASKS) == set(WORKFLOW_SPECS)
    assert list(WORKFLOW_SPECS) == ["create", "mut_count", "timecourse", "nmr_kinetic_fit", "tempgrad"]
    assert WORKFLOW_SUMMARIES == {name: spec.summary for name, spec in WORKFLOW_SPECS.items()}
    for name, spec in WORKFLOW_SPECS.items():
        assert TASKS[name] is spec.load_task()
        assert spec.qc_checks, name


def test_workflow_names_aliases_and_0_2_names():
    assert workflow_name("timecourse") == "timecourse"
    assert workflow_name("NMR_CREATE") == "create" and ALIASES == {"nmr_create": "create"}
    for old, new in [("probe_timecourse", "`timecourse`"), ("tempgrad_fit", "`tempgrad`"), ("drop", "`exclude:`")]:
        with pytest.raises(ConfigError) as info:
            workflow_name(old)
        assert new in str(info.value) and "CHANGELOG" in info.value.hint
        assert block_errors(old, {}) == [REMOVED_WORKFLOWS[old]]
    with pytest.raises(ConfigError, match="Did you mean 'timecourse'"):
        workflow_name("timecours")


# Old spelling -> the message it must produce. This is the canonical-name table.
RENAMED = [
    ("timecourse", {"rg_ids": [1]}, "`rg_ids` was renamed `reaction_groups`"),
    ("timecourse", {"reaction_group_ids": [1]}, "`reaction_group_ids` was renamed `reaction_groups`"),
    ("timecourse", {"rg": [1]}, "`rg` was renamed `reaction_groups`"),
    ("timecourse", {"reaction_group": 1}, "`reaction_group` was renamed `reaction_groups`"),
    ("timecourse", {"reaction_groups": [1], "RT_protocol": "MRT"}, "`RT_protocol` was renamed `rt_protocol`"),
    ("timecourse", {"reaction_groups": [1], "engine_options": {"kdeg_initial": 1e-3}},
     "`kdeg_initial` was renamed `initial_kdeg`"),
    ("timecourse", {"reaction_groups": [1], "global_metadata": {"initial_kdeg": 1e-3}},
     "`global_metadata.initial_kdeg` was renamed `engine_options.initial_kdeg`"),
    # A4b's key mapping: force, exclude and uses replace the 0.2 keys.
    ("timecourse", {"reaction_groups": [1], "force_run": True}, "`force_run` was renamed `force`"),
    ("timecourse", {"reaction_groups": [1], "overwrite": True}, "`overwrite` was renamed `force`"),
    ("timecourse", {"reaction_groups": [1], "include_dropped_samples": True}, "in `exclude`"),
    ("timecourse", {"reaction_groups": [1], "fmod_run_id": 3}, "in `uses`"),
    ("mut_count", {"plugin": "shapemapper", "reaction_group": "1"}, "`reaction_group` was renamed `reaction_groups`"),
    ("mut_count", {"plugin": "shapemapper", "rg_ids": [1]}, "`rg_ids` was renamed `reaction_groups`"),
    ("mut_count", {"plugin": "shapemapper", "samples": ["s"], "threads": 4}, "`threads` was renamed `params.n_proc`"),
    ("mut_count", {"plugin": "shapemapper", "samples": ["s"], "dms_mode": True}, "`dms_mode` was renamed `params.dms_mode`"),
    ("mut_count", {"plugin": "shapemapper", "samples": ["s"], "dry_run": True}, "--dry-run"),
    ("mut_count", {"plugin": "shapemapper", "sample_names": ["s"]}, "`sample_names` was renamed `samples`"),
    ("mut_count", {"plugin": "shapemapper", "samples": ["s"], "overwrite": True}, "`overwrite` was renamed `force`"),
    ("nmr_kinetic_fit", {"fit_type": "degradation", "reaction_ids": [1]}, "`reaction_ids` was renamed `nmr_reactions`"),
    ("nmr_kinetic_fit", {"fit_type": "degradation", "reactions": [1]}, "`reactions` was renamed `nmr_reactions`"),
    ("nmr_kinetic_fit", {"fit_type": "degradation", "select": [1]}, "`select` was renamed `nmr_reactions`"),
    ("nmr_kinetic_fit", {"fit_type": "degradation", "fit_params": {}}, "`fit_params` was removed"),
    ("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "filters": {"temperature_ge": 20}},
     "`temperature_ge` was renamed `temperature_min`"),
    ("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "filters": {"probe_conc": 0.01}},
     "`probe_conc` was renamed `probe_concentration`"),
    ("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "filters": {"rg_label": "x"}},
     "tempgrad.reaction_groups"),
    ("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "filters": {"buffer_name": "x"}},
     "`buffer_name` was renamed `buffer`"),
    ("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "filters": {"species": "dms"}},
     "`species` was renamed `substrate`"),
    ("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "filters": {"base": "A"}}, "filters.sites"),
    ("tempgrad", {"mode": "two_state_melt", "data_source": "timecourse", "engine_options": {"melt_threshold_c": 60}},
     "`melt_threshold_c` was renamed `tempgrad.filters.temperature_min`"),
    ("tempgrad", {"mode": "arrhenius", "use_probe_tc": True}, "`use_probe_tc` was renamed `data_source"),
    ("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "group_by": ["probe_concentration"]},
     "`group_by` was removed"),
    ("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "series": [{"label": "a"}]}, "`series` was removed"),
    ("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "temperature_unit": "c"},
     "`temperature_unit` was removed"),
    ("create", {"construct": {"name": "x"}}, "`construct` was renamed `constructs`"),
    ("create", {"sample": "s.csv"}, "`sample` was renamed `samples`"),
    ("create", {"overwrite": True}, "`overwrite` was renamed `force`"),
]


@pytest.mark.parametrize("workflow,block,message", RENAMED, ids=[r[2][:40] for r in RENAMED])
def test_old_spellings_are_errors_that_name_the_replacement(workflow, block, message):
    with pytest.raises(ConfigValidationError) as excinfo:
        validate_block(workflow, block)
    assert message in str(excinfo.value)


@pytest.mark.parametrize("workflow,block,where,suggestion", [
    ("mut_count", {"plguin": "shapemapper"}, "mut_count", "Did you mean 'plugin'?"),
    ("mut_count", {"plugin": "shapemapper", "samples": ["s"], "params": {"n_prc": 2}},
     "mut_count.params", "Did you mean 'n_proc'?"),
    ("mut_count", {"plugin": "shapemapper", "samples": ["s"], "tool": {"versoin": "2"}},
     "mut_count.tool", "Did you mean 'version'?"),
    ("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "filters": {"subtrate": "dms"}},
     "tempgrad.filters", "Did you mean 'substrate'?"),
    ("nmr_create", {"reaction": []}, "nmr_create", "Did you mean 'reactions'?"),
    ("timecourse", {"reaction_groups": [1], "engine_options": {"global_filters": {"r2": 1}}},
     "timecourse.engine_options.global_filters", "unknown key 'r2'"),
    ("nmr_kinetic_fit", {"fit_type": "degradation", "plugin_options": {"kdeg_init": 1}},
     "nmr_kinetic_fit.plugin_options", "This block takes no keys."),
])
def test_unknown_keys_fail_at_any_depth_with_a_suggestion(workflow, block, where, suggestion):
    problems = block_errors(workflow, block)
    assert any(line.startswith(where + ":") and suggestion in line for line in problems), problems


def test_nmr_reaction_keys_are_checked_by_the_import(tmp_path):
    # nmr_create's reactions are rows, checked (with a suggestion) by the inputs import.
    from nerd.inputs import create_inputs

    report = create_inputs(tmp_path / "inputs.sqlite", {"nmr_reactions": [{"reaction_typ": "deg"}]},
                           owner="ppl_a", project_uuid="exp_" + "0" * 32, dry_run=True, lab=False)
    assert any("Did you mean 'reaction_type'?" in issue.line() for issue in report.issues)


def test_engine_names_are_checked_and_drift_is_fixed():
    assert "Did you mean 'arrhenius_python'" in " ".join(
        block_errors("tempgrad", {"mode": "arrhenius", "data_source": "nmr", "engine": "arhenius_python"}))
    assert "not implemented yet" in " ".join(
        block_errors("timecourse", {"reaction_groups": [1], "engine": "ode_fit"}))
    for workflow, key in [("create", "source"), ("mut_count", "reaction_group_id"),
                          ("timecourse", "filters"), ("tempgrad", "aggregate")]:
        assert block_errors(workflow, {key: 1}), (workflow, key)


def test_every_engine_has_an_options_spec():
    for name, (family, cls) in engine_specs().items():
        assert hasattr(cls, "OPTIONS"), name
        cls.OPTIONS.model_json_schema()


def _check_schema(schema, defs=None):
    """A structural JSON Schema check (no jsonschema dependency)."""
    assert schema["type"] == "object"
    assert isinstance(schema["properties"], dict)
    defs = schema.get("$defs", {}) if defs is None else defs
    text = json.dumps(schema)
    for ref in {part.split('"')[0] for part in text.split('"$ref": "')[1:]}:
        assert ref.startswith("#/$defs/") and ref.split("/")[-1] in defs, ref
    for prop in schema["properties"].values():
        assert any(key in prop for key in ("type", "anyOf", "$ref", "enum", "const", "allOf", "default")), prop


@pytest.mark.parametrize("workflow", list(WORKFLOW_SPECS))
def test_describe_json_is_json_schema(cli_runner, workflow):
    result = cli_runner.invoke(app, ["describe", workflow, "--json"])
    assert result.exit_code == 0, result.output
    schema = json.loads(result.stdout)
    _check_schema(schema)
    assert schema["title"] == workflow
    assert schema == json.loads(json.dumps(workflow_schema(workflow)))
    if WORKFLOW_SPECS[workflow].engine is not None:
        for engine in schema["x-nerd-engine"]["engines"].values():
            _check_schema(engine, defs=schema.get("$defs", {}))


def test_describe_engine_and_listing(cli_runner):
    result = cli_runner.invoke(app, ["describe", "--engine", "python_baseline", "--json"])
    assert result.exit_code == 0, result.output
    schema = json.loads(result.stdout)
    assert "initial_kdeg" in schema["properties"]
    listing = cli_runner.invoke(app, ["describe"])
    assert listing.exit_code == 0
    assert "timecourse" in listing.output and "python_baseline" in listing.output
    assert "probe_timecourse" not in listing.output and "Aliases: nmr_create -> create" in listing.output
    bad = cli_runner.invoke(app, ["describe", "--engine", "python_baselin"])
    assert bad.exit_code == 1 and "Did you mean 'python_baseline'" in bad.output


@pytest.mark.parametrize("workflow", list(WORKFLOW_SPECS))
def test_config_init_writes_a_commented_template(cli_runner, tmp_path, workflow):
    output = tmp_path / ("%s.yaml" % workflow)
    result = cli_runner.invoke(app, ["config", "init", workflow, "--output", str(output)])
    assert result.exit_code == 0, result.output
    text = output.read_text()
    assert text.startswith("# nerd %s config" % workflow)
    cfg = yaml.safe_load(text)
    assert block_errors(workflow, cfg[workflow]) == []
    # Every key of the block is named in the template, set or commented out.
    for name in WORKFLOW_SPECS[workflow].options.model_fields:
        assert ("# %s:" % name) in text or ("%s:" % name) in text, name
    assert "  # force: false  # bool, default false." in text


def _project(cli_runner, tmp_path):
    root = tmp_path / "proj"
    assert cli_runner.invoke(app, ["init", str(root), "--name", "spec-test"]).exit_code == 0
    return root


def _counts(root):
    """Rows in every store file of the project, by table."""
    found = {}
    for path in [root / ".nerd" / "inputs.sqlite", *sorted((root / ".nerd" / "results").glob("*.sqlite"))]:
        if not path.is_file():
            continue
        conn = sqlite3.connect(path)
        try:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            for table in tables:
                found["%s:%s" % (path.name, table)] = conn.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
        finally:
            conn.close()
    return found


def test_run_validates_before_doing_anything(cli_runner, tmp_path, monkeypatch):
    root = _project(cli_runner, tmp_path)
    config = root / "typo.yaml"
    config.write_text("run:\n  label: typo\ntimecourse:\n  rg_ids: [g1]\n")
    monkeypatch.setitem(TASKS, "timecourse", None)  # never reached
    before = _counts(root)
    for extra in ([], ["--detach"]):
        result = cli_runner.invoke(app, ["run", "timecourse", str(config), *extra])
        assert result.exit_code == 1, result.output
        assert "`rg_ids` was renamed `reaction_groups`" in result.output
        assert "hint: Run 'nerd describe WORKFLOW'" in result.output
        assert "Traceback" not in result.output
    assert _counts(root) == before
    assert not (root / "outputs" / "typo").exists()
    assert not any((root / "outputs").iterdir())


def test_a_0_2_block_is_refused_before_doing_anything(cli_runner, tmp_path):
    root = _project(cli_runner, tmp_path)
    config = root / "old.yaml"
    config.write_text("run:\n  label: old\nprobe_timecourse:\n  reaction_groups: [g1]\n")
    before = _counts(root)
    result = cli_runner.invoke(app, ["run", "timecourse", str(config)])
    assert result.exit_code == 1 and "`probe_timecourse` was renamed `timecourse`" in result.output
    assert _counts(root) == before


def test_dry_run_writes_no_rows_and_creates_no_directory(cli_runner, tmp_path):
    root = _project(cli_runner, tmp_path)
    config = root / "meta.yaml"
    config.write_text(
        "run:\n  label: meta\ncreate:\n  buffers:\n    - {name: b1, disp_name: B1, ph: 7}\n"
        "  sequencing_runs:\n    - {run_name: R1, date: '240101', sequencer: MiSeq, run_manager: me}\n"
    )
    before = _counts(root)
    result = cli_runner.invoke(app, ["create", "samples", str(config), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "create (dry run): nothing was written" in result.output
    assert "sequencing_runs" in result.output and "new=1" in result.output
    as_json = cli_runner.invoke(app, ["create", "samples", str(config), "--dry-run", "--json"])
    payload = json.loads(as_json.stdout)
    assert payload["status"] == "dry_run" and payload["schema_version"] == "2.0"
    inputs = payload["plan"]["inputs"]
    assert inputs["counts"]["sequencing_runs"] == {"new": 1} and not inputs["written"]
    assert _counts(root) == before
    assert not any((root / "outputs").iterdir())
    # The real run then writes; the same config again is a cache hit (exit 0).
    assert cli_runner.invoke(app, ["create", "samples", str(config)]).exit_code == 0
    again = cli_runner.invoke(app, ["create", "samples", str(config), "--json"])
    assert again.exit_code == 0 and json.loads(again.stdout)["status"] == "cached"


def test_dry_run_and_detach_together_are_a_usage_error(cli_runner, tmp_path):
    root = _project(cli_runner, tmp_path)
    config = root / "meta.yaml"
    config.write_text("run:\n  label: meta\ncreate:\n  buffers:\n    - {name: b1, ph: 7}\n")
    assert cli_runner.invoke(app, ["create", "samples", str(config), "--dry-run", "--detach"]).exit_code == 2


def test_verbose_controls_tracebacks(cli_runner, tmp_path, monkeypatch):
    root = _project(cli_runner, tmp_path)
    config = root / "boom.yaml"
    config.write_text("run:\n  label: boom\ncreate:\n  buffers: [{name: b, ph: 7}]\n")

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("nerd.tasks.service.run_task", boom)
    quiet = cli_runner.invoke(app, ["create", "samples", str(config)])
    assert quiet.exit_code == 1
    assert "Create failed: RuntimeError: boom" in quiet.output
    assert "Re-run with --verbose for the traceback." in quiet.output
    assert "Traceback" not in quiet.output
    loud = cli_runner.invoke(app, ["--verbose", "create", "samples", str(config)])
    assert loud.exit_code == 1
    assert "Traceback" in loud.output and "boom" in loud.output
    # The run log keeps the traceback either way.
    logs = sorted((root / "outputs" / "run_logs").glob("*.log"))
    assert logs and "Traceback" in logs[0].read_text()


def test_version_flag(cli_runner):
    result = cli_runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == "nerd %s" % nerd.__version__
