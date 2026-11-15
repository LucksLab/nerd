"""Workflow specs: strict validation, canonical names, describe, templates,
--dry-run, error output and --version."""

import json
import sqlite3

import pytest
import yaml

import nerd
from nerd.cli import RunStep, WORKFLOW_SUMMARIES, app
from nerd.configuration import ConfigValidationError, validate_block
from nerd.pipeline.tasks import TASK_REGISTRY
from nerd.specs import WORKFLOW_SPECS, block_errors, engine_specs, workflow_schema


def test_every_registration_is_derived_from_the_specs():
    assert [step.value for step in RunStep] == list(WORKFLOW_SPECS)
    assert set(TASK_REGISTRY) == set(WORKFLOW_SPECS)
    assert WORKFLOW_SUMMARIES == {name: spec.summary for name, spec in WORKFLOW_SPECS.items()}
    for name, spec in WORKFLOW_SPECS.items():
        assert TASK_REGISTRY[name] is spec.load_task()
        assert spec.qc_checks, name


# Old spelling -> the message it must produce. This is the canonical-name table.
RENAMED = [
    ("probe_timecourse", {"rg_ids": [1]}, "`rg_ids` was renamed `reaction_groups`"),
    ("probe_timecourse", {"reaction_group_ids": [1]}, "`reaction_group_ids` was renamed `reaction_groups`"),
    ("probe_timecourse", {"rg": [1]}, "`rg` was renamed `reaction_groups`"),
    ("probe_timecourse", {"reaction_group": 1}, "`reaction_group` was renamed `reaction_groups`"),
    ("probe_timecourse", {"reaction_groups": [1], "RT_protocol": "MRT"}, "`RT_protocol` was renamed `rt_protocol`"),
    ("probe_timecourse", {"reaction_groups": [1], "engine_options": {"kdeg_initial": 1e-3}},
     "`kdeg_initial` was renamed `initial_kdeg`"),
    ("probe_timecourse", {"reaction_groups": [1], "global_metadata": {"initial_kdeg": 1e-3}},
     "`global_metadata.initial_kdeg` was renamed `engine_options.initial_kdeg`"),
    ("mut_count", {"plugin": "shapemapper", "reaction_group": "1"}, "`reaction_group` was renamed `reaction_groups`"),
    ("mut_count", {"plugin": "shapemapper", "rg_ids": [1]}, "`rg_ids` was renamed `reaction_groups`"),
    ("mut_count", {"plugin": "shapemapper", "samples": ["s"], "threads": 4}, "`threads` was renamed `params.n_proc`"),
    ("mut_count", {"plugin": "shapemapper", "samples": ["s"], "dms_mode": True}, "`dms_mode` was renamed `params.dms_mode`"),
    ("mut_count", {"plugin": "shapemapper", "samples": ["s"], "dry_run": True}, "--dry-run"),
    ("mut_count", {"plugin": "shapemapper", "sample_names": ["s"]}, "`sample_names` was renamed `samples`"),
    ("drop", {"sample_names": ["s"]}, "`sample_names` was renamed `samples`"),
    ("drop", {"sample_name": "s"}, "`sample_name` was renamed `samples`"),
    ("drop", {"samples_yaml": "x.yaml"}, "`samples_yaml` was renamed `samples_file`"),
    ("drop", {"config": "x.yaml"}, "`config` was renamed `samples_file`"),
    ("nmr_kinetic_fit", {"fit_type": "degradation", "reaction_ids": [1]}, "`reaction_ids` was renamed `nmr_reactions`"),
    ("nmr_kinetic_fit", {"fit_type": "degradation", "reactions": [1]}, "`reactions` was renamed `nmr_reactions`"),
    ("nmr_kinetic_fit", {"fit_type": "degradation", "select": [1]}, "`select` was renamed `nmr_reactions`"),
    ("nmr_kinetic_fit", {"fit_type": "degradation", "fit_params": {}}, "`fit_params` was removed"),
    ("tempgrad_fit", {"mode": "arrhenius", "filters": {"temperature_ge": 20}}, "`temperature_ge` was renamed `temperature_min`"),
    ("tempgrad_fit", {"mode": "arrhenius", "filters": {"probe_conc": 0.01}}, "`probe_conc` was renamed `probe_concentration`"),
    ("tempgrad_fit", {"mode": "arrhenius", "filters": {"rg_label": "x"}}, "`rg_label` was renamed `reaction_group`"),
    ("tempgrad_fit", {"mode": "arrhenius", "filters": {"buffer_name": "x"}}, "`buffer_name` was renamed `buffer`"),
    ("tempgrad_fit", {"mode": "arrhenius", "filters": {"species": "dms"}}, "`species` was renamed `substrate`"),
    ("tempgrad_fit", {"mode": "two_state_melt", "engine_options": {"melt_threshold_c": 60}},
     "`melt_threshold_c` was renamed `tempgrad_fit.filters.melt_threshold_c`"),
    ("tempgrad_fit", {"mode": "arrhenius", "series": [{"label": "a", "temperature_c": [1], "rates": [1]}]},
     "`label` was renamed `series_id`"),
    ("tempgrad_fit", {"mode": "arrhenius", "series": [{"temperatures": [1], "rates": [1]}]},
     "`temperatures` was renamed `temperature_c`"),
    ("tempgrad_fit", {"mode": "arrhenius", "use_probe_tc": True}, "`use_probe_tc` was renamed `data_source"),
    ("tempgrad_fit", {"mode": "arrhenius", "group_by": ["probe_conc"]}, "`probe_conc` was renamed `probe_concentration`"),
    ("create", {"construct": {"name": "x"}}, "`construct` was renamed `constructs`"),
    ("create", {"sample": "s.csv"}, "`sample` was renamed `samples`"),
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
    ("tempgrad_fit", {"mode": "arrhenius", "filters": {"subtrate": "dms"}},
     "tempgrad_fit.filters", "Did you mean 'substrate'?"),
    ("nmr_create", {"reactions": [{"reaction_typ": "deg"}]}, "nmr_create.reactions[0]",
     "Did you mean 'reaction_type'?"),
    ("probe_timecourse", {"reaction_groups": [1], "engine_options": {"global_filters": {"r2": 1}}},
     "probe_timecourse.engine_options.global_filters", "unknown key 'r2'"),
    ("nmr_kinetic_fit", {"fit_type": "degradation", "plugin_options": {"kdeg_init": 1}},
     "nmr_kinetic_fit.plugin_options", "This block takes no keys."),
])
def test_unknown_keys_fail_at_any_depth_with_a_suggestion(workflow, block, where, suggestion):
    problems = block_errors(workflow, block)
    assert any(line.startswith(where + ":") and suggestion in line for line in problems), problems


def test_engine_names_are_checked_and_drift_is_fixed():
    assert "Did you mean 'arrhenius_python'" in " ".join(
        block_errors("tempgrad_fit", {"mode": "arrhenius", "engine": "arhenius_python"}))
    assert "not implemented yet" in " ".join(
        block_errors("probe_timecourse", {"reaction_groups": [1], "engine": "ode_fit"}))
    assert "Unknown" not in " ".join(block_errors("drop", {"samples": ["s"], "replace_selection": True}))
    assert block_errors("drop", {"samples": ["s"], "replace_selection": True}) == []
    for workflow, key in [("create", "source"), ("mut_count", "reaction_group_id"),
                          ("probe_timecourse", "filters"), ("tempgrad_fit", "aggregate")]:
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
    assert "probe_timecourse" in listing.output and "python_baseline" in listing.output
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
    assert "  # force_run: false  # bool, default false." in text


def _project(cli_runner, tmp_path):
    root = tmp_path / "proj"
    assert cli_runner.invoke(app, ["init", str(root), "--name", "spec-test"]).exit_code == 0
    return root


def _counts(root):
    conn = sqlite3.connect(root / ".nerd" / "nerd.sqlite")
    try:
        return {table: conn.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
                for table in ("core_tasks", "meta_buffers")}
    finally:
        conn.close()


def test_run_validates_before_doing_anything(cli_runner, tmp_path, monkeypatch):
    root = _project(cli_runner, tmp_path)
    config = root / "typo.yaml"
    config.write_text("run:\n  label: typo\ndrop:\n  sample_names: [s1]\n")
    monkeypatch.setitem(TASK_REGISTRY, "drop", None)  # never reached
    before = _counts(root)
    for extra in ([], ["--detach"]):
        result = cli_runner.invoke(app, ["run", "drop", str(config), *extra])
        assert result.exit_code == 1, result.output
        assert "`sample_names` was renamed `samples`" in result.output
        assert "hint: Run 'nerd describe WORKFLOW'" in result.output
        assert "Traceback" not in result.output
    assert _counts(root) == before
    assert not (root / "outputs" / "typo").exists()
    assert not any((root / "outputs").iterdir())


def test_dry_run_writes_no_rows_and_creates_no_directory(cli_runner, tmp_path):
    root = _project(cli_runner, tmp_path)
    config = root / "meta.yaml"
    config.write_text(
        "run:\n  label: meta\ncreate:\n  buffers:\n    - {name: b1, disp_name: B1, pH: 7, composition: x}\n"
        "  sequencing_runs:\n    - {run_name: R1, date: '240101', sequencer: MiSeq, run_manager: me}\n"
    )
    before = _counts(root)
    result = cli_runner.invoke(app, ["run", "create", str(config), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Dry run: create" in result.output and "B1" in result.output
    as_json = cli_runner.invoke(app, ["run", "create", str(config), "--dry-run", "--json"])
    payload = json.loads(as_json.stdout)
    assert payload["status"] == "dry_run" and payload["counts"]["buffers"] == 1
    assert payload["selection"]["sequencing_runs"] == ["R1"]
    assert _counts(root) == before
    assert not any((root / "outputs").iterdir())
    # The real run then writes; a second dry run reports the cache hit.
    assert cli_runner.invoke(app, ["run", "create", str(config)]).exit_code == 0
    again = json.loads(cli_runner.invoke(app, ["run", "create", str(config), "--dry-run", "--json"]).stdout)
    assert again["cached_task_id"] is not None


def test_dry_run_selects_samples_for_drop(cli_runner, tmp_path):
    root = _project(cli_runner, tmp_path)
    config = root / "drop.yaml"
    config.write_text("run:\n  label: drop\ndrop:\n  samples: [ghost]\n")
    result = cli_runner.invoke(app, ["run", "drop", str(config), "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["selection"] == {"samples": [], "samples_not_found": ["ghost"]}
    assert cli_runner.invoke(app, ["run", "drop", str(config), "--dry-run", "--detach"]).exit_code == 2


class _Boom:
    def exec(self, conn, cfg, verbose=False, dry_run=False):
        raise RuntimeError("boom")


def test_verbose_controls_tracebacks(cli_runner, tmp_path, monkeypatch):
    root = _project(cli_runner, tmp_path)
    config = root / "boom.yaml"
    config.write_text("run:\n  label: boom\ncreate:\n  buffers: [{name: b}]\n")
    monkeypatch.setitem(TASK_REGISTRY, "create", _Boom)
    quiet = cli_runner.invoke(app, ["run", "create", str(config)])
    assert quiet.exit_code == 1
    assert "Run failed: RuntimeError: boom" in quiet.output
    assert "Re-run with --verbose for the traceback." in quiet.output
    assert "Traceback" not in quiet.output
    loud = cli_runner.invoke(app, ["--verbose", "run", "create", str(config)])
    assert loud.exit_code == 1
    assert "Traceback" in loud.output and "boom" in loud.output
    # The run log keeps the traceback either way.
    logs = sorted((root / "outputs" / "run_logs").glob("*.log"))
    assert logs and "Traceback" in logs[0].read_text()


def test_version_flag(cli_runner):
    result = cli_runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == "nerd %s" % nerd.__version__
