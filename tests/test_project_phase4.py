"""Project initialization, discovery, and config UX."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from nerd import specs
from nerd.cli import app
from nerd.configuration import resolve_config
from nerd.project import (
    ContextResolutionError, ProjectConfigError, ProjectContext, load_project,
    validate_project_name,
)
from nerd.store.connect import open_store, read_meta
from nerd.utils.hashing import config_hash

META = (
    "run:\n  label: analysis-01\ncreate:\n"
    "  constructs:\n    - {family: f, name: WT, version: 1, sequence: ACGU, disp_name: wt}\n"
    "  buffers:\n    - {name: bis, pH: 6.5, composition: x, disp_name: buf}\n"
)


def _inputs(root: Path, sql: str):
    conn = open_store(root / ".nerd" / "inputs.sqlite", "inputs", read_only=True)
    try:
        return [tuple(row) for row in conn.execute(sql)]
    finally:
        conn.close()


@pytest.mark.parametrize("name", ["test", "00.5.01.EKC_test", "project with spaces",
                                  "ekc.07.00.000"])
def test_project_identifier_accepts_custom_names(name):
    assert validate_project_name(name) == name


@pytest.mark.parametrize("name", ["", "   ", None, 42])
def test_project_identifier_rejects_empty_or_non_string_names(name):
    with pytest.raises(ProjectConfigError, match="non-empty"):
        validate_project_name(name)


def test_project_identifier_accepts_canonical_name():
    assert validate_project_name("EKC.07.00.000") == "EKC.07.00.000"


def test_init_infers_matching_basename_and_refuses_overwrite(cli_runner, tmp_path):
    root = tmp_path / "EKC.07.00.000"
    first = cli_runner.invoke(app, ["init", str(root), "--json"])
    assert first.exit_code == 0, first.output
    payload = json.loads(first.output)
    assert payload["name"] == "EKC.07.00.000"
    # nerd init makes the owner's (empty) inputs store; a results file waits for a first task.
    inputs = Path(payload["inputs_store"])
    assert inputs == (root / ".nerd" / "inputs.sqlite").resolve() and inputs.is_file()
    meta = read_meta(open_store(inputs, "inputs", read_only=True))
    assert meta["owner"] == "ppl_%s" % payload["owner"]
    assert meta["experiment_id"] == payload["experiment_id"] == load_project(root).project_uuid
    assert not (root / ".nerd" / "results").exists()
    assert Path(payload["output_directory"]).is_dir()
    before = (root / ".nerd" / "experiment.toml").read_text()

    second = cli_runner.invoke(app, ["init", str(root), "--existing"])
    assert second.exit_code == 1
    assert "refusing to overwrite" in second.output.lower()
    assert (root / ".nerd" / "experiment.toml").read_text() == before


def test_experiment_new_is_init(cli_runner, tmp_path):
    root = tmp_path / "EKC.07.00.001"
    result = cli_runner.invoke(app, ["experiment", "new", str(root)])
    assert result.exit_code == 0, result.output
    assert "inputs_store: %s" % (root / ".nerd" / "inputs.sqlite").resolve() in result.output
    assert load_project(root).name == "EKC.07.00.001"


def test_init_infers_any_basename_and_existing_is_explicit(cli_runner, tmp_path):
    root = tmp_path / "research"
    root.mkdir()
    (root / "notes.txt").write_text("preserve me")
    safe = cli_runner.invoke(app, ["init", str(root)])
    assert safe.exit_code == 1
    assert "--existing" in safe.output
    created = cli_runner.invoke(app, ["init", str(root), "--existing"])
    assert created.exit_code == 0, created.output
    assert (root / "notes.txt").read_text() == "preserve me"
    assert load_project(root).name == "research"


def test_init_accepts_custom_name_and_escapes_it_in_toml(cli_runner, tmp_path):
    root = tmp_path / "project"
    custom_name = 'test "quoted" project'
    created = cli_runner.invoke(app, ["init", str(root), "--name", custom_name])
    assert created.exit_code == 0, created.output
    assert load_project(root).name == custom_name


def test_init_rejects_explicit_empty_name(cli_runner, tmp_path):
    created = cli_runner.invoke(app, ["init", str(tmp_path / "project"), "--name", ""])
    assert created.exit_code == 1
    assert "non-empty" in created.output


def test_project_paths_are_root_relative_and_direct_toml_is_supported(cli_runner, tmp_path):
    root = tmp_path / "project"
    result = cli_runner.invoke(app, [
        "init", str(root), "--name", "EKC.07.00.000", "--output-dir", "results",
    ])
    assert result.exit_code == 0, result.output
    project_file = root / ".nerd" / "experiment.toml"
    cfg = load_project(project_file)
    assert cfg.output_dir == (root / "results").resolve()
    assert cfg.inputs_store == (root / ".nerd" / "inputs.sqlite").resolve()
    assert cfg.results_dir == (root / ".nerd" / "results").resolve()
    assert ProjectContext(project=project_file).resolve_project().root == root.resolve()


def test_init_no_longer_takes_a_database_path(cli_runner, tmp_path):
    result = cli_runner.invoke(app, ["init", str(tmp_path / "p"), "--database", "state/x.sqlite"])
    assert result.exit_code == 2
    assert not (tmp_path / "p").exists()


def test_nested_discovery_beats_environment_and_explicit_beats_discovery(cli_runner, tmp_path, monkeypatch):
    discovered = tmp_path / "discovered"
    explicit = tmp_path / "explicit"
    environment = tmp_path / "environment"
    for root, name in ((discovered, "EKC.07.00.000"), (explicit, "ABC.01.02.003"),
                       (environment, "XYZ.98.76.543")):
        result = cli_runner.invoke(app, ["init", str(root), "--name", name])
        assert result.exit_code == 0, result.output
    nested = discovered / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    monkeypatch.setenv("NERD_EXPERIMENT", str(environment))
    assert ProjectContext().resolve_project().root == discovered.resolve()
    assert ProjectContext(project=explicit).resolve_project().root == explicit.resolve()
    monkeypatch.chdir(tmp_path)
    assert ProjectContext().resolve_project().root == environment.resolve()


def test_malformed_nearest_project_is_actionable(tmp_path, monkeypatch):
    root = tmp_path / "bad"
    nested = root / "nested"
    (root / ".nerd").mkdir(parents=True)
    nested.mkdir()
    (root / ".nerd" / "experiment.toml").write_text("[project\nname = 'EKC.07.00.000'")
    monkeypatch.chdir(nested)
    with pytest.raises(ContextResolutionError, match="Malformed TOML"):
        ProjectContext().resolve_project()


def test_yaml_paths_are_config_relative_while_project_paths_are_root_relative(cli_runner, tmp_path, monkeypatch):
    root = tmp_path / "root"
    initialized = cli_runner.invoke(app, ["init", str(root), "--name", "EKC.07.00.000"])
    assert initialized.exit_code == 0, initialized.output
    config_dir = root / "configs"
    config_dir.mkdir()
    samples = config_dir / "samples.csv"
    samples.write_text("sample_name\n")
    source = config_dir / "create.yaml"
    source.write_text("run:\n  label: import-01\ncreate:\n  samples: samples.csv\n")
    nested = root / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    cfg, project = resolve_config(source)
    assert cfg["create"]["samples"] == str(samples.resolve())
    assert cfg["run"]["output_dir"] == str((root / "outputs").resolve())
    assert project.inputs_store == (root / ".nerd" / "inputs.sqlite").resolve()


def test_validate_and_show_are_read_only_and_redact_secrets(cli_runner, tmp_path, monkeypatch):
    root = tmp_path / "uninitialized"
    root.mkdir()
    config = root / "fit.yaml"
    config.write_text(
        "run:\n  label: fit-01\n"
        "executors:\n  local:\n    type: local\n    token: never-print-this\n"
        "tempgrad:\n  mode: arrhenius\n  engine: arrhenius_python\n  data_source: nmr\n"
    )
    monkeypatch.chdir(root)
    validated = cli_runner.invoke(app, ["config", "validate", str(config)])
    assert validated.exit_code == 0, validated.output
    shown = cli_runner.invoke(app, ["config", "show", str(config), "--resolved", "--json"])
    assert shown.exit_code == 0, shown.output
    assert "never-print-this" not in shown.output
    assert "<redacted>" in shown.output
    assert sorted(item.name for item in root.iterdir()) == ["fit.yaml"]


def test_unknown_keys_suggest_correction_and_bad_executor_fails(cli_runner, tmp_path):
    typo = tmp_path / "typo.yaml"
    typo.write_text("run:\n  label: x\nmut_count:\n  plguin: shapemapper\n")
    result = cli_runner.invoke(app, ["config", "validate", str(typo)])
    assert result.exit_code == 1
    assert "Did you mean 'plugin'" in result.output
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "run:\n  label: x\n  executor: missing\n"
        "timecourse:\n  reaction_groups: ['70_3']\n"
    )
    result = cli_runner.invoke(app, ["config", "validate", str(bad)])
    assert result.exit_code == 1
    assert "not defined" in result.output


@pytest.mark.parametrize("old, new", [("probe_timecourse", "timecourse"), ("tempgrad_fit", "tempgrad")])
def test_a_0_2_block_name_is_an_error_naming_its_replacement(cli_runner, tmp_path, old, new):
    config = tmp_path / "old.yaml"
    config.write_text("run:\n  label: x\n%s:\n  mode: arrhenius\n" % old)
    result = cli_runner.invoke(app, ["config", "validate", str(config)])
    assert result.exit_code == 1, result.output
    assert old in result.output and new in result.output
    assert "Traceback" not in result.output


def test_a_drop_block_is_an_error_naming_exclude(cli_runner, tmp_path):
    config = tmp_path / "drop.yaml"
    config.write_text("run:\n  label: x\ndrop:\n  samples: [s1]\n")
    result = cli_runner.invoke(app, ["config", "validate", str(config)])
    assert result.exit_code == 1, result.output
    assert "drop" in result.output and "exclude" in result.output


@pytest.mark.parametrize("workflow", list(specs.WORKFLOW_SPECS))
def test_config_templates_parse_and_validate(cli_runner, tmp_path, workflow):
    output = tmp_path / (workflow + ".yaml")
    generated = cli_runner.invoke(app, [
        "config", "init", workflow, "--output", str(output)
    ])
    assert generated.exit_code == 0, generated.output
    assert isinstance(yaml.safe_load(output.read_text()), dict)
    validated = cli_runner.invoke(app, [
        "config", "validate", str(output), "--workflow", workflow
    ])
    assert validated.exit_code == 0, validated.output


def test_nested_task_list_uses_the_project_without_creating_a_store(cli_runner, tmp_path, monkeypatch):
    root = tmp_path / "project"
    initialized = cli_runner.invoke(app, ["init", str(root), "--name", "EKC.07.00.000"])
    assert initialized.exit_code == 0, initialized.output
    nested = root / "nested" / "deeper"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    listed = cli_runner.invoke(app, ["task", "list"])
    assert listed.exit_code == 0, listed.output
    assert "No tasks found" in listed.output
    assert not (root / ".nerd" / "results").exists()  # reading makes no results file
    assert [p.name for p in nested.iterdir()] == []


def test_runs_from_a_nested_folder_share_the_discovered_project(cli_runner, tmp_path, monkeypatch):
    root = tmp_path / "project"
    initialized = cli_runner.invoke(app, ["init", str(root), "--name", "EKC.07.00.000"])
    assert initialized.exit_code == 0, initialized.output
    config = root / "run.yaml"
    config.write_text(META)
    nested = root / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)

    synchronous = cli_runner.invoke(app, ["create", "samples", str(config)])
    assert synchronous.exit_code == 0, synchronous.output
    again = cli_runner.invoke(app, ["create", "samples", str(config), "--json"])
    assert again.exit_code == 0, again.output
    assert json.loads(again.stdout)["status"] == "cached"

    # Both tasks are recorded in the project's inputs store, and nothing is written in cwd.
    rows = _inputs(root, "SELECT task_name, label FROM core_tasks")
    assert rows == [("create", "analysis-01"), ("create", "analysis-01")]
    assert _inputs(root, "SELECT COUNT(*) FROM constructs") == [(1,)]
    assert [p.name for p in nested.iterdir()] == []


def test_project_executor_rejects_credentials_and_unknown_reference(tmp_path):
    marker = tmp_path / ".nerd" / "experiment.toml"
    marker.parent.mkdir()
    marker.write_text(
        "[experiment]\nname = 'EKC.07.00.000'\ndefault_executor = 'quest'\n"
        "[paths]\noutput = 'outputs'\n"
        "[executors.quest]\ntype = 'ssh_slurm'\nhost = 'quest'\npassword = 'nope'\n"
    )
    with pytest.raises(ProjectConfigError, match="must not contain credentials"):
        load_project(marker)
    marker.write_text(
        "[experiment]\nname = 'EKC.07.00.000'\ndefault_executor = 'missing'\n"
        "[paths]\noutput = 'outputs'\n"
    )
    with pytest.raises(ProjectConfigError, match="not defined"):
        load_project(marker)


def test_project_identity_and_location_do_not_change_scientific_config_hash(cli_runner, tmp_path):
    roots = [tmp_path / "one", tmp_path / "two"]
    names = ["EKC.07.00.000", "ABC.01.02.003"]
    for root, name in zip(roots, names):
        initialized = cli_runner.invoke(app, ["init", str(root), "--name", name])
        assert initialized.exit_code == 0, initialized.output
    source = tmp_path / "fit.yaml"
    source.write_text(
        "run:\n  label: fit-01\n"
        "tempgrad:\n  mode: arrhenius\n  data_source: nmr\n"
    )
    first, _ = resolve_config(source, context=ProjectContext(project=roots[0]))
    second, _ = resolve_config(source, context=ProjectContext(project=roots[1]))
    assert first["run"]["output_dir"] != second["run"]["output_dir"]
    assert config_hash(first, length=64) == config_hash(second, length=64)


def test_analysis_yaml_cannot_redefine_project_identity(cli_runner, tmp_path):
    root = tmp_path / "root"
    initialized = cli_runner.invoke(app, ["init", str(root), "--name", "EKC.07.00.000"])
    assert initialized.exit_code == 0, initialized.output
    source = root / "bad.yaml"
    source.write_text(
        "project_name: ABC.01.02.003\nrun:\n  label: fit-01\n"
        "tempgrad:\n  mode: arrhenius\n"
    )
    result = cli_runner.invoke(app, ["config", "validate", str(source), "--experiment", str(root)])
    assert result.exit_code == 1
    assert "must not redefine experiment identity" in result.output
