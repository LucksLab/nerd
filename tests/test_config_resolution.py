"""Config and path resolution: config-relative paths, and which project a config runs in."""

import json

import pytest

from nerd.cli import app
from nerd.configuration import resolve_config
from nerd.project import ContextResolutionError, ProjectContext
from nerd.tasks.session import open_session
from nerd.utils.config import load_config
from nerd.utils.hashing import config_hash

META = (
    "run:\n  label: relative\n  output_dir: relative-output\ncreate:\n"
    "  buffers:\n    - {name: bis, pH: 6.5, composition: x, disp_name: buf}\n"
)


def test_load_config_resolves_paths_relative_to_source(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "run:\n  label: relative\n  output_dir: relative-output\n"
        "create:\n  samples: data/samples.csv\n"
    )

    loaded = load_config(config_path)

    assert loaded.source_path == config_path.resolve()
    assert loaded.base_dir == tmp_path.resolve()
    assert loaded["run"]["output_dir"] == str((tmp_path / "relative-output").resolve())
    assert loaded["create"]["samples"] == str((tmp_path / "data/samples.csv").resolve())
    assert config_hash(loaded) == config_hash(
        {
            "run": {"label": "relative", "output_dir": "relative-output"},
            "create": {"samples": "data/samples.csv"},
        }
    )


def test_run_outside_a_project_is_refused(cli_runner, tmp_path, monkeypatch):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "config.yaml"
    config_path.write_text(META)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NERD_EXPERIMENT", raising=False)

    (config_dir / "step.yaml").write_text("run:\n  label: x\nmut_count:\n  missing_only: true\n")
    for command in (["create", "samples", str(config_path), "--dry-run"], ["create", "samples", str(config_path)],
                    ["run", "mut_count", str(config_dir / "step.yaml"), "--detach"],
                    ["run", "mut_count", str(config_dir / "step.yaml")], ["run", "mut_count", "--missing"]):
        result = cli_runner.invoke(app, command)
        assert result.exit_code == 1, (command, result.output)
        assert "No NERD experiment found" in result.output
        assert "--experiment" in result.output
        assert "Traceback" not in result.output
        assert not (config_dir / "relative-output").exists()
    assert not list(tmp_path.rglob("*.sqlite"))


def test_run_output_dir_resolves_against_the_config_not_the_cwd(cli_runner, tmp_path, monkeypatch):
    root = tmp_path / "proj"
    assert cli_runner.invoke(app, ["init", str(root)]).exit_code == 0
    config_dir = root / "configs"
    config_dir.mkdir()
    config_path = config_dir / "config.yaml"
    config_path.write_text(META)
    invocation_dir = tmp_path / "invocation"
    invocation_dir.mkdir()
    monkeypatch.chdir(invocation_dir)

    result = cli_runner.invoke(app, ["create", "samples", str(config_path), "--json"])

    assert result.exit_code == 0, result.output
    config_output = config_dir / "relative-output"
    assert (config_output / "run_logs").is_dir()
    assert json.loads(result.stdout)["log_path"].startswith(str(config_output.resolve()))
    assert not (invocation_dir / "relative-output").exists()
    assert list(invocation_dir.iterdir()) == []


def test_a_session_for_a_config_outside_a_project_is_refused(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("run:\n  output_dir: scheduler-output\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NERD_EXPERIMENT", raising=False)
    with pytest.raises(ContextResolutionError, match="No NERD experiment found"):
        open_session(config_path=config_path)
    assert not (tmp_path / "scheduler-output").exists()


def test_config_inside_project_selects_that_project_from_any_cwd(cli_runner, tmp_path, monkeypatch):
    root = tmp_path / "proj"
    assert cli_runner.invoke(app, ["init", str(root), "--name", "demo"]).exit_code == 0
    config_path = root / "configs" / "c.yaml"
    config_path.parent.mkdir()
    config_path.write_text("run:\n  label: x\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    assert ProjectContext().resolve_project(config_path=config_path).root == root.resolve()
    cfg, project = resolve_config(config_path)
    assert project.root == root.resolve()
    assert cfg["run"]["output_dir"] == str((root / "outputs").resolve())
    session = open_session(config_path=config_path)
    assert session.root == root.resolve()
    assert session.inputs_store == (root / ".nerd" / "inputs.sqlite").resolve()
    session.close()


def test_config_project_and_cwd_project_must_agree(cli_runner, tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        assert cli_runner.invoke(app, ["init", str(root)]).exit_code == 0
    config_path = first / "c.yaml"
    config_path.write_text("run:\n  label: x\ncreate:\n  samples: s.csv\n")
    monkeypatch.chdir(second)

    with pytest.raises(ContextResolutionError, match="belongs to experiment 'first'.*experiment 'second'"):
        ProjectContext().resolve_project(config_path=config_path)
    result = cli_runner.invoke(app, ["create", "samples", str(config_path)])
    assert result.exit_code == 1
    assert "belongs to experiment 'first'" in result.output
    # An explicit --project settles the choice.
    assert ProjectContext(project=first).resolve_project(config_path=config_path).root == first.resolve()


def test_config_show_resolved_lists_yaml_sheet_and_trace_paths(cli_runner, tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    sheets = configs / "to_import"
    sheets.mkdir(parents=True)
    (sheets / "samples.csv").write_text(
        "sample_name,fq_dir,r1_file,r2_file,reaction_group,temperature,replicate,"
        "reaction_time,probe,probe_concentration,rt_protocol,treated,buffer,construct,done_by\n"
        "s1,../../fastq,a.fq,b.fq,rg,25,1,30,dms,0.01,MRT,1,buf,wt,EKC\n"
    )
    (tmp_path / "fastq").mkdir()
    for name in ("a.fq", "b.fq"):
        (tmp_path / "fastq" / name).write_text("")
    create = configs / "create.yaml"
    create.write_text("run:\n  label: x\ncreate:\n  samples: to_import/samples.csv\n")
    nmr = configs / "nmr.yaml"
    nmr.write_text(
        "run:\n  label: x\nnmr_create:\n  reactions:\n    - kinetic_data_dir: runs/a\n"
        "      trace_files:\n        decay_trace: ../data/a.csv\n"
        "        peak_trace:\n          path: ../data/b.csv\n"
    )
    monkeypatch.chdir(tmp_path)  # outside any project: show still works
    monkeypatch.delenv("NERD_EXPERIMENT", raising=False)

    result = cli_runner.invoke(app, ["config", "show", str(create), "--resolved", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    paths = payload["resolved_input_paths"]
    assert paths["create.samples"] == str((sheets / "samples.csv").resolve())
    # A sheet's fq_dir resolves against the sheet (two levels up here), not the YAML or the cwd.
    assert paths["create.samples[samples.csv row 2].fq_dir"] == str((tmp_path / "fastq").resolve())
    assert payload["inputs_store"] is None  # no project, so no store

    loaded = load_config(nmr)
    from nerd.configuration import _collect_paths
    paths = _collect_paths(loaded, "nmr_create")
    assert paths["nmr_create.reactions[0].trace_files.decay_trace"] == str((tmp_path / "data/a.csv").resolve())
    assert paths["nmr_create.reactions[0].trace_files.peak_trace.path"] == str((tmp_path / "data/b.csv").resolve())


def test_config_show_resolved_names_the_store_files_in_a_project(cli_runner, tmp_path):
    root = tmp_path / "proj"
    assert cli_runner.invoke(app, ["init", str(root)]).exit_code == 0
    config = root / "fit.yaml"
    config.write_text("run:\n  label: x\ntempgrad:\n  mode: arrhenius\n  data_source: nmr\n")
    result = cli_runner.invoke(app, ["config", "show", str(config), "--resolved"])
    assert result.exit_code == 0, result.output
    assert "inputs_store: %s" % (root / ".nerd" / "inputs.sqlite").resolve() in result.output
    assert "results_file: %s" % (root / ".nerd" / "results").resolve() in result.output
    assert "workflow: tempgrad" in result.output


def test_config_validate_outside_a_project_reports_search_roots(cli_runner, tmp_path, monkeypatch):
    config = tmp_path / "fit.yaml"
    config.write_text("run:\n  label: x\nnmr_kinetic_fit:\n  fit_type: degradation\n  search_roots: [../data]\n")
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(app, ["config", "validate", str(config)])
    assert result.exit_code == 1
    assert "search_roots is no longer supported" in result.output
