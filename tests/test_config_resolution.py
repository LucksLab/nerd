"""Characterize current config/path resolution before project-aware resolution."""

from pathlib import Path

import pytest

from nerd.cli import _scheduler_connection, app
from nerd.configuration import resolve_config
from nerd.project import ContextResolutionError, ProjectContext
from nerd.pipeline.tasks import TASK_REGISTRY
from nerd.utils.config import load_config
from nerd.utils.hashing import config_hash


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


def test_run_outside_a_project_is_refused_without_db(cli_runner, tmp_path, monkeypatch):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "run:\n  label: relative\n  output_dir: relative-output\ncreate:\n  buffers: [{name: b}]\n"
    )
    monkeypatch.chdir(tmp_path)

    for extra in ([], ["--detach"]):
        result = cli_runner.invoke(app, ["run", "create", str(config_path), *extra])
        assert result.exit_code == 1, result.output
        assert (
            "No nerd project found for %s; run `nerd init` or pass --db." % config_path.resolve()
        ) in result.output
    assert not (config_dir / "relative-output").exists()
    assert not list(tmp_path.rglob("*.sqlite"))


def test_run_with_db_outside_a_project_resolves_output_from_config(
    cli_runner, tmp_path, monkeypatch
):
    invocation_dir = tmp_path / "invocation"
    config_dir = tmp_path / "configs"
    invocation_dir.mkdir()
    config_dir.mkdir()
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "run:\n  label: relative\n  output_dir: relative-output\n"
        "create:\n  buffers: [{name: b}]\n"
    )
    observed = {}

    class RecordingTask:
        def exec(self, conn, cfg, verbose=False):
            observed["db"] = Path(
                conn.execute("PRAGMA database_list").fetchone()[2]
            ).resolve()
            observed["output_dir"] = cfg["run"]["output_dir"]

    monkeypatch.setitem(TASK_REGISTRY, "create", RecordingTask)
    monkeypatch.chdir(invocation_dir)
    db_path = tmp_path / "state" / "explicit.sqlite"

    result = cli_runner.invoke(app, ["--db", str(db_path), "run", "create", str(config_path)])

    config_output = config_dir / "relative-output"
    assert result.exit_code == 0, result.output
    assert observed == {
        "db": db_path.resolve(),
        "output_dir": str(config_output.resolve()),
    }
    assert (config_output / "run_logs").is_dir()
    assert not (invocation_dir / "relative-output").exists()


def test_scheduler_connection_for_config_outside_project_is_refused(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("run:\n  output_dir: scheduler-output\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ContextResolutionError, match="No nerd project found for"):
        _scheduler_connection(config_path)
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

    assert ProjectContext().resolve_database(config_path=config_path) == (
        root / ".nerd" / "nerd.sqlite"
    ).resolve()
    cfg, project = resolve_config(config_path)
    assert project.root == root.resolve()
    assert cfg["run"]["output_dir"] == str((root / "outputs").resolve())


def test_config_project_and_cwd_project_must_agree(cli_runner, tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        assert cli_runner.invoke(app, ["init", str(root)]).exit_code == 0
    config_path = first / "c.yaml"
    config_path.write_text("run:\n  label: x\ncreate:\n  samples: s.csv\n")
    monkeypatch.chdir(second)

    with pytest.raises(ContextResolutionError, match="belongs to project 'first'.*project 'second'"):
        ProjectContext().resolve_database(config_path=config_path)
    result = cli_runner.invoke(app, ["run", "create", str(config_path)])
    assert result.exit_code == 1
    assert "belongs to project 'first'" in result.output
    # An explicit --project settles the choice.
    assert ProjectContext(project=first).resolve_database(config_path=config_path) == (
        first / ".nerd" / "nerd.sqlite"
    ).resolve()


def test_config_show_resolved_lists_yaml_sheet_and_trace_paths(cli_runner, tmp_path, monkeypatch):
    import json

    configs = tmp_path / "configs"
    sheets = configs / "to_import"
    sheets.mkdir(parents=True)
    (sheets / "samples.csv").write_text(
        "sample_name,fq_dir,r1_file,r2_file,reaction_group,temperature,replicate,"
        "reaction_time,probe,probe_concentration,rt_protocol,treated,buffer,construct,done_by\n"
        "s1,../../fastq,a.fq,b.fq,rg,25,1,30,dms,0.01,MRT,1,buf,wt,EKC\n"
    )
    # config validation now checks the sheet's rows, so its FASTQs must exist.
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

    result = cli_runner.invoke(app, ["config", "show", str(create), "--resolved", "--json"])
    assert result.exit_code == 0, result.output
    paths = json.loads(result.output)["resolved_input_paths"]
    assert paths["create.samples"] == str((sheets / "samples.csv").resolve())
    assert paths["create.samples[samples.csv row 2].fq_dir"] == str((tmp_path / "fastq").resolve())

    loaded = load_config(nmr)
    from nerd.configuration import _collect_paths
    paths = _collect_paths(loaded, "nmr_create")
    assert paths["nmr_create.reactions[0].trace_files.decay_trace"] == str((tmp_path / "data/a.csv").resolve())
    assert paths["nmr_create.reactions[0].trace_files.peak_trace.path"] == str((tmp_path / "data/b.csv").resolve())


def test_config_validate_outside_a_project_reports_search_roots(cli_runner, tmp_path, monkeypatch):
    config = tmp_path / "fit.yaml"
    config.write_text("run:\n  label: x\nnmr_kinetic_fit:\n  fit_type: degradation\n  search_roots: [../data]\n")
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(app, ["config", "validate", str(config)])
    assert result.exit_code == 1
    assert "search_roots is no longer supported" in result.output
