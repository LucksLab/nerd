"""nerd demo copies demo inputs from the source checkout."""

from nerd import demo as demo_module
from nerd.cli import app
from nerd.project import load_project


def test_demo_copies_inputs_but_not_outputs(cli_runner, tmp_path, monkeypatch):
    source = demo_module.source_demo()
    assert source is not None  # tests run from a checkout
    # Simulate leftovers from running the demo in place.
    fake = tmp_path / "fake_demo"
    (fake / ".nerd").mkdir(parents=True)
    (fake / ".nerd" / "experiment.toml").write_text((source / ".nerd" / "experiment.toml").read_text())
    (fake / ".nerd" / "nerd.sqlite").write_text("")
    (fake / "outputs" / "x").mkdir(parents=True)
    (fake / "02_nmr_kinetics" / "nmr_deg_kinetics").mkdir(parents=True)
    (fake / "02_nmr_kinetics" / "fit_deg.yaml").write_text("run: {}\n")
    (fake / "demo_data" / "probe_data").mkdir(parents=True)
    monkeypatch.setattr(demo_module, "source_demo", lambda: fake)

    target = tmp_path / "copy"
    result = cli_runner.invoke(app, ["demo", str(target)])

    assert result.exit_code == 0, result.output
    # The copy is a new 0.3 project: owned by you, with its own UUID and an empty inputs store.
    project = load_project(target)
    assert project.name == "nerd-demo"
    assert project.owner and project.project_uuid and project.project_uuid.startswith("exp_")
    assert (target / ".nerd" / "inputs.sqlite").is_file()
    assert not (target / ".nerd" / "nerd.sqlite").exists()
    assert (target / "02_nmr_kinetics" / "fit_deg.yaml").is_file()
    assert (target / "demo_data" / "probe_data").is_dir()
    # Outputs of an earlier run are not copied (the output folder itself is the new project's).
    assert not (target / "outputs" / "x").exists()
    assert not (target / "02_nmr_kinetics" / "nmr_deg_kinetics").exists()
    assert "nerd create samples 01_create_samples/configs/create_meta.yaml" in result.output
    assert "nerd run timecourse 05_probe_tc_kinetics/config.yaml" in result.output
    assert "run probe_timecourse" not in result.output and "run tempgrad_fit" not in result.output

    again = cli_runner.invoke(app, ["demo", str(target)])
    assert again.exit_code == 1
    assert "already exists and is not empty" in again.output


def test_demo_without_checkout_prints_clone_hint(cli_runner, tmp_path, monkeypatch):
    monkeypatch.setattr(demo_module, "source_demo", lambda: None)
    result = cli_runner.invoke(app, ["demo", str(tmp_path / "d")])
    assert result.exit_code == 1
    assert "git clone https://github.com/LucksLab/nerd.git" in result.output
    assert not (tmp_path / "d").exists()
