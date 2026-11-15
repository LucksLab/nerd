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
    (fake / ".nerd" / "project.toml").write_text((source / ".nerd" / "project.toml").read_text())
    (fake / ".nerd" / "nerd.sqlite").write_text("")
    (fake / "outputs" / "x").mkdir(parents=True)
    (fake / "02_nmr_kinetics" / "nmr_deg_kinetics").mkdir(parents=True)
    (fake / "02_nmr_kinetics" / "fit_deg.yaml").write_text("run: {}\n")
    (fake / "demo_data" / "probe_data").mkdir(parents=True)
    monkeypatch.setattr(demo_module, "source_demo", lambda: fake)

    target = tmp_path / "copy"
    result = cli_runner.invoke(app, ["demo", str(target)])

    assert result.exit_code == 0, result.output
    assert load_project(target).name == "nerd-demo"
    assert (target / "02_nmr_kinetics" / "fit_deg.yaml").is_file()
    assert (target / "demo_data" / "probe_data").is_dir()
    assert not (target / ".nerd" / "nerd.sqlite").exists()
    assert not (target / "outputs").exists()
    assert not (target / "02_nmr_kinetics" / "nmr_deg_kinetics").exists()
    assert "nerd run create 01_create_samples/configs/create_meta.yaml" in result.output

    again = cli_runner.invoke(app, ["demo", str(target)])
    assert again.exit_code == 1
    assert "already exists and is not empty" in again.output


def test_demo_without_checkout_prints_clone_hint(cli_runner, tmp_path, monkeypatch):
    monkeypatch.setattr(demo_module, "source_demo", lambda: None)
    result = cli_runner.invoke(app, ["demo", str(tmp_path / "d")])
    assert result.exit_code == 1
    assert "git clone https://github.com/LucksLab/nerd.git" in result.output
    assert not (tmp_path / "d").exists()
