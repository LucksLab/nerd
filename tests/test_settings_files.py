"""The user config and lab.toml: where they live, strict keys, and atomic TOML writing."""

from __future__ import annotations

import os
from pathlib import Path
import pwd
import tomllib

import pytest

from nerd.settings.errors import SettingsError, SettingsFileUnavailable
from nerd.settings.lab import init_lab, load_lab
from nerd.settings.tomlio import atomic_write_text, dumps, write_toml
from nerd.settings.user import (
    RecentProject, UserConfig, load_user_config, remember_project, save_user_config,
    user_config_path,
)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# ------------------------------------------------------------------ isolation

def test_tests_never_see_the_real_user_config():
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    path = user_config_path()
    assert real_home not in path.parents, path
    assert os.environ["NERD_CONFIG"] == str(path)


def test_user_config_location_order(tmp_path):
    env = {"NERD_CONFIG": str(tmp_path / "a.toml"), "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
           "HOME": str(tmp_path / "home")}
    assert user_config_path(env) == tmp_path / "a.toml"
    del env["NERD_CONFIG"]
    assert user_config_path(env) == tmp_path / "xdg" / "nerd" / "config.toml"
    del env["XDG_CONFIG_HOME"]
    assert user_config_path(env) == tmp_path / "home" / ".config" / "nerd" / "config.toml"


# ------------------------------------------------------------------ user config

def test_missing_user_config_is_empty_and_not_created(settings_home):
    config = load_user_config()
    assert not config.exists and config.netid is None and config.recent_projects == []
    assert not settings_home.exists()


def test_user_config_round_trips(settings_home, tmp_path):
    config = UserConfig(path=settings_home, name="Ada Lovelace", netid="abc123",
                        lab_path=tmp_path / "lab",
                        executors={"quest": {"host": "quest-nerd", "resources": {"memory": "64G"}}},
                        recent_projects=[RecentProject(path="/p", name="P", opened_at="t")])
    save_user_config(config)
    loaded = load_user_config()
    assert loaded.exists and loaded.name == "Ada Lovelace" and loaded.netid == "abc123"
    assert loaded.lab_path == tmp_path / "lab"
    assert loaded.executors == {"quest": {"host": "quest-nerd", "resources": {"memory": "64G"}}}
    assert loaded.recent_projects[0].to_dict() == {"path": "/p", "name": "P", "opened_at": "t"}
    assert settings_home.read_text().startswith("# nerd user config")


def test_relative_lab_path_resolves_against_the_config_file(settings_home):
    write(settings_home, '[lab]\npath = "../lab"\n')
    assert load_user_config().lab_path == (settings_home.parent.parent / "lab").resolve()


@pytest.mark.parametrize(("body", "message"), [
    ('[user]\nnmae = "x"\n', "unknown key 'nmae'. Did you mean 'name'"),
    ('[usr]\nname = "x"\n', "Did you mean 'user'"),
    ('[qc.mut_count.read_depth_min]\nwarn = 1\n', "belongs in lab.toml or .nerd/experiment.toml"),
    ('[executors.quest]\npartition = "x"\n', "is shared by the lab"),
    ('[executors.quest]\nhots = "x"\n', "Did you mean 'host'"),
    ('[executors.quest]\npassword = "x"\n', "credentials never go in nerd files"),
    ('[executors.quest.resources]\nmemroy = "1G"\n', "Did you mean 'memory'"),
    ('[user]\nnetid = "ABC 123"\n', "is not a NetID"),
    ('[lab]\nname = "Lucks"\n', "lives in the lab's lab.toml"),
    ('[[recent_experiments]]\nname = "x"\n', "path must be a non-empty string"),
    ('[user\n', "Malformed TOML"),
])
def test_user_config_errors_are_one_line_and_actionable(settings_home, body, message):
    write(settings_home, body)
    with pytest.raises(SettingsError, match=message) as info:
        load_user_config()
    assert "\n" not in str(info.value)
    assert str(settings_home) in str(info.value)
    assert info.value.hint


def test_remember_project_keeps_one_entry_per_project_newest_first(settings_home, tmp_path):
    for name in ("a", "b", "a"):
        remember_project(tmp_path / name, name=name, project_uuid=None, now=name)
    assert [p.name for p in load_user_config().recent_projects] == ["a", "b"]
    remember_project(tmp_path / "moved", name="b", project_uuid="exp_x", now="1")
    remember_project(tmp_path / "moved2", name="b", project_uuid="exp_x", now="2")
    paths = [Path(p.path).name for p in load_user_config().recent_projects]
    assert paths == ["moved2", "a", "b"]


# ------------------------------------------------------------------ lab.toml

def test_lab_init_creates_the_layout_and_refuses_twice(tmp_path):
    lab = init_lab(tmp_path / "lab", name="Lucks Lab", created_by="abc123", now="t")
    for folder in ("constructs", "buffers", "additives", "probes", "people"):
        assert (tmp_path / "lab" / "registry" / folder).is_dir()
    assert (tmp_path / "lab" / "saved").is_dir()
    assert (lab.name, lab.created_by, lab.created_at) == ("Lucks Lab", "abc123", "t")
    text = (tmp_path / "lab" / "lab.toml").read_text()
    assert "# [executors.quest]" in text  # commented examples
    with pytest.raises(SettingsError, match="refusing to overwrite") as info:
        init_lab(tmp_path / "lab", name="Again")
    assert "nerd lab join" in info.value.hint


def test_lab_toml_examples_in_the_template_are_valid_when_uncommented(tmp_path):
    init_lab(tmp_path / "lab", name="L")
    text = (tmp_path / "lab" / "lab.toml").read_text()
    lines = [line[2:] if line.startswith("# [") or (line.startswith("# ") and "=" in line)
             else line for line in text.splitlines()]
    (tmp_path / "lab" / "lab.toml").write_text("\n".join(lines) + "\n")
    lab = load_lab(tmp_path / "lab")
    assert lab.executors["quest"]["account"] == "b1044"
    assert lab.qc["mut_count"]["read_depth_median"] == {"warn": 1000.0, "fail": 100.0}
    assert lab.defaults["mut_count"]["params"] == {"dms_mode": True}


@pytest.mark.parametrize(("body", "message"), [
    ('[executors.quest]\nnetid = "abc123"\n', "is personal"),
    ('[exectors.quest]\ntype = "ssh_slurm"\n', "Did you mean 'executors'"),
    ('[executors.quest]\nruntime = "singularity"\n', "spelled `container_runtime`"),
    ('[executors.quest]\npreset = "qeust"\n', "unknown preset 'qeust'"),
    ('[executors.quest]\nport = "22"\n', "must be an integer"),
    ('[qc.mutcount.read_depth_min]\nwarn = 1\n', "Did you mean 'mut_count'"),
    ('[qc.mut_count.read_depth]\nwarn = 1\n', "unknown check"),
    ('[defaults.mut_count]\nplugn = "x"\n', "Did you mean 'plugin'"),
    ('[user]\nname = "x"\n', "is personal"),
])
def test_lab_toml_errors_are_actionable(tmp_path, body, message):
    write(tmp_path / "lab" / "lab.toml", '[lab]\nname = "L"\n\n' + body)
    with pytest.raises(SettingsError, match=message):
        load_lab(tmp_path / "lab")


def test_lab_needs_a_name_and_a_lab_toml(tmp_path):
    write(tmp_path / "lab" / "lab.toml", "[lab]\n")
    with pytest.raises(SettingsError, match=r"\[lab\].name is required"):
        load_lab(tmp_path / "lab")
    with pytest.raises(SettingsFileUnavailable, match="does not exist") as info:
        load_lab(tmp_path / "nowhere")
    assert "nerd lab init" in info.value.hint
    (tmp_path / "empty").mkdir()
    with pytest.raises(SettingsFileUnavailable, match="not a nerd lab folder"):
        load_lab(tmp_path / "empty")


def test_defaults_may_leave_out_required_keys(tmp_path):
    write(tmp_path / "lab" / "lab.toml", '[lab]\nname = "L"\n\n'
          "[defaults.timecourse]\nengine = \"python_baseline\"\n"
          "[defaults.tempgrad]\nengine = \"arrhenius_python\"\n")
    lab = load_lab(tmp_path / "lab")
    assert set(lab.defaults) == {"timecourse", "tempgrad"}


def test_defaults_under_a_0_2_workflow_name_name_the_new_one(tmp_path):
    write(tmp_path / "lab" / "lab.toml", '[lab]\nname = "L"\n\n'
          "[defaults.probe_timecourse]\nengine = \"python_baseline\"\n")
    with pytest.raises(SettingsError, match="Did you mean 'timecourse'"):
        load_lab(tmp_path / "lab")


# ------------------------------------------------------------------ TOML writing

def test_dumps_round_trips_tables_arrays_and_scalars():
    data = {
        "user": {"name": 'Ada "the first" Lovelace', "netid": "abc123"},
        "flag": True, "n": 3, "x": 5e-05, "whole": 2.0, "list": ["a", "b"],
        "executors": {"quest": {"host": "q", "resources": {"cpus": 8}},
                      "with space": {"type": "local"}},
        "empty": {},
        "recent_experiments": [{"path": "/a", "name": "A"}, {"path": "/b"}],
        "dropped": None,
    }
    parsed = tomllib.loads(dumps(data))
    expected = dict(data)
    del expected["dropped"]
    assert parsed == expected


def test_write_toml_is_atomic_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "deep" / "config.toml"
    write_toml(target, {"a": {"b": 1}}, header="hello\nworld")
    assert target.read_text().startswith("# hello\n# world\n")
    assert tomllib.loads(target.read_text()) == {"a": {"b": 1}}
    write_toml(target, {"a": {"b": 2}})
    assert tomllib.loads(target.read_text()) == {"a": {"b": 2}}
    assert sorted(p.name for p in target.parent.iterdir()) == ["config.toml"]


def test_failed_atomic_write_keeps_the_old_file(tmp_path, monkeypatch):
    target = tmp_path / "x.toml"
    target.write_text("old = 1\n")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(target, "new = 2\n")
    assert target.read_text() == "old = 1\n"
    assert [p.name for p in tmp_path.iterdir()] == ["x.toml"]


def test_write_toml_refuses_values_toml_cannot_hold(tmp_path):
    with pytest.raises(SettingsError, match="Cannot write"):
        write_toml(tmp_path / "x.toml", {"a": object()})
    assert not (tmp_path / "x.toml").exists()
