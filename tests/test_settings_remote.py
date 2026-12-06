"""The pieces under the wizards: ~/.ssh/config, remote probes, executor plans, TOML splicing."""

from __future__ import annotations

import stat

import pytest
import tomllib

from nerd.settings import services
from nerd.settings.errors import LabWriteNotConfirmed, SettingsError
from nerd.settings.executors import ExecutorAnswers, plan_executor, save_executor
from nerd.settings.remote import make_dirs, parse_module_avail, preamble_module, singularity_modules, try_ssh
from nerd.settings.sshconfig import (
    QUEST_LOGIN, aliases_reaching, all_aliases, append_host_block, free_alias, quest_host_block,
    read_host_entries, validate_alias,
)
from nerd.settings.tomlio import replace_table
from tests.prompt_helpers import FakeCluster

SSH_CONFIG = """\
Host *
  ServerAliveInterval 30

Host quest-nu nu
  HostName login.quest.northwestern.edu
  User abc123

Host github.com
  User git

Match host foo
  User nobody
"""


# ------------------------------------------------------------------ ~/.ssh/config

def test_read_host_entries_and_find_quest_aliases(tmp_path):
    path = tmp_path / "config"
    path.write_text(SSH_CONFIG)
    entries = read_host_entries(path)
    assert all_aliases(entries) == ["quest-nu", "nu", "github.com"]
    assert aliases_reaching(QUEST_LOGIN, entries) == ["quest-nu", "nu"]
    assert free_alias(entries, "quest") == "quest"
    path.write_text(SSH_CONFIG + "\nHost quest\n  HostName example.org\n")
    assert free_alias(read_host_entries(path), "quest") == "quest-nerd"
    assert read_host_entries(tmp_path / "missing") == []


def test_append_host_block_adds_once_with_private_permissions(tmp_path):
    path = tmp_path / ".ssh" / "config"
    block = quest_host_block("abc123")
    assert block.splitlines()[0] == "Host quest"
    assert "User abc123" in block and "ControlPersist" in block
    append_host_block(block, path)
    text = path.read_text()
    assert text.startswith("# Added by nerd setup.") and "Host quest" in text
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    with pytest.raises(SettingsError, match="already has a Host quest"):
        append_host_block(block, path)
    assert path.read_text() == text


def test_append_host_block_keeps_what_was_there(tmp_path):
    path = tmp_path / "config"
    path.write_text(SSH_CONFIG.rstrip("\n"))
    append_host_block(quest_host_block("abc123", alias="quest"), path)
    assert path.read_text().startswith(SSH_CONFIG.rstrip("\n") + "\n")
    assert aliases_reaching(QUEST_LOGIN, read_host_entries(path)) == ["quest-nu", "nu", "quest"]


def test_validate_alias_refuses_spaces_and_wildcards():
    assert validate_alias(" quest ") == "quest"
    for bad in ("two words", "quest*", ""):
        with pytest.raises(SettingsError):
            validate_alias(bad)


# ------------------------------------------------------------------ remote probes

def test_parse_module_avail_newest_first():
    text = ("/hpc/lmod/Core:\nsingularity/3.8.1\nsingularityce/4.3.1-gcc-8.5.0(default)\n"
            "apptainer/1.1.9\nsingularity/3.11.0\nnot-a-module\n")
    assert parse_module_avail(text) == ["singularityce/4.3.1-gcc-8.5.0", "singularity/3.11.0",
                                        "singularity/3.8.1", "apptainer/1.1.9"]
    assert parse_module_avail("") == []
    assert preamble_module(["module purge", "module load singularity/3.8.1"]) == "singularity/3.8.1"
    assert preamble_module(None) is None


def test_probes_use_the_runner_and_never_a_real_ssh():
    cluster = FakeCluster(ssh_ok=False, modules="")
    failed = try_ssh("quest", runner_factory=cluster.factory)
    assert not failed["ok"] and "Permission denied" in failed["message"]
    assert "ssh quest" in failed["hint"]
    found = singularity_modules("quest", fallback="singularityce/4.3.1-gcc-8.5.0",
                                runner_factory=cluster.factory)
    assert found["source"] == "preset" and found["default"] == "singularityce/4.3.1-gcc-8.5.0"
    cluster.dirs_ok = False
    made = make_dirs("quest", ["/scratch/abc123/a b"], runner_factory=cluster.factory)
    assert not made["ok"] and "/scratch/<netid>" in made["hint"]
    assert "'/scratch/abc123/a b'" in cluster.commands()[-1]
    assert {host for host, _ in cluster.calls} == {"quest"}


# ------------------------------------------------------------------ executor plans

@pytest.fixture
def lab_settings(tmp_path, settings_home):
    root = tmp_path / "lab"
    services.lab_init(root, name="Lab")
    path = root / "lab.toml"
    path.write_text(path.read_text() + '\n[executors.quest]\npreset = "quest"\naccount = "b1044"\n')
    services.setup_user(name="Ada Lovelace", netid="abc123", lab=root)
    return services.settings_for(None)


def test_plan_sorts_shared_and_personal_fields(lab_settings):
    answers = ExecutorAnswers(ssh_host="quest", netid="abc123", account="b9999", partition="long",
                              module="singularity/3.8.1", cpus=16,
                              remote_base_dir="/scratch/abc123/nerd-runs")
    plan = plan_executor("quest", answers, settings=lab_settings)
    assert plan.scope == "lab" and not plan.new
    assert plan.shared == {"partition": "long", "preamble": ["module load singularity/3.8.1"]}
    # The executor exists, so a different account and resources are yours; the
    # NetID and the folder equal what nerd already resolves, so they are left out.
    assert plan.personal == {"account": "b9999", "resources": {"cpus": 16}, "host": "quest"}
    personal = plan_executor("quest", answers, settings=lab_settings, personal_only=True)
    assert personal.shared == {} and personal.scope is None
    assert personal.notes == ["Not changed (they are shared by the experiment or lab): partition, preamble."]


def test_plan_for_a_new_executor_and_the_lab_confirmation(lab_settings):
    plan = plan_executor("big", ExecutorAnswers(type="slurm", account="b1", cpus=4),
                         settings=lab_settings)
    assert plan.new and plan.shared == {"type": "slurm", "account": "b1", "resources": {"cpus": 4}}
    with pytest.raises(LabWriteNotConfirmed) as excinfo:
        save_executor(plan, settings=lab_settings)
    assert excinfo.value.exit_code == 2
    assert "big" not in tomllib.loads(lab_settings.lab.path.read_text())["executors"]
    with pytest.raises(SettingsError, match="what kind it is"):
        plan_executor("mystery", ExecutorAnswers(), settings=lab_settings)
    with pytest.raises(SettingsError, match="no experiment was found"):
        plan_executor("big", ExecutorAnswers(type="slurm"), settings=lab_settings, make_default=True)


# ------------------------------------------------------------------ replace_table

def test_replace_table_keeps_comments_and_other_tables(tmp_path):
    path = tmp_path / "lab.toml"
    path.write_text("# Top comment.\n\n[lab]\nname = \"L\"\n\n# About quest.\n"
                    "[executors.quest]\npreset = \"quest\"\n\n[executors.quest.resources]\ncpus = 4\n\n"
                    "# Trailing notes.\n")
    assert replace_table(path, ["executors", "quest"], {"preset": "quest", "partition": "buyin"})
    text = path.read_text()
    assert "# Top comment." in text and "# About quest." in text and "# Trailing notes." in text
    assert tomllib.loads(text)["executors"] == {"quest": {"preset": "quest", "partition": "buyin"}}
    assert replace_table(path, ["defaults", "timecourse"], {"min_points": 4})
    assert text.split("# Trailing notes.")[0] in path.read_text()
    assert path.read_text().rstrip().endswith("# Trailing notes.")
    assert replace_table(path, ["executors", "quest"], None)
    data = tomllib.loads(path.read_text())
    assert "executors" not in data and data["defaults"] == {"timecourse": {"min_points": 4}}
    assert "# Top comment." in path.read_text()


def test_replace_table_falls_back_to_a_rewrite_for_inline_tables(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text("# Comment.\nexecutors = { quest = { preset = \"quest\" } }\n")
    assert replace_table(path, ["executors", "quest"], {"preset": "quest", "account": "b1"},
                         header="# Header.") is False
    text = path.read_text()
    assert text.startswith("# Header.")
    assert tomllib.loads(text) == {"executors": {"quest": {"preset": "quest", "account": "b1"}}}
