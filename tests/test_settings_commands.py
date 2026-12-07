"""The setup, lab, project, config where and executor show commands (CliRunner)."""

from __future__ import annotations

import getpass
import json
from pathlib import Path
import shutil

import pytest
import tomllib
import yaml

from nerd import ids
from nerd.cli import app
from nerd.project import load_project


def run(cli_runner, *args):
    return cli_runner.invoke(app, [str(arg) for arg in args])


def ok(result):
    assert result.exit_code == 0, result.output
    return result


def as_json(result):
    return json.loads(result.stdout)


@pytest.fixture
def lab(cli_runner, settings_home, tmp_path):
    """A lab, and a user who has run setup and joined it."""
    root = tmp_path / "lab"
    ok(run(cli_runner, "lab", "init", root, "--name", "Test Lab"))
    ok(run(cli_runner, "setup", "--name", "Ada Lovelace", "--netid", "abc123", "--lab", root))
    return root


# ------------------------------------------------------------------ setup

def test_setup_writes_identity_and_keeps_everything_else(cli_runner, settings_home):
    settings_home.parent.mkdir(parents=True)
    settings_home.write_text('[executors.quest]\nhost = "quest-nerd"\n\n'
                             '[[recent_experiments]]\npath = "/p"\n')
    result = ok(run(cli_runner, "setup", "--name", "Ada Lovelace", "--netid", "abc123", "--json"))
    payload = as_json(result)
    assert payload["status"] == "saved" and payload["user_config"] == str(settings_home)
    assert payload["lab"] is None and payload["next_command"] == "nerd lab join PATH"
    data = tomllib.loads(settings_home.read_text())
    assert data["user"] == {"name": "Ada Lovelace", "netid": "abc123"}
    assert data["executors"] == {"quest": {"host": "quest-nerd"}}
    assert data["recent_experiments"] == [{"path": "/p"}]


def test_setup_rejects_bad_input_without_writing(cli_runner, settings_home, tmp_path):
    result = run(cli_runner, "setup", "--name", "Ada", "--netid", "Not A NetID")
    assert result.exit_code == 1
    assert "Setup failed:" in result.output and "hint: A NetID is lower-case" in result.output
    result = run(cli_runner, "setup", "--name", "Ada", "--netid", "abc123", "--lab", tmp_path / "none")
    assert result.exit_code == 1 and "does not exist" in result.output
    assert not settings_home.exists()
    failed = as_json(run(cli_runner, "setup", "--name", "Ada", "--netid", "BAD", "--json"))
    assert failed["status"] == "failed" and "NetID" in failed["error"] and failed["hint"]


# ------------------------------------------------------------------ lab

def test_lab_init_and_join(cli_runner, settings_home, tmp_path):
    root = tmp_path / "Dropbox" / "lab"
    payload = as_json(ok(run(cli_runner, "lab", "init", root, "--name", "Lucks Lab", "--json")))
    assert payload["next_command"] == "nerd lab join %s" % root
    assert (root / "lab.toml").is_file() and (root / "saved").is_dir()
    assert not settings_home.exists()  # init does not join
    again = run(cli_runner, "lab", "init", root, "--name", "Again")
    assert again.exit_code == 1 and "refusing to overwrite" in again.output
    assert "hint: Join it with `nerd lab join" in again.output

    joined = as_json(ok(run(cli_runner, "lab", "join", root, "--json")))
    assert joined["name"] == "Lucks Lab" and joined["person"] is None
    assert joined["next_command"] == "nerd setup --name NAME --netid NETID"
    assert tomllib.loads(settings_home.read_text())["lab"] == {"path": str(root)}

    # Setup in a joined lab adds you to registry/people; joining again does not.
    setup = as_json(ok(run(cli_runner, "setup", "--name", "Ada Lovelace", "--netid", "abc123",
                           "--json")))
    assert setup["lab"]["name"] == "Lucks Lab" and setup["person"]["status"] == "added"
    person = yaml.safe_load((root / "registry" / "people" / "ppl_abc123.yaml").read_text())
    assert person["name"] == "Ada Lovelace" and person["added_by"] == "abc123"
    rejoined = as_json(ok(run(cli_runner, "lab", "join", root / "lab.toml", "--json")))
    assert rejoined["person"]["status"] == "unchanged" and rejoined["next_command"] is None


def test_lab_join_refuses_a_folder_that_is_not_a_lab(cli_runner, settings_home, tmp_path):
    result = run(cli_runner, "lab", "join", tmp_path)
    assert result.exit_code == 1
    assert "Lab join failed: No lab.toml in" in result.output
    assert "hint:" in result.output and not settings_home.exists()


def test_lab_add_needs_an_identity_and_a_lab(cli_runner, settings_home, tmp_path):
    result = run(cli_runner, "lab", "add", "probe", "--name", "1M7")
    assert result.exit_code == 1 and "nerd setup" in result.output
    ok(run(cli_runner, "setup", "--name", "Ada", "--netid", "abc123"))
    result = run(cli_runner, "lab", "add", "probe", "--name", "1M7")
    assert result.exit_code == 1 and "No lab joined" in result.output
    assert "nerd lab join PATH" in result.output
    other = tmp_path / "other"
    ok(run(cli_runner, "lab", "init", other, "--name", "Other"))
    ok(run(cli_runner, "lab", "add", "probe", "--name", "1M7", "--lab", other))
    assert (other / "registry" / "probes" / "prb_1m7.yaml").is_file()


def test_lab_add_every_type_then_list(cli_runner, lab, tmp_path):
    fasta = tmp_path / "wt.fa"
    fasta.write_text(">wt\nGGAUCCAAGUU\n")
    construct = as_json(ok(run(cli_runner, "lab", "add", "construct", "--name", "ZTP_WT",
                               "--disp-name", "WT", "--fasta", fasta, "--json")))
    assert construct["status"] == "added" and construct["id"] == ids.construct_id("GGATCCAAGTT")
    assert construct["entry"]["added_by"] == "abc123"
    same = ok(run(cli_runner, "lab", "add", "construct", "--name", "ZTP_WT", "--disp-name", "WT",
                  "--sequence", "ggauccaaguu".upper()))
    assert "unchanged: construct" in same.output
    ok(run(cli_runner, "lab", "add", "buffer", "--name", "Schwalbe_bistris", "--ph", "6.5",
           "--component", "MgCl2=10mM", "--component", "bistris=50mM"))
    ok(run(cli_runner, "lab", "add", "additive", "--name", "ZTP", "--kind", "ligand"))
    ok(run(cli_runner, "lab", "add", "probe", "--name", "1M7"))

    listing = as_json(ok(run(cli_runner, "lab", "registry", "list", "--json")))
    # dms and etoh were written by `lab init` (the built-in probes).
    assert [(e["type"], e["name"]) for e in listing["entries"] if e["type"] == "probe"] == [
        ("probe", "1M7"), ("probe", "dms"), ("probe", "etoh")]
    assert [e["type"] for e in listing["entries"]] == [
        "construct", "buffer", "additive", "probe", "probe", "probe", "person"]
    assert listing["lab"]["name"] == "Test Lab"
    buffers = as_json(ok(run(cli_runner, "lab", "registry", "list", "buffers", "--json")))
    assert buffers["count"] == 1 and buffers["entries"][0]["ph"] == 6.5
    human = ok(run(cli_runner, "lab", "registry", "list", "buffer"))
    assert "pH 6.5, 50 mM bistris, 10 mM MgCl2" in human.output and "1 entry" in human.output


def test_lab_add_conflict_shows_the_difference(cli_runner, lab):
    ok(run(cli_runner, "lab", "add", "additive", "--name", "ZTP", "--kind", "ligand"))
    result = run(cli_runner, "lab", "add", "additive", "--name", "ZTP", "--kind", "metal")
    assert result.exit_code == 1
    assert "kind: 'ligand' in the registry, 'metal' here" in result.output
    assert "hint: Registry entries are never changed in place" in result.output
    failed = as_json(run(cli_runner, "lab", "add", "additive", "--name", "ZTP", "--kind", "metal",
                         "--json"))
    assert failed["status"] == "failed" and "kind" in failed["error"]
    both = run(cli_runner, "lab", "add", "construct", "--name", "x", "--sequence", "AC",
               "--fasta", "x.fa")
    assert both.exit_code == 1 and "--sequence or --fasta" in both.output
    bad_unit = run(cli_runner, "lab", "add", "buffer", "--name", "b", "--ph", "7",
                   "--component", "MgCl2=10mm")
    assert bad_unit.exit_code == 1 and "Did you mean 'mM'" in bad_unit.output


# ------------------------------------------------------------------ projects

def test_project_new_records_owner_uuid_and_recent(cli_runner, lab, tmp_path, settings_home):
    root = tmp_path / "EKC.07.00.000"
    payload = as_json(ok(run(cli_runner, "experiment", "new", root, "--json")))
    assert payload["owner"] == "abc123" and payload["owner_source"] == "user"
    assert ids.is_id(payload["experiment_id"], "experiment")
    project = load_project(root)
    assert project.owner == "abc123" and project.project_uuid == payload["experiment_id"]
    assert project.inputs_store.is_file() and (root / "AGENTS.md").is_file()
    assert not (root / ".nerd" / "nerd.sqlite").exists()
    recent = tomllib.loads(settings_home.read_text())["recent_experiments"]
    assert recent[0]["path"] == str(root) and recent[0]["experiment_id"] == payload["experiment_id"]
    # `nerd init` is the same command.
    second = tmp_path / "second"
    human = ok(run(cli_runner, "init", second, "--name", "Second"))
    assert "owner: abc123\n" in human.output and "experiment_id: exp_" in human.output
    names = [p["name"] for p in tomllib.loads(settings_home.read_text())["recent_experiments"]]
    assert names == ["Second", "EKC.07.00.000"]


def test_init_without_setup_uses_the_os_login(cli_runner, settings_home, tmp_path):
    result = ok(run(cli_runner, "init", tmp_path / "p", "--name", "P"))
    login = getpass.getuser()
    assert "owner: %s (your OS login; run `nerd setup`" % login in result.output
    assert load_project(tmp_path / "p").owner == login


def test_project_new_stops_before_writing_when_settings_are_broken(cli_runner, settings_home, tmp_path):
    settings_home.parent.mkdir(parents=True)
    settings_home.write_text("[user]\nnmae = 'x'\n")
    result = run(cli_runner, "experiment", "new", tmp_path / "p")
    assert result.exit_code == 1
    assert "Initialization failed:" in result.output and "Did you mean 'name'" in result.output
    assert "hint:" in result.output
    assert not (tmp_path / "p").exists()


def test_project_open_and_list(cli_runner, lab, tmp_path, settings_home):
    first, second = tmp_path / "first", tmp_path / "second"
    ok(run(cli_runner, "experiment", "new", first))
    ok(run(cli_runner, "experiment", "new", second))
    opened = as_json(ok(run(cli_runner, "experiment", "open", first, "--json")))
    assert opened["name"] == "first" and opened["owner"] == "abc123"
    assert opened["lab"]["name"] == "Test Lab" and opened["inputs_store_exists"] is True
    listing = as_json(ok(run(cli_runner, "experiment", "list", "--json")))
    assert [p["name"] for p in listing["experiments"]] == ["first", "second"]
    shutil.rmtree(second)
    listing = as_json(ok(run(cli_runner, "experiment", "list", "--json")))
    assert [p["exists"] for p in listing["experiments"]] == [True, False]
    human = ok(run(cli_runner, "experiment", "list"))
    assert "(missing)" in human.output
    missing = run(cli_runner, "experiment", "open", second)
    assert missing.exit_code == 1 and "No .nerd/experiment.toml found" in missing.output


def test_project_open_accepts_a_project_made_before_0_3(cli_runner, settings_home, tmp_path):
    (tmp_path / "old" / ".nerd").mkdir(parents=True)
    (tmp_path / "old" / ".nerd" / "experiment.toml").write_text('[experiment]\nname = "old"\n')
    opened = as_json(ok(run(cli_runner, "experiment", "open", tmp_path / "old", "--json")))
    assert opened["owner"] is None and opened["experiment_id"] is None
    assert opened["inputs_store_exists"] is False
    empty = ok(run(cli_runner, "experiment", "list"))
    assert "old" in empty.output


def test_project_list_when_there_are_none(cli_runner, settings_home):
    assert "No recent experiments" in ok(run(cli_runner, "experiment", "list")).output


# ------------------------------------------------------------------ where / executors

def _quest_project(cli_runner, lab, tmp_path, monkeypatch):
    with (lab / "lab.toml").open("a") as handle:
        handle.write('\n[executors.quest]\npreset = "quest"\naccount = "b1044"\n'
                     '\n[qc.mut_count.read_depth_min]\nwarn = 10\n')
    root = tmp_path / "proj"
    ok(run(cli_runner, "experiment", "new", root))
    monkeypatch.chdir(root)
    return root


def test_config_where_reports_value_source_and_user(cli_runner, lab, tmp_path, monkeypatch, settings_home):
    root = _quest_project(cli_runner, lab, tmp_path, monkeypatch)
    payload = as_json(ok(run(cli_runner, "config", "where", "executors.quest.remote_base_dir", "--json")))
    assert payload["value"] == "/scratch/abc123/nerd-runs"
    assert payload["written"] == "/scratch/{user}/nerd-runs"
    assert payload["source"] == "preset"
    assert payload["user"]["value"] == "abc123" and payload["user"]["source"] == "user"
    human = ok(run(cli_runner, "config", "where", "executors.quest.account")).output
    assert "executors.quest.account = b1044" in human
    assert "source: lab (%s)" % (lab / "lab.toml") in human
    qc = as_json(ok(run(cli_runner, "config", "where", "qc.mut_count.read_depth_min.warn", "--json")))
    assert qc["value"] == 10.0 and qc["source"] == "lab"
    name = as_json(ok(run(cli_runner, "--experiment", root, "config", "where", "experiment.name", "--json")))
    assert name["value"] == "proj" and name["source"] == "experiment"
    other = tmp_path / "other"
    ok(run(cli_runner, "lab", "init", other, "--name", "Other"))
    flagged = as_json(ok(run(cli_runner, "config", "where", "lab.name", "--lab", other, "--json")))
    assert flagged["value"] == "Other"
    missing = run(cli_runner, "config", "where", "executors.quest.acount")
    assert missing.exit_code == 1 and "Did you mean 'account'" in missing.output


def test_config_where_prints_booleans_as_the_files_spell_them(cli_runner, lab):
    with (lab / "lab.toml").open("a") as handle:
        handle.write('\n[defaults.mut_count.params]\ndms_mode = true\n')
    human = ok(run(cli_runner, "config", "where", "defaults.mut_count.params.dms_mode")).output
    assert "defaults.mut_count.params.dms_mode = true" in human


def test_executor_show_lists_every_field_with_its_source(cli_runner, lab, tmp_path, monkeypatch, settings_home):
    _quest_project(cli_runner, lab, tmp_path, monkeypatch)
    with settings_home.open("a") as handle:
        handle.write('\n[executors.quest]\nhost = "quest-nerd"\n\n[executors.lonely]\nhost = "x"\n')
    monkeypatch.setenv("NERD_SSH_HOST_QUEST", "quest-login")
    payload = as_json(ok(run(cli_runner, "executor", "show", "quest", "--json")))
    fields = payload["fields"]
    assert payload["defined_by"] == ["lab"]
    assert (fields["host"]["value"], fields["host"]["source"]) == ("quest-login", "env")
    assert [o["source"] for o in fields["host"]["overridden"]] == ["user", "preset"]
    assert fields["account"]["source"] == "lab" and fields["type"]["source"] == "preset"
    assert fields["container_cache_dir"]["value"] == "/scratch/abc123/nerd-container-cache"
    assert payload["user_only_executors"] == ["lonely"]
    human = ok(run(cli_runner, "executor", "show", "quest")).output
    assert "executor: quest (defined by lab)" in human
    assert "{user}: abc123 from user" in human
    assert "note: your user config sets [executors.lonely]" in human
    unknown = run(cli_runner, "executor", "show", "qeust")
    assert unknown.exit_code == 1 and "Did you mean 'quest'" in unknown.output


def test_doctor_reports_the_user_config_and_lab(cli_runner, lab, tmp_path, monkeypatch):
    root = tmp_path / "p"
    ok(run(cli_runner, "experiment", "new", root))
    monkeypatch.chdir(root)
    payload = json.loads(run(cli_runner, "doctor", "--offline", "--json").stdout)
    settings = {c["name"]: c for c in payload["checks"] if c["section"] == "settings"}
    assert settings["user config"]["status"] == "ok" and "abc123" in settings["user config"]["message"]
    assert settings["lab"]["status"] == "ok" and "Test Lab" in settings["lab"]["message"]


def test_a_joined_lab_that_has_not_synced_is_a_warning_for_projects(cli_runner, lab, tmp_path,
                                                                    monkeypatch):
    shutil.move(str(lab), str(tmp_path / "elsewhere"))  # as if Dropbox has not synced it yet
    root = tmp_path / "p"
    created = ok(run(cli_runner, "experiment", "new", root))
    assert created.stderr.count("warning: the joined lab is not available") == 1
    assert str(lab) in created.stderr
    opened = as_json(ok(run(cli_runner, "experiment", "open", root, "--json")))
    assert opened["lab"] is None and str(lab) in opened["lab_warning"]
    monkeypatch.chdir(root)
    payload = json.loads(run(cli_runner, "doctor", "--offline", "--json").stdout)
    checks = {c["name"]: c for c in payload["checks"] if c["section"] == "settings"}
    assert checks["lab"]["status"] == "warn" and "does not exist" in checks["lab"]["message"]


def test_lab_commands_fail_when_the_joined_lab_is_missing(cli_runner, lab, tmp_path):
    shutil.move(str(lab), str(tmp_path / "elsewhere"))
    added = run(cli_runner, "lab", "add", "probe", "--name", "1M7")
    assert added.exit_code == 1
    assert "does not exist" in added.output and "[lab].path" in added.output
    listed = run(cli_runner, "lab", "registry", "list", "--json")
    assert listed.exit_code == 1 and as_json(listed)["status"] == "failed"
    joined = run(cli_runner, "lab", "join", lab)
    assert joined.exit_code == 1 and "does not exist" in joined.output
    flagged = run(cli_runner, "config", "where", "lab.name", "--lab", lab)
    assert flagged.exit_code == 1 and "--lab" in flagged.output


def test_doctor_skips_settings_nobody_set_up(cli_runner, settings_home, tmp_path, monkeypatch):
    ok(run(cli_runner, "init", tmp_path / "p", "--name", "P"))
    monkeypatch.chdir(tmp_path / "p")
    payload = json.loads(run(cli_runner, "doctor", "--offline", "--json").stdout)
    statuses = {c["name"]: c["status"] for c in payload["checks"] if c["section"] == "settings"}
    assert statuses == {"user config": "skip", "lab": "skip"}


def test_new_commands_are_listed_in_help(cli_runner):
    for args, needle in ((["lab", "--help"], "registry"), (["experiment", "--help"], "new"),
                         (["config", "--help"], "where"), (["executor", "--help"], "show"),
                         (["lab", "add", "--help"], "additive")):
        assert needle in ok(run(cli_runner, *args)).output
