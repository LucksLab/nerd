"""Settings resolution: precedence, sources, executor merging, {user}, QC and defaults."""

from __future__ import annotations

from pathlib import Path

import pytest

from nerd.configuration import resolve_config, validate_config
from nerd.errors import ContextError
from nerd.project import load_project, render_project_toml
from nerd.qc import thresholds_for
from nerd.scheduler.profiles import load_executor_profile
from nerd.settings.errors import SettingsError, SettingsFileUnavailable
from nerd.settings.resolve import (
    Layer, Settings, fill, has_placeholder, parse_ssh_g_user, resolve_user,
)
from nerd.settings.user import load_user_config
from nerd.utils.hashing import cache_key, config_hash


def make_lab(root: Path, body: str = "") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "lab.toml").write_text('[lab]\nname = "Test Lab"\n\n' + body)
    return root


def write_user(config: Path, body: str) -> Path:
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(body)
    return config


def make_project(root: Path, body: str = "", **render) -> Path:
    (root / ".nerd").mkdir(parents=True, exist_ok=True)
    (root / ".nerd" / "experiment.toml").write_text(render_project_toml("P", **render) + body)
    return root


QUEST_LAB = """\
[executors.quest]
preset = "quest"
account = "lab-acct"
partition = "buyin"

[executors.quest.resources]
cpus = 8
account = "lab-acct"
"""


def _layered(tmp_path, settings_home, monkeypatch, *, project_body="", user_body="", **render):
    lab = make_lab(tmp_path / "lab", QUEST_LAB)
    write_user(settings_home, '[user]\nname = "Ada"\nnetid = "abc123"\n\n[lab]\npath = "%s"\n\n%s'
               % (lab, user_body))
    return make_project(tmp_path / "proj", project_body, **render)


# ------------------------------------------------------------------ precedence

def test_each_layer_wins_over_the_ones_below_and_reports_its_source(tmp_path, settings_home, monkeypatch):
    root = _layered(tmp_path, settings_home, monkeypatch,
                    project_body='\n[executors.quest]\naccount = "proj-acct"\n'
                                 'partition = "proj-part"\nhost = "proj-alias"\n',
                    user_body='[executors.quest]\nhost = "user-alias"\naccount = "user-acct"\n')
    monkeypatch.setenv("NERD_SSH_HOST_QUEST", "env-alias")
    project = load_project(root)
    settings = Settings.load(project=project.settings.project_layer,
                             flags={"executors.quest.partition": "flag-part"})

    # Shared fields: flag -> env -> project -> lab -> preset.
    partition = settings.where("executors.quest.partition")
    assert (partition.value, partition.source) == ("flag-part", "flag")
    assert [s for s, _, _ in partition.overridden] == ["experiment", "lab"]

    # Personal fields: flag -> env -> user -> project -> lab -> preset.
    host = settings.where("executors.quest.host")
    assert (host.value, host.source, host.origin) == ("env-alias", "env", "NERD_SSH_HOST_QUEST")
    assert [(s, v) for s, _, v in host.overridden] == [
        ("user", "user-alias"), ("experiment", "proj-alias"), ("preset", "quest")]

    account = settings.where("executors.quest.account")
    assert (account.value, account.source) == ("user-acct", "user")
    assert [s for s, _, _ in account.overridden] == ["experiment", "lab"]
    assert account.origin == str(settings_home)

    kind = settings.where("executors.quest.type")
    assert (kind.value, kind.source) == ("ssh_slurm", "preset")

    base = settings.where("executors.quest.remote_base_dir")
    assert base.source == "preset" and base.value == "/scratch/{user}/nerd-runs"
    assert base.filled == "/scratch/abc123/nerd-runs"
    assert base.to_dict()["value"] == "/scratch/abc123/nerd-runs"
    assert base.to_dict()["written"] == "/scratch/{user}/nerd-runs"


def test_personal_resources_beat_the_project_key_by_key(tmp_path, settings_home, monkeypatch):
    root = _layered(tmp_path, settings_home, monkeypatch,
                    project_body='\n[executors.quest.resources]\ncpus = 4\nmemory = "8G"\n',
                    user_body='[executors.quest.resources]\nmemory = "64G"\n')
    project = load_project(root)
    memory = project.settings.where("executors.quest.resources.memory")
    assert (memory.value, memory.source) == ("64G", "user")
    assert [s for s, _, _ in memory.overridden] == ["experiment"]
    cpus = project.settings.where("executors.quest.resources.cpus")
    assert (cpus.value, cpus.source) == (4, "experiment")
    assert project.executors["quest"]["resources"] == {
        "cpus": 4, "memory": "64G", "account": "lab-acct"}


def test_plain_keys_resolve_by_layer(tmp_path, settings_home, monkeypatch):
    root = _layered(tmp_path, settings_home, monkeypatch)
    settings = load_project(root).settings
    assert settings.where("lab.name").source == "lab"
    assert settings.where("user.netid").value == "abc123"
    assert settings.where("experiment.name").source == "experiment"
    lab_path = settings.where("lab.path")
    assert lab_path.source == "user" and lab_path.value == str(tmp_path / "lab")
    other = make_lab(tmp_path / "other")
    flagged = Settings.load(flags={"lab.path": str(other)}).where("lab.path")
    assert flagged.source == "flag" and flagged.overridden[0][0] == "user"


def test_where_errors_suggest_and_name_tables(tmp_path, settings_home, monkeypatch):
    root = _layered(tmp_path, settings_home, monkeypatch)
    settings = load_project(root).settings
    with pytest.raises(SettingsError, match="Did you mean 'lab.name'"):
        settings.where("lab.nmae")
    with pytest.raises(SettingsError, match="Did you mean 'host'"):
        settings.where("executors.quest.hots")
    with pytest.raises(SettingsError, match="is a table") as info:
        settings.where("executors.quest.resources")
    assert "executors.quest.resources.cpus" in info.value.hint
    with pytest.raises(SettingsError, match="Executor 'quset' is not defined.*Did you mean 'quest'"):
        settings.where("executors.quset.host")
    with pytest.raises(SettingsError, match="is a table"):
        settings.where("user")


# ------------------------------------------------------------------ executors

def test_executors_merge_field_by_field_and_resources_key_by_key(tmp_path, settings_home, monkeypatch):
    root = _layered(tmp_path, settings_home, monkeypatch,
                    project_body="\n[executors.quest.resources]\ncpus = 4\n",
                    user_body='[executors.quest.resources]\nmemory = "64G"\n')
    project = load_project(root)
    quest = project.executors["quest"]
    assert quest["resources"] == {"cpus": 4, "account": "lab-acct", "memory": "64G"}
    assert quest["type"] == "ssh_slurm" and quest["container_runtime"] == "singularity"
    # preset and netid steer resolution; they are not executor options.
    assert "preset" not in quest and "netid" not in quest
    # {user} is kept in the project (and so the cache hash) and filled on use.
    assert quest["remote_base_dir"] == "/scratch/{user}/nerd-runs"
    profile = load_executor_profile({"executors": project.executors}, "quest")
    assert profile.options["remote_base_dir"] == "/scratch/abc123/nerd-runs"
    assert profile.options["container_cache_dir"] == "/scratch/abc123/nerd-container-cache"
    unfilled = load_executor_profile({"executors": project.executors}, "quest", fill_user=False)
    assert unfilled.options["remote_base_dir"] == "/scratch/{user}/nerd-runs"
    sources = {key: s.source for key, s in project.settings.executor("quest").fields.items()}
    assert sources["resources.cpus"] == "experiment"
    assert sources["resources.account"] == "lab"
    assert sources["resources.memory"] == "user"


def test_lab_executors_reach_every_project_and_can_be_the_default(tmp_path, settings_home, monkeypatch):
    root = _layered(tmp_path, settings_home, monkeypatch, default_executor="quest")
    project = load_project(root)
    assert project.default_executor == "quest"
    assert sorted(project.executors) == ["quest"]
    assert project.settings.executor("quest").defined_by == ("lab",)


def test_user_only_executor_entries_are_ignored(tmp_path, settings_home, monkeypatch):
    root = _layered(tmp_path, settings_home, monkeypatch,
                    user_body='[executors.mine]\nhost = "somewhere"\n')
    project = load_project(root)
    assert "mine" not in project.executors
    assert project.settings.user_only_executors() == ["mine"]
    with pytest.raises(SettingsError, match="only an experiment or lab defines one"):
        project.settings.executor("mine")


def test_env_host_override_applies_only_to_ssh_slurm(tmp_path, settings_home, monkeypatch):
    make_project(tmp_path / "p")
    monkeypatch.setenv("NERD_SSH_HOST", "anything")
    settings = load_project(tmp_path / "p").settings
    assert "host" not in settings.executor("local").fields


def test_project_written_before_0_3_loads_with_its_literal_values(tmp_path, settings_home, monkeypatch):
    body = ('\n[executors.quest]\ntype = "ssh_slurm"\nhost = "quest"\n'
            'remote_base_dir = "/scratch/old123/nerd-runs"\n')
    make_project(tmp_path / "p", body)
    project = load_project(tmp_path / "p")
    assert project.owner is None and project.project_uuid is None
    profile = load_executor_profile({"executors": project.executors}, "quest")
    assert profile.options == {"host": "quest", "remote_base_dir": "/scratch/old123/nerd-runs"}


def test_user_config_overrides_an_old_projects_literal_host_and_folders(tmp_path, settings_home,
                                                                       monkeypatch):
    # A labmate's project, written before 0.3 with their alias and /scratch.
    body = ('\n[executors.quest]\ntype = "ssh_slurm"\nhost = "quest-old123"\n'
            'remote_base_dir = "/scratch/old123/nerd-runs"\n'
            'container_cache_dir = "/scratch/old123/cache"\npartition = "buyin"\n')
    make_project(tmp_path / "p", body)
    project_file = tmp_path / "p" / ".nerd" / "experiment.toml"
    before = project_file.read_text()
    write_user(settings_home, '[user]\nname = "Ada"\nnetid = "abc123"\n\n'
               '[executors.quest]\nhost = "quest-ada"\n'
               'remote_base_dir = "/scratch/{user}/nerd-runs"\n'
               'container_cache_dir = "/scratch/{user}/cache"\n')
    project = load_project(tmp_path / "p")
    profile = load_executor_profile({"executors": project.executors}, "quest")
    assert profile.options["host"] == "quest-ada"
    assert profile.options["remote_base_dir"] == "/scratch/abc123/nerd-runs"
    assert profile.options["container_cache_dir"] == "/scratch/abc123/cache"
    assert profile.options["partition"] == "buyin"  # shared: still the project's
    for field in ("host", "remote_base_dir", "container_cache_dir"):
        setting = project.settings.where("executors.quest.%s" % field)
        assert setting.source == "user" and setting.origin == str(settings_home)
        assert setting.overridden[0][0] == "experiment"
    assert project_file.read_text() == before


def test_preset_named_in_an_analysis_yaml_fills_unset_fields():
    cfg = {"executors": {"q": {"preset": "quest", "host": "mine", "netid": "zz9"}}}
    profile = load_executor_profile(cfg, "q", fill_user=False)
    assert profile.executor_type == "ssh_slurm"
    assert profile.options["host"] == "mine"
    assert profile.options["container_runtime"] == "singularity"
    assert "preset" not in profile.options and "netid" not in profile.options


def test_unknown_preset_is_an_error(tmp_path, settings_home):
    make_lab(tmp_path / "lab", '[executors.q]\npreset = "qeust"\n')
    write_user(settings_home, '[lab]\npath = "%s"\n' % (tmp_path / "lab"))
    make_project(tmp_path / "p")
    with pytest.raises(ContextError, match="unknown preset 'qeust'. Did you mean 'quest'"):
        load_project(tmp_path / "p")


# ------------------------------------------------------------------ {user}

def test_user_placeholder_sources_in_order(tmp_path, settings_home):
    calls = []

    def fake_ssh(host):
        calls.append(host)
        return "fromssh"

    write_user(settings_home, '[user]\nname = "Ada"\nnetid = "abc123"\n\n'
               '[executors.quest]\nnetid = "special9"\n')
    user = load_user_config()
    found = resolve_user("quest", "quest", user=user, ssh_user=fake_ssh)
    assert (found.value, found.source) == ("special9", "user")
    assert found.origin.endswith("[executors.quest].netid")
    found = resolve_user("other", "other", user=user, ssh_user=fake_ssh)
    assert (found.value, found.origin.endswith("[user].netid")) == ("abc123", True)
    assert calls == []

    write_user(settings_home, '[user]\nname = "Ada"\n')
    user = load_user_config()
    found = resolve_user("quest", "quest-alias", user=user, ssh_user=fake_ssh)
    assert (found.value, found.source, found.origin) == ("fromssh", "ssh", "ssh -G quest-alias")
    assert calls == ["quest-alias"]
    assert resolve_user("quest", "q", user=user, ssh_user=lambda host: None) is None
    # A host that itself needs {user} cannot be looked up.
    assert resolve_user("quest", "{user}@q", user=user, ssh_user=fake_ssh) is None


def test_missing_netid_fails_only_when_the_executor_is_used(tmp_path, settings_home, monkeypatch):
    lab = make_lab(tmp_path / "lab", QUEST_LAB)
    write_user(settings_home, '[lab]\npath = "%s"\n' % lab)
    make_project(tmp_path / "p")
    project = load_project(tmp_path / "p")  # loading never needs {user}
    with pytest.raises(SettingsError, match="cannot tell your NetID") as info:
        load_executor_profile({"executors": project.executors}, "quest")
    assert "nerd setup" in info.value.hint
    resolved = project.settings.executor("quest")
    assert resolved.user is None and "cannot tell" in str(resolved.user_error)
    # The ssh -G lookup is used when no NetID is configured.
    monkeypatch.setattr("nerd.settings.resolve.ssh_config_user", lambda host: "sshuser")
    profile = load_executor_profile({"executors": project.executors}, "quest")
    assert profile.options["remote_base_dir"] == "/scratch/sshuser/nerd-runs"


def test_fill_leaves_shell_variables_alone():
    value = {"preamble": ["export X=${user}", "cd /scratch/{user}"], "n": 1}
    assert has_placeholder(value)
    assert fill(value, "abc") == {"preamble": ["export X=${user}", "cd /scratch/abc"], "n": 1}
    assert not has_placeholder("echo ${user}")


def test_parse_ssh_g_user():
    assert parse_ssh_g_user("hostname login.quest\nuser abc123\nport 22\n") == "abc123"
    assert parse_ssh_g_user("hostname x\n") is None


def test_ssh_g_lookup_runs_once_per_host(monkeypatch):
    import subprocess

    from nerd.settings import resolve

    # conftest replaces ssh_config_user; this drives the cached lookup under
    # it with a fake ssh, so the real ~/.ssh/config is never read.
    resolve._ssh_g_user.cache_clear()
    seen = []

    def fake_run(args, **kwargs):
        seen.append(args)
        return subprocess.CompletedProcess(args, 0, "user zz9\nhostname h\n", "")

    monkeypatch.setattr(resolve.subprocess, "run", fake_run)
    try:
        assert resolve._ssh_g_user("hostA") == "zz9"
        assert resolve._ssh_g_user("hostA") == "zz9"
    finally:
        resolve._ssh_g_user.cache_clear()
    assert seen == [["ssh", "-G", "hostA"]]


# ------------------------------------------------------------------ QC

LAB_QC = """\
[qc.mut_count.read_depth_median]
warn = 1000
fail = 100

[qc.mut_count.read_depth_min]
warn = 10
"""


def test_lab_qc_applies_when_the_project_has_none(tmp_path, settings_home):
    lab = make_lab(tmp_path / "lab", LAB_QC)
    write_user(settings_home, '[lab]\npath = "%s"\n' % lab)
    make_project(tmp_path / "p")
    project = load_project(tmp_path / "p")
    assert project.qc == {"mut_count": {"read_depth_median": {"warn": 1000.0, "fail": 100.0},
                                        "read_depth_min": {"warn": 10.0}}}


def test_project_qc_replaces_the_lab_per_check(tmp_path, settings_home):
    lab = make_lab(tmp_path / "lab", LAB_QC)
    write_user(settings_home, '[lab]\npath = "%s"\n' % lab)
    make_project(tmp_path / "p", "\n[qc.mut_count.read_depth_median]\nwarn = 500\n")
    project = load_project(tmp_path / "p")
    assert project.qc["mut_count"]["read_depth_median"] == {"warn": 500.0}
    assert project.qc["mut_count"]["read_depth_min"] == {"warn": 10.0}
    settings = project.settings
    warn = settings.where("qc.mut_count.read_depth_median.warn")
    assert warn.source == "experiment" and warn.overridden[0][:1] == ("lab",)
    assert settings.where("qc.mut_count.read_depth_min.warn").source == "lab"
    with pytest.raises(SettingsError, match="replaces the lower layers"):
        settings.where("qc.mut_count.read_depth_median.fail")
    # A run's YAML qc: still merges level by level on top.
    merged = thresholds_for({"qc": project.qc, "mut_count": {"qc": {"read_depth_min": {"fail": 1}}}},
                            "mut_count")
    assert merged["read_depth_min"] == {"warn": 10.0, "fail": 1.0}
    assert merged["read_depth_median"] == {"warn": 500.0}


# ------------------------------------------------------------------ defaults

LAB_DEFAULTS = """\
[defaults.mut_count]
plugin = "shapemapper"

[defaults.mut_count.params]
dms_mode = true
amplicon = true

[defaults.mut_count.tool.container]
cache_dir = "sif-cache"
"""


def test_defaults_merge_lab_then_project_then_yaml(tmp_path, settings_home, monkeypatch):
    lab = make_lab(tmp_path / "lab", LAB_DEFAULTS)
    write_user(settings_home, '[lab]\npath = "%s"\n' % lab)
    root = make_project(tmp_path / "p", "\n[defaults.mut_count.params]\namplicon = false\n")
    project = load_project(root)
    assert project.defaults["mut_count"]["params"] == {"dms_mode": True, "amplicon": False}
    assert project.settings.where("defaults.mut_count.params.amplicon").source == "experiment"
    assert project.settings.where("defaults.mut_count.params.dms_mode").source == "lab"

    (root / "configs").mkdir()
    mc = root / "configs" / "mc.yaml"
    mc.write_text("run:\n  label: t\nmut_count:\n  missing_only: true\n  params:\n    n_proc: 4\n")
    cfg, _ = resolve_config(mc)
    assert validate_config(cfg, check_inputs=False) == "mut_count"
    assert cfg["mut_count"]["params"] == {"dms_mode": True, "amplicon": False, "n_proc": 4}
    assert cfg["mut_count"]["plugin"] == "shapemapper"
    # Paths in lab defaults resolve against the lab folder; the hash keeps
    # them as written so another computer's Dropbox path gives the same hash.
    assert cfg["mut_count"]["tool"]["container"]["cache_dir"] == str((lab / "sif-cache").resolve())
    assert cfg.hash_data["mut_count"]["tool"]["container"]["cache_dir"] == "sif-cache"
    assert cfg.hash_data["mut_count"]["params"]["amplicon"] is False
    assert cfg.authored["mut_count"] == {"missing_only": True, "params": {"n_proc": 4}}

    # Defaults never add a workflow section to a config for another workflow.
    create = root / "configs" / "create.yaml"
    (root / "configs" / "s.csv").write_text("sample_name\n")
    create.write_text("run:\n  label: c\ncreate:\n  samples: s.csv\n")
    cfg, _ = resolve_config(create)
    assert "mut_count" not in cfg and "mut_count" not in cfg.hash_data


def test_defaults_are_checked_against_the_spec(tmp_path, settings_home):
    lab = make_lab(tmp_path / "lab", "[defaults.mut_count.parms]\ndms_mode = true\n")
    write_user(settings_home, '[lab]\npath = "%s"\n' % lab)
    make_project(tmp_path / "p")
    with pytest.raises(ContextError, match="Did you mean 'params'"):
        load_project(tmp_path / "p")
    make_lab(tmp_path / "lab2", "[defaults.mutcount]\nplugin = 'x'\n")
    write_user(settings_home, '[lab]\npath = "%s"\n' % (tmp_path / "lab2"))
    with pytest.raises(ContextError, match="Did you mean 'mut_count'"):
        load_project(tmp_path / "p")


def test_settings_from_layers_without_files():
    lab_like = Layer("lab", "lab.toml", {"qc": {"mut_count": {"read_depth_min": {"warn": 1.0}}}})
    settings = Settings(project=Layer("experiment", "p.toml", {"executors": {"x": {"type": "local"}}}),
                        environ={})
    settings.lab_layer = lab_like
    assert settings.merged_qc() == {"mut_count": {"read_depth_min": {"warn": 1.0}}}
    assert settings.merged_executors() == {"x": {"type": "local"}}


# ------------------------------------------------------------------ a lab that is not there

def test_a_missing_joined_lab_is_one_warning_and_projects_still_load(tmp_path, settings_home, capsys):
    missing = tmp_path / "not-synced"
    write_user(settings_home, '[lab]\npath = "%s"\n' % missing)
    root = make_project(tmp_path / "p")
    project = load_project(root)
    load_project(root)
    assert project.settings.lab is None and str(missing) in project.settings.lab_warning
    err = capsys.readouterr().err
    assert err.count("warning: the joined lab is not available") == 1 and str(missing) in err
    # Running a workflow goes on too, without the lab's layers.
    fit = root / "fit.yaml"
    fit.write_text("run:\n  label: fit-01\ntempgrad:\n  mode: arrhenius\n  data_source: nmr\n")
    cfg, _ = resolve_config(fit)
    assert validate_config(cfg, check_inputs=False) == "tempgrad"


def test_a_default_executor_from_a_missing_lab_fails_only_when_used(tmp_path, settings_home,
                                                                    monkeypatch):
    root = _layered(tmp_path, settings_home, monkeypatch, default_executor="quest")
    (tmp_path / "lab").rename(tmp_path / "lab-not-synced")
    project = load_project(root)
    assert project.default_executor == "quest" and "quest" not in project.executors
    with pytest.raises(ValueError, match="'quest' is not defined"):
        load_executor_profile({"executors": project.executors}, "quest")


def test_a_lab_folder_without_lab_toml_yet_is_a_warning(tmp_path, settings_home, capsys):
    (tmp_path / "half-synced").mkdir()
    write_user(settings_home, '[lab]\npath = "%s"\n' % (tmp_path / "half-synced"))
    project = load_project(make_project(tmp_path / "p"))
    assert project.settings.lab is None
    assert "has not synced yet" in capsys.readouterr().err


def test_a_malformed_lab_toml_is_still_an_error(tmp_path, settings_home):
    lab = tmp_path / "lab"
    lab.mkdir()
    (lab / "lab.toml").write_text("[lab\n")
    write_user(settings_home, '[lab]\npath = "%s"\n' % lab)
    make_project(tmp_path / "p")
    with pytest.raises(ContextError, match="Malformed TOML"):
        load_project(tmp_path / "p")
    make_lab(tmp_path / "lab2", '[executors.quest]\nnetid = "abc123"\n')
    write_user(settings_home, '[lab]\npath = "%s"\n' % (tmp_path / "lab2"))
    with pytest.raises(ContextError, match="personal"):
        load_project(tmp_path / "p")


def test_a_missing_lab_named_by_a_flag_is_an_error(tmp_path, settings_home):
    with pytest.raises(SettingsFileUnavailable, match=r"does not exist \(lab from --lab\)\."):
        Settings.load(flags={"lab.path": str(tmp_path / "nowhere")})


# ------------------------------------------------------------------ cache identity

def test_two_people_running_the_same_analysis_share_one_cache_key(tmp_path, settings_home,
                                                                 monkeypatch):
    lab = make_lab(tmp_path / "lab", QUEST_LAB)
    # A project written before 0.3, with its author's literal alias and /scratch.
    root = make_project(tmp_path / "p", '\n[executors.quest]\nhost = "quest-old123"\n'
                        'remote_base_dir = "/scratch/old123/nerd-runs"\n')
    fit = root / "fit.yaml"
    fit.write_text("run:\n  label: fit-01\n  executor: quest\n"
                   "tempgrad:\n  mode: arrhenius\n  data_source: nmr\n")
    people = {
        "ada": ('[user]\nname = "Ada"\nnetid = "ada123"\n\n[lab]\npath = "%s"\n\n'
                '[executors.quest]\nhost = "quest-ada"\nnetid = "ada9"\n'
                'remote_base_dir = "/scratch/{user}/runs"\n'
                'container_cache_dir = "/scratch/ada123/cache"\naccount = "ada-acct"\n\n'
                '[executors.quest.resources]\nmemory = "64G"\n' % lab),
        "bob": '[user]\nname = "Bob"\nnetid = "bob456"\n\n[lab]\npath = "%s"\n' % lab,
    }
    seen = {}
    for person, body in people.items():
        config = write_user(tmp_path / person / "config.toml", body)
        monkeypatch.setenv("NERD_CONFIG", str(config))
        cfg, _ = resolve_config(fit)
        profile = load_executor_profile(cfg, "quest")
        seen[person] = (config_hash(cfg, length=64), cache_key(cfg, "input-rows", length=64),
                        profile.options["host"], profile.options["remote_base_dir"])
    monkeypatch.setenv("NERD_SSH_HOST_QUEST", "bobs-other-alias")
    cfg, _ = resolve_config(fit)
    seen["bob-env"] = (config_hash(cfg, length=64), cache_key(cfg, "input-rows", length=64),
                       load_executor_profile(cfg, "quest").options["host"], None)

    # Where the work runs differs per person...
    assert seen["ada"][2:] == ("quest-ada", "/scratch/ada9/runs")
    assert seen["bob"][2:] == ("quest-old123", "/scratch/old123/nerd-runs")
    assert seen["bob-env"][2] == "bobs-other-alias"
    # ...but the signature does not.
    assert seen["ada"][:2] == seen["bob"][:2] == seen["bob-env"][:2]


def test_personal_fields_leave_the_hash_filled_or_not_and_shared_ones_stay():
    def cfg(**fields):
        profile = dict({"type": "ssh_slurm", "container_runtime": "singularity"}, **fields)
        return {"run": {"label": "x", "executors": {"q": dict(profile)}},
                "executors": {"q": profile}}

    plain = config_hash(cfg(), length=64)
    assert config_hash(cfg(host="a", netid="a1", remote_base_dir="/scratch/{user}/r",
                           container_cache_dir="/scratch/a1/c", account="acct-a",
                           resources={"memory": "64G"}), length=64) == plain
    assert config_hash(cfg(host="b", remote_base_dir="/scratch/b2/r"), length=64) == plain
    assert config_hash(cfg(container_runtime="apptainer"), length=64) != plain
