"""`nerd setup`, the Quest branch and `nerd executor add` as scripted terminal sessions.

Every remote command goes to a FakeCluster; the ~/.ssh/config is a file
under tmp_path. No test opens a real SSH connection.
"""

from __future__ import annotations

import json

import pytest
import tomllib

from nerd.cli import app
from nerd.settings import services
from nerd.settings.executors import missing_personal_fields
from nerd.settings.lab import LUCKSLAB_SHAPEMAPPER_SIF
from nerd.settings.wizard import offer_personal_setup, quest_branch, setup_wizard
from tests.prompt_helpers import CLEAR, DOWN, ENTER, FakeCluster, scripted

LAB_TOML_TAIL = """
# Our allocation on Quest.
[executors.quest]
preset = "quest"
account = "b1044"
partition = "buyin"
"""


def run(cli_runner, *args):
    return cli_runner.invoke(app, [str(arg) for arg in args])


def ok(result):
    assert result.exit_code == 0, result.output
    return result


@pytest.fixture
def cluster(monkeypatch):
    fake = FakeCluster()
    monkeypatch.setattr("nerd.settings.remote.default_runner_factory", lambda: fake.factory)
    return fake


@pytest.fixture
def lab(tmp_path, settings_home):
    """A lab whose lab.toml defines quest (preset, account, partition), with comments."""
    root = tmp_path / "lab"
    services.lab_init(root, name="Lucks Lab")
    path = root / "lab.toml"
    path.write_text(path.read_text() + LAB_TOML_TAIL)
    return root


@pytest.fixture
def ssh_config(settings_home):
    return settings_home.parents[2] / ".ssh" / "config"


def user_config(settings_home):
    return tomllib.loads(settings_home.read_text())


def joined(lab, name="Ada Lovelace", netid="abc123"):
    services.setup_user(name=name, netid=netid, lab=lab)
    return services.settings_for(None)


# ------------------------------------------------------------------ nerd setup

def test_setup_in_a_terminal_asks_everything_and_never_writes_the_lab_without_a_yes(
        cli_runner, lab, cluster, settings_home, ssh_config):
    before = (lab / "lab.toml").read_text()
    keys = ("Ada Lovelace" + ENTER, "abc123" + ENTER, str(lab) + ENTER,
            "y",                      # Do you run jobs on Quest?
            "y",                      # Add the Host quest block to ~/.ssh/config?
            "y",                      # Use the allocation account b1044, partition buyin?
            ENTER * 3,                # CPUs, memory, time: keep 8, 32G, 04:00:00
            DOWN + ENTER,             # Singularity module: singularity/3.8.1 (not the preset's)
            ENTER,                    # ShapeMapper image: the lab's .sif
            ENTER * 2,                # the two scratch folders
            "y",                      # mkdir -p them now?
            "n")                      # change the shared lab file? no
    with scripted(*keys):
        result = run(cli_runner, "setup")
    assert result.exit_code == 0, result.output

    data = user_config(settings_home)
    assert data["user"] == {"name": "Ada Lovelace", "netid": "abc123"}
    assert data["lab"] == {"path": str(lab.resolve())}
    assert data["executors"]["quest"] == {
        "host": "quest", "resources": {"cpus": 8, "memory": "32G", "time": "04:00:00"}}
    assert (lab / "lab.toml").read_text() == before

    block = ssh_config.read_text()
    assert "Host quest\n" in block and "HostName login.quest.northwestern.edu" in block
    assert "User abc123" in block and "ControlMaster auto" in block
    assert "Password" not in block and "IdentityFile" not in block

    commands = cluster.commands()
    assert commands[:2] == ["true", "module -t avail singularity 2>&1; module -t avail apptainer 2>&1"]
    assert commands[2].startswith("mkdir -p /scratch/abc123/nerd-runs /scratch/abc123/nerd-container-cache")
    out = result.output
    assert "Saved to ~/.config/nerd/config.toml." in out      # HOME is the test's home
    lines = out.splitlines()
    for title in ("You", "Lab", "Quest", "Quest login", "Quest jobs", "ShapeMapper on Quest",
                  "Folders on Quest", "Save", "Done"):
        assert title in lines and lines[lines.index(title) - 1] == ""   # each group starts after a blank line
    assert any(line.startswith("  You: ") and "abc123" in line for line in out.splitlines())
    assert "Lab: " in out and "Lucks Lab" in out
    assert "Folders: " in out and "Containers: the ShapeMapper image is not prepared yet" in out
    assert "note: Not written to the lab: container_sif, preamble." in out
    assert out.rstrip().endswith("next: nerd experiment new PATH")


def test_setup_with_yes_writes_the_chosen_module_to_the_lab_and_keeps_its_comments(
        lab, cluster, settings_home, ssh_config):
    keys = ("Ada Lovelace" + ENTER, "abc123" + ENTER, str(lab) + ENTER, "y", "y", "y",
            ENTER * 3, DOWN + ENTER, ENTER, ENTER * 2, "y")
    cluster.image = True  # the lab's .sif is readable on the cluster
    with scripted(*keys):
        payload = setup_wizard(yes=True, ssh_config=ssh_config, runner_factory=cluster.factory)
    text = (lab / "lab.toml").read_text()
    assert "# Our allocation on Quest." in text
    quest = tomllib.loads(text)["executors"]["quest"]
    assert quest["preamble"] == ["module load singularity/3.8.1"]
    assert quest["account"] == "b1044" and quest["partition"] == "buyin"
    assert quest["container_sif"] == LUCKSLAB_SHAPEMAPPER_SIF
    assert payload["quest"]["shared_file"] == str(lab / "lab.toml")
    assert payload["quest"]["folders"]["ok"] is True
    assert payload["next_command"] == "nerd experiment new PATH"
    statuses = {(c["section"], c["name"]): c["status"] for c in payload["checks"]["checks"]}
    assert statuses[("settings", "user config")] == "ok"
    assert statuses[("containers", "image")] == "ok"


def test_setup_adds_quest_to_a_lab_that_does_not_define_it(cli_runner, lab, cluster, settings_home,
                                                            ssh_config):
    """Otherwise the login is saved but ignored: "only an experiment or lab defines one"."""
    (lab / "lab.toml").write_text((lab / "lab.toml").read_text().replace(LAB_TOML_TAIL, ""))
    keys = ("Ada Lovelace" + ENTER, "abc123" + ENTER, str(lab) + ENTER,
            "y",                      # Do you run jobs on Quest?
            "y",                      # Add the Host quest block?
            "b1044" + ENTER,          # Slurm account (the lab has none yet)
            "buyin" + ENTER,          # Slurm partition
            ENTER * 3, ENTER,
            ENTER,                    # ShapeMapper image: the lab's .sif
            ENTER * 2, "y",
            ENTER)                    # Add 'quest' to the shared lab file? (default yes)
    with scripted(*keys):
        result = run(cli_runner, "setup")
    assert result.exit_code == 0, result.output
    quest = tomllib.loads((lab / "lab.toml").read_text())["executors"]["quest"]
    assert quest["preset"] == "quest" and quest["account"] == "b1044" and quest["partition"] == "buyin"
    assert quest["container_sif"] == LUCKSLAB_SHAPEMAPPER_SIF
    assert "quest" in services.settings_for(None).executor_names()


def test_running_setup_again_keeps_every_answer(lab, cluster, settings_home, ssh_config):
    keys = ("Ada Lovelace" + ENTER, "abc123" + ENTER, str(lab) + ENTER, "y", "y", "y",
            ENTER * 3, ENTER, CLEAR + ENTER, ENTER * 2, "y")
    with scripted(*keys):
        setup_wizard(ssh_config=ssh_config, runner_factory=cluster.factory)
    first = settings_home.read_text()
    calls = len(cluster.calls)
    # Enter keeps each shown value; "n" skips going through Quest again.
    with scripted(ENTER, ENTER, ENTER, "y", "n"):
        payload = setup_wizard(ssh_config=ssh_config, runner_factory=cluster.factory)
    assert payload["quest"] is None
    assert settings_home.read_text() == first
    assert "true" in cluster.commands()[calls:]  # the closing check still connects
    assert ssh_config.read_text().count("Host quest") == 1


def test_setup_offers_to_create_a_lab_and_skips_quest(tmp_path, cluster, settings_home):
    folder = tmp_path / "newlab"
    folder.mkdir()
    keys = ("Ada Lovelace" + ENTER, "abc123" + ENTER, str(folder) + ENTER,
            DOWN + ENTER,              # What now? Create a new lab here
            "Lucks Lab" + ENTER,
            "n")                       # Do you run jobs on Quest? no
    with scripted(*keys):
        payload = setup_wizard(runner_factory=cluster.factory)
    assert (folder / "lab.toml").exists()
    assert payload["lab"]["name"] == "Lucks Lab" and payload["quest"] is None
    assert cluster.calls == []
    assert payload["summary"][0].startswith("You: ")


def test_setup_without_a_terminal_never_asks(cli_runner, settings_home, monkeypatch):
    result = run(cli_runner, "setup")
    assert result.exit_code == 2
    assert "Your name is needed" in result.output and "Pass --name NAME." in result.output
    assert not settings_home.exists()
    with scripted():  # a terminal, but NERD_NO_INPUT says no
        monkeypatch.setenv("NERD_NO_INPUT", "1")
        assert run(cli_runner, "setup", "--name", "Ada").exit_code == 2
    monkeypatch.delenv("NERD_NO_INPUT")
    with scripted():
        assert run(cli_runner, "setup", "--netid", "abc123", "--no-input").exit_code == 2
    assert not settings_home.exists()
    ok(run(cli_runner, "setup", "--name", "Ada Lovelace", "--netid", "abc123"))
    # Later runs reuse the saved name and NetID, still without asking.
    ok(run(cli_runner, "setup", "--no-input"))


# ------------------------------------------------------------------ the Quest branch

def test_declining_the_ssh_block_asks_for_an_alias_and_retries_the_connection(
        lab, settings_home, ssh_config):
    settings = joined(lab)
    fake = FakeCluster(ssh_ok=[False, True])
    keys = ("n",                                 # don't add the block
            CLEAR + "quest-login" + ENTER,       # the alias to use instead
            "y",                                 # try the connection again
            "y", ENTER * 3, ENTER, CLEAR + ENTER, ENTER * 2, "y")
    with scripted(*keys):
        result = quest_branch("quest", settings=settings, ssh_config=ssh_config,
                              runner_factory=fake.factory)
    assert not ssh_config.exists()
    assert result["ssh"] == {"alias": "quest-login", "connected": True}
    assert result["personal"]["host"] == "quest-login"
    assert [host for host, command in fake.calls if command == "true"] == ["quest-login"] * 2


def test_a_failed_connection_can_be_skipped_and_nothing_else_is_sent(lab, settings_home, ssh_config):
    ssh_config.parent.mkdir(parents=True)
    ssh_config.write_text("Host nu-quest\n  HostName login.quest.northwestern.edu\n  User abc123\n")
    settings = joined(lab)
    fake = FakeCluster(ssh_ok=False)
    keys = (ENTER,             # the existing alias nu-quest
            "n",               # don't try again
            "y", ENTER * 3,    # allocation, resources; no module list and no mkdir offline
            CLEAR + ENTER,     # no ShapeMapper image: pull one
            ENTER * 2)
    with scripted(*keys):
        result = quest_branch("quest", settings=settings, ssh_config=ssh_config,
                              runner_factory=fake.factory)
    assert fake.commands() == ["true"]
    assert result["ssh"] == {"alias": "nu-quest", "connected": False}
    assert result["folders"] is None
    assert result["personal"]["host"] == "nu-quest"
    assert "Host quest\n" not in ssh_config.read_text()


def test_module_discovery_falls_back_to_the_preset(lab, settings_home, ssh_config):
    settings = joined(lab)
    fake = FakeCluster(modules="")
    # Block, allocation, resources, no image (pull one), folders, mkdir: one module only, so no
    # list to pick from.
    with scripted("y", "y", ENTER * 3, CLEAR + ENTER, ENTER * 2, "y"):
        result = quest_branch("quest", settings=settings, ssh_config=ssh_config,
                              runner_factory=fake.factory)
    assert result["shared"] is None  # the preset's module, so nothing to write
    assert result["status"] == "saved"


def test_first_use_in_a_labmates_project_writes_only_your_user_config(lab, settings_home, ssh_config):
    settings = joined(lab)
    before = (lab / "lab.toml").read_text()
    status = missing_personal_fields("quest", settings=settings, ssh_config=ssh_config)
    assert status["needs_setup"] and status["missing"] == ["host"]
    assert status["question"] == "This experiment runs jobs on Quest. Set up your Quest login?"
    # No terminal: nothing is asked and nothing is written.
    assert offer_personal_setup("quest", settings=settings, ssh_config=ssh_config) is None
    with scripted("n"):
        declined = offer_personal_setup("quest", settings=settings, ssh_config=ssh_config)
    assert declined["status"] == "declined"

    fake = FakeCluster()
    keys = ("y",                     # set up your Quest login?
            "y",                     # add the Host block
            "n", CLEAR + "b9999" + ENTER,   # your own account, not the lab's
            ENTER * 3, ENTER * 2, "y")
    with scripted(*keys):
        result = offer_personal_setup("quest", settings=settings, ssh_config=ssh_config,
                                      runner_factory=fake.factory)
    assert (lab / "lab.toml").read_text() == before
    assert result["shared"] is None and result["shared_file"] is None
    assert result["personal"]["account"] == "b9999" and result["personal"]["host"] == "quest"
    assert not any(command.startswith("module") for command in fake.commands())
    after = missing_personal_fields("quest", settings=services.settings_for(None), ssh_config=ssh_config)
    assert not after["needs_setup"]


# ------------------------------------------------------------------ nerd executor add

@pytest.fixture
def project(cli_runner, lab, settings_home, tmp_path, monkeypatch):
    """A project in a joined lab that defines no executor of its own."""
    services.setup_user(name="Ada Lovelace", netid="abc123", lab=lab)
    (lab / "lab.toml").write_text((lab / "lab.toml").read_text().replace(LAB_TOML_TAIL, ""))
    root = tmp_path / "proj"
    ok(run(cli_runner, "experiment", "new", root))
    monkeypatch.chdir(root)
    return root


def test_executor_add_in_a_terminal_sets_up_quest_for_the_project(cli_runner, project, cluster,
                                                                  settings_home):
    keys = ("y",                     # run this project's jobs on quest by default?
            "y",                     # add the Host block
            "b1044" + ENTER, "buyin" + ENTER,
            ENTER * 3, ENTER,
            CLEAR + "/projects/b1044/other.sif" + ENTER,   # ShapeMapper image
            ENTER * 2, "y",
            ENTER)                   # shared part: this project
    with scripted(*keys):
        result = run(cli_runner, "executor", "add", "quest")
    assert result.exit_code == 0, result.output
    data = tomllib.loads((project / ".nerd" / "experiment.toml").read_text())
    assert data["experiment"]["default_executor"] == "quest"
    assert data["executors"]["quest"] == {
        "preset": "quest", "account": "b1044", "partition": "buyin",
        "container_sif": "/projects/b1044/other.sif",
        "resources": {"cpus": 8, "memory": "32G", "time": "04:00:00"}}
    assert user_config(settings_home)["executors"]["quest"] == {"host": "quest"}
    assert "executor quest: added" in result.output
    assert "next: nerd executor test quest" in result.output


def test_executor_add_without_a_terminal_writes_only_the_flags(cli_runner, project, settings_home,
                                                               monkeypatch):
    def no_ssh():
        raise AssertionError("executor add --no-input must not connect")

    monkeypatch.setattr("nerd.settings.remote.default_runner_factory", no_ssh)
    result = run(cli_runner, "executor", "add", "quest", "--preset", "quest", "--netid", "abc123",
                 "--ssh-host", "quest", "--no-input", "--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["shared"] == {"preset": "quest"} and payload["scope"] == "experiment"
    assert payload["personal"] == {"host": "quest"}  # the NetID is already [user].netid
    data = tomllib.loads((project / ".nerd" / "experiment.toml").read_text())
    assert data["executors"]["quest"] == {"preset": "quest"}
    assert data["experiment"]["default_executor"] == "local"  # unchanged without --default
    # Same flags, no terminal and no --no-input: still nothing asked.
    again = run(cli_runner, "executor", "add", "quest", "--ssh-host", "quest", "--json")
    assert json.loads(again.stdout)["status"] == "unchanged"


def test_executor_add_to_the_lab_needs_a_yes(cli_runner, lab, settings_home, tmp_path, monkeypatch):
    services.setup_user(name="Ada Lovelace", netid="abc123", lab=lab)
    monkeypatch.chdir(tmp_path)
    before = (lab / "lab.toml").read_text()
    args = ("executor", "add", "big", "--type", "slurm", "--partition", "long", "--no-input")
    refused = run(cli_runner, *args)
    assert refused.exit_code == 2
    assert "shared lab file" in refused.output and "--yes" in refused.output
    assert (lab / "lab.toml").read_text() == before
    ok(run(cli_runner, *args, "--yes"))
    text = (lab / "lab.toml").read_text()
    assert "# Our allocation on Quest." in text
    assert tomllib.loads(text)["executors"]["big"] == {"type": "slurm", "partition": "long"}


def test_executor_add_asks_what_kind_an_unknown_name_is(cli_runner, project, cluster):
    keys = (DOWN * 3 + ENTER,       # On this computer
            "n")                    # not the default
    with scripted(*keys):
        result = run(cli_runner, "executor", "add", "laptop")
    assert result.exit_code == 0, result.output
    data = tomllib.loads((project / ".nerd" / "experiment.toml").read_text())
    assert data["executors"]["laptop"] == {"type": "local"}
    assert cluster.calls == []
