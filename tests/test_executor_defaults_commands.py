"""`nerd executor list|test|remove` and `nerd defaults show|set|edit`."""

from __future__ import annotations

import json

import pytest
import tomllib

from nerd.cli import app
from nerd.settings import services
from tests.prompt_helpers import CLEAR, DOWN, ENTER, UP, FakeCluster, scripted

LAB_TAIL = '\n# Shared timecourse settings.\n[defaults.timecourse]\nmin_points = 4\n'


def run(cli_runner, *args):
    return cli_runner.invoke(app, [str(arg) for arg in args])


def ok(result):
    assert result.exit_code == 0, result.output
    return result


def as_json(result):
    return json.loads(result.stdout)


@pytest.fixture
def cluster(monkeypatch):
    fake = FakeCluster()
    monkeypatch.setattr("nerd.settings.remote.default_runner_factory", lambda: fake.factory)
    return fake


@pytest.fixture
def lab(tmp_path, settings_home):
    root = tmp_path / "lab"
    services.lab_init(root, name="Lucks Lab")
    path = root / "lab.toml"
    path.write_text(path.read_text() + LAB_TAIL)
    services.setup_user(name="Ada Lovelace", netid="abc123", lab=root)
    return root


@pytest.fixture
def project(cli_runner, lab, tmp_path, monkeypatch):
    root = tmp_path / "proj"
    ok(run(cli_runner, "experiment", "new", root))
    toml = root / ".nerd" / "experiment.toml"
    toml.write_text("# Notes for this experiment: keep them.\n" + toml.read_text())
    monkeypatch.chdir(root)
    return root


def project_toml(root):
    return root / ".nerd" / "experiment.toml"


@pytest.fixture
def quest(cli_runner, project):
    ok(run(cli_runner, "executor", "add", "quest", "--preset", "quest", "--ssh-host", "quest",
           "--default", "--no-input"))
    return project


# ------------------------------------------------------------------ executor list / test

def test_executor_list_shows_sources_and_the_default(cli_runner, quest):
    payload = as_json(ok(run(cli_runner, "executor", "list", "--json")))
    assert payload["default_executor"] == "quest"
    item = {entry["name"]: entry for entry in payload["executors"]}["quest"]
    assert item["defined_by"] == ["experiment"]
    assert item["fields"]["host"]["source"] == "user"
    assert item["fields"]["remote_base_dir"]["value"] == "/scratch/abc123/nerd-runs"
    human = ok(run(cli_runner, "executor", "list")).output
    assert "executor: quest (defined by experiment)" in human and "default executor: quest" in human


def test_executor_test_checks_the_cluster_and_warns_about_the_image(cli_runner, quest, cluster):
    result = run(cli_runner, "executor", "test", "quest", "--json")
    assert result.exit_code == 3, result.output
    checks = {(c["section"], c["name"]): c for c in as_json(result)["checks"]}
    assert checks[("executors", "quest (ssh_slurm)")]["status"] == "ok"
    assert checks[("folders", "remote_base_dir")]["status"] == "ok"
    assert checks[("containers", "runtime")]["message"] == "singularity-ce version 4.3.1"
    image = checks[("containers", "image")]
    assert image["status"] == "warn"
    assert "nerd image prepare shapemapper CONFIG --profile quest" in image["hint"]
    assert not any(command.startswith("mkdir") for command in cluster.commands())


def test_executor_test_fails_on_a_missing_folder_and_skips_offline(cli_runner, quest, cluster):
    cluster.dirs_ok = False
    result = run(cli_runner, "executor", "test", "quest")
    assert result.exit_code == 1
    assert "/scratch/abc123/nerd-runs is missing or not writable" in result.output
    calls = len(cluster.calls)
    offline = run(cli_runner, "executor", "test", "quest", "--offline")
    assert offline.exit_code == 0, offline.output
    assert "skipped (--offline)" in offline.output and len(cluster.calls) == calls
    cluster.ssh_ok = False
    down = as_json(run(cli_runner, "executor", "test", "quest", "--json"))
    statuses = {c["section"]: c["status"] for c in down["checks"]}
    assert statuses["executors"] == "fail" and statuses["folders"] == "skip"


def test_executor_test_names_an_unknown_executor(cli_runner, project, cluster):
    result = run(cli_runner, "executor", "test", "qeust")
    assert result.exit_code == 1 and "qeust" in result.output
    assert cluster.calls == []


# ------------------------------------------------------------------ executor remove

def test_executor_remove_from_the_project_resets_the_default(cli_runner, quest):
    ok(run(cli_runner, "executor", "remove", "quest", "--scope", "user"))
    payload = as_json(ok(run(cli_runner, "executor", "remove", "quest", "--json")))
    assert payload["notes"] == ["The experiment's default executor was quest; it is now local."]
    text = project_toml(quest).read_text()
    assert text.startswith("# Notes for this experiment: keep them.")
    data = tomllib.loads(text)
    assert "quest" not in data["executors"] and data["experiment"]["default_executor"] == "local"
    again = run(cli_runner, "executor", "remove", "quest", "--scope", "user")
    assert again.exit_code == 1 and "no [executors.quest]" in again.output


def test_executor_remove_from_the_lab_needs_a_yes(cli_runner, project):
    ok(run(cli_runner, "executor", "add", "big", "--type", "slurm", "--scope", "lab", "--yes"))
    refused = run(cli_runner, "executor", "remove", "big", "--scope", "lab")
    assert refused.exit_code == 2 and "--yes" in refused.output
    with scripted("n"):
        declined = run(cli_runner, "executor", "remove", "big", "--scope", "lab")
    assert declined.exit_code == 1 and "Not removed." in declined.output
    lab_toml = services.settings_for(None).lab.path
    assert "big" in tomllib.loads(lab_toml.read_text())["executors"]
    with scripted("y"):
        ok(run(cli_runner, "executor", "remove", "big", "--scope", "lab"))
    text = lab_toml.read_text()
    assert "# Shared timecourse settings." in text and "big" not in tomllib.loads(text).get("executors", {})


# ------------------------------------------------------------------ defaults show / set

def test_defaults_set_checks_keys_and_keeps_comments(cli_runner, project):
    result = ok(run(cli_runner, "defaults", "set", "mut_count", "params.dms_mode=true", "params.n_proc=4"))
    assert "mut_count defaults saved to %s" % project_toml(project) in result.output
    assert "params.dms_mode: - -> true" in result.output
    text = project_toml(project).read_text()
    assert text.startswith("# Notes for this experiment: keep them.")
    assert tomllib.loads(text)["defaults"]["mut_count"]["params"] == {"dms_mode": True, "n_proc": 4}

    typo = run(cli_runner, "defaults", "set", "mut_count", "params.dms_mod=true")
    assert typo.exit_code == 1 and "Did you mean 'dms_mode'" in typo.output
    bad = run(cli_runner, "defaults", "set", "mut_count", "params.n_proc=0")
    assert bad.exit_code == 1
    step = run(cli_runner, "defaults", "set", "mut_cout", "params.n_proc=2")
    assert step.exit_code == 1 and "mut_count" in step.output
    assert tomllib.loads(project_toml(project).read_text())["defaults"]["mut_count"]["params"]["n_proc"] == 4

    payload = as_json(ok(run(cli_runner, "defaults", "set", "mut_count", "--unset", "params.n_proc",
                             "--json")))
    assert payload["changes"] == {"params.n_proc": {"old": 4, "new": None}}
    unchanged = as_json(ok(run(cli_runner, "defaults", "set", "mut_count", "params.dms_mode=true",
                               "--json")))
    assert unchanged["status"] == "unchanged"


def test_defaults_show_reports_each_source(cli_runner, project):
    ok(run(cli_runner, "defaults", "set", "mut_count", "params.dms_mode=true"))
    payload = as_json(ok(run(cli_runner, "defaults", "show", "--json")))
    assert set(payload["steps"]) >= {"mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit"}
    fields = {f["key"]: f for f in payload["steps"]["mut_count"]["fields"]}
    assert (fields["params.dms_mode"]["effective"], fields["params.dms_mode"]["source"]) == (True, "experiment")
    assert fields["params.amplicon"]["source"] == "spec"
    timecourse = {f["key"]: f for f in payload["steps"]["timecourse"]["fields"]}
    assert (timecourse["min_points"]["effective"], timecourse["min_points"]["source"]) == (4, "lab")
    human = ok(run(cli_runner, "defaults", "show", "timecourse")).output
    assert "timecourse (engine python_baseline" in human
    assert "min_points" in human and "[lab]" in human


def test_defaults_set_in_the_lab_needs_a_yes(cli_runner, project):
    lab_toml = services.settings_for(None).lab.path
    before = lab_toml.read_text()
    refused = run(cli_runner, "defaults", "set", "timecourse", "min_points=5", "--scope", "lab")
    assert refused.exit_code == 2 and "--yes" in refused.output
    assert lab_toml.read_text() == before
    ok(run(cli_runner, "defaults", "set", "timecourse", "min_points=5", "--scope", "lab", "--yes"))
    text = lab_toml.read_text()
    assert "# Shared timecourse settings." in text
    assert tomllib.loads(text)["defaults"]["timecourse"] == {"min_points": 5}


def test_defaults_outside_a_project_need_a_scope(cli_runner, lab, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = run(cli_runner, "defaults", "set", "timecourse", "min_points=5")
    assert result.exit_code == 1 and "--scope lab" in result.output


# ------------------------------------------------------------------ defaults edit

# timecourse fields start engine, rounds, valtype, min_points; Up from the top
# wraps to Cancel, then Save. After an edit the cursor stays on the field.
MIN_POINTS = DOWN * 3 + ENTER
SAVE_FROM_MIN_POINTS = UP * 5 + ENTER


def test_defaults_edit_without_a_terminal_names_defaults_set(cli_runner, project):
    result = run(cli_runner, "defaults", "edit", "timecourse")
    assert result.exit_code == 2
    assert "needs a terminal" in result.output and "nerd defaults set timecourse" in result.output


def test_defaults_edit_saves_only_what_changed(cli_runner, project):
    with scripted(MIN_POINTS, CLEAR + "6" + ENTER, SAVE_FROM_MIN_POINTS):
        result = run(cli_runner, "defaults", "edit", "timecourse")
    assert result.exit_code == 0, result.output
    assert "min_points: - -> 6" in result.output  # the old value in this file (the lab has 4)
    text = project_toml(project).read_text()
    assert text.startswith("# Notes for this experiment: keep them.")
    assert tomllib.loads(text)["defaults"] == {"timecourse": {"min_points": 6}}


def test_defaults_edit_keeps_the_form_open_on_a_bad_value(cli_runner, project):
    # params.n_proc is the last mut_count field: Up three times from the top.
    keys = (UP * 3 + ENTER, "0" + ENTER,           # n_proc must be 1 or more
            DOWN + ENTER,                          # Save: refused; back on n_proc
            ENTER, CLEAR + "4" + ENTER, DOWN + ENTER)
    with scripted(*keys):
        result = run(cli_runner, "defaults", "edit", "mut_count")
    assert result.exit_code == 0, result.output
    assert "Not saved:" in result.output and "n_proc" in result.output
    data = tomllib.loads(project_toml(project).read_text())
    assert data["defaults"]["mut_count"] == {"params": {"n_proc": 4}}


def test_defaults_edit_in_the_lab_asks_before_saving(cli_runner, project):
    lab_toml = services.settings_for(None).lab.path
    before = lab_toml.read_text()
    with scripted(MIN_POINTS, CLEAR + "6" + ENTER, SAVE_FROM_MIN_POINTS, "n"):
        declined = run(cli_runner, "defaults", "edit", "timecourse", "--scope", "lab")
    assert declined.exit_code == 0 and "cancelled, nothing saved" in declined.output
    assert lab_toml.read_text() == before
    with scripted(MIN_POINTS, CLEAR + "6" + ENTER, SAVE_FROM_MIN_POINTS):
        ok(run(cli_runner, "defaults", "edit", "timecourse", "--scope", "lab", "--yes"))
    text = lab_toml.read_text()
    assert "# Shared timecourse settings." in text
    assert tomllib.loads(text)["defaults"]["timecourse"] == {"min_points": 6}


def test_defaults_edit_cancel_writes_nothing(cli_runner, project):
    before = project_toml(project).read_text()
    with scripted(MIN_POINTS, CLEAR + "6" + ENTER, UP * 4 + ENTER):  # Cancel
        result = run(cli_runner, "defaults", "edit", "timecourse")
    assert result.exit_code == 0 and "cancelled" in result.output
    assert project_toml(project).read_text() == before
