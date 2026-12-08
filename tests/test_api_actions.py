"""The web API's actions: what a page runs instead of showing a command to copy."""

from __future__ import annotations

import sqlite3

import pytest

pytest.importorskip("fastapi")

from tests import helpers_api_create as h  # noqa: E402
from tests.helpers_api_runs import EXP, api_experiment  # noqa: E402,F401


@pytest.fixture
def own_lab(api_experiment, tmp_path):
    """A copy of the demo lab, joined: the demo's lab is shared by every test of the session."""
    import shutil

    from nerd.settings.user import update_identity

    lab = tmp_path / "own-lab"
    shutil.copytree(api_experiment.project.lab, lab)
    update_identity(name="E. K. C.", netid="ekc", lab_path=lab)
    return lab


def _rows(root, table):
    conn = sqlite3.connect(str(root / ".nerd" / "inputs.sqlite"))
    try:
        return conn.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
    finally:
        conn.close()


def test_open_experiment(api_experiment):
    body = api_experiment.client.post("/api/experiments/open", json={"path": str(api_experiment.root)})
    assert body.status_code == 200, body.text
    assert body.json()["id"] == EXP and body.json()["loaded"] is True
    missing = api_experiment.client.post("/api/experiments/open", json={"path": str(api_experiment.root / "nope")})
    assert missing.status_code == 400


def test_import_sheet_imports_the_written_configs(tmp_path):
    api = h.api_experiment(tmp_path)
    h.ready_draft(api.root)
    written = api.post("/write-config", {})
    url = "/api/experiments/%s/import-sheet" % api.exp
    for config in written["configs"]:
        response = api.client.post(url, json={"path": config})
        assert response.status_code == 200, response.text
        assert response.json()["ok"] is True, response.json()
    assert _rows(api.root, "samples") == 6


def test_import_sheet_with_errors_writes_nothing(tmp_path):
    api = h.api_experiment(tmp_path)
    sheet = api.root / "bad.csv"
    sheet.write_text("sample_name,construct\ns1,no_such_construct\n", encoding="utf-8")
    response = api.client.post("/api/experiments/%s/import-sheet" % api.exp, json={"path": str(sheet)})
    assert response.status_code in (200, 400), response.text
    if response.status_code == 200:
        assert response.json()["ok"] is False and response.json()["errors"]
    assert _rows(api.root, "samples") == 0


def test_save_step_default_to_the_experiment(api_experiment):
    client = api_experiment.client
    saved = client.post("/api/settings/value", params={"experiment": EXP},
                        json={"section": "timecourse defaults", "key": "min_points", "value": "5"})
    assert saved.status_code == 200, saved.text
    toml = (api_experiment.root / ".nerd" / "experiment.toml").read_text()
    assert "[defaults.timecourse]" in toml and "min_points = 5" in toml
    removed = client.post("/api/settings/value", params={"experiment": EXP},
                          json={"section": "timecourse defaults", "key": "min_points", "value": ""})
    assert removed.status_code == 200
    assert "min_points" not in (api_experiment.root / ".nerd" / "experiment.toml").read_text()


def test_save_to_the_lab_needs_confirmation(api_experiment, own_lab):
    client = api_experiment.client
    body = {"section": "timecourse defaults", "key": "min_points", "value": "5"}
    refused = client.post("/api/settings/value", json=body)
    assert refused.status_code == 400 and refused.json()["type"] == "LabWriteNotConfirmed"
    assert client.post("/api/settings/value", json=dict(body, confirm_lab=True)).status_code == 200


def test_executor_personal_field_goes_to_the_user_config(api_experiment, own_lab):
    from nerd.settings.user import load_user_config

    saved = api_experiment.client.post("/api/setup/executor", json={"name": "quest", "ssh_host": "quest-me", "netid": "ekc", "confirm_lab": True})
    assert saved.status_code == 200, saved.text
    assert load_user_config().executors["quest"]["host"] == "quest-me"
    # Defined now, so a second save writes only your user config and needs no confirmation.
    assert api_experiment.client.post("/api/setup/executor", json={"name": "quest", "ssh_host": "quest-me2"}).status_code == 200
    assert load_user_config().executors["quest"]["host"] == "quest-me2"
    again = api_experiment.client.post("/api/settings/value", params={"experiment": EXP},
                                       json={"section": "executor quest", "key": "host", "value": "quest2"})
    assert again.status_code == 200, again.text
    assert load_user_config().executors["quest"]["host"] == "quest2"


def _drop_lab_executor(lab, name):
    from nerd.settings.tomlio import read_toml, replace_table

    path = lab / "lab.toml"
    if name in (read_toml(path, "lab file").get("executors") or {}):
        replace_table(path, ["executors", name], None)


def test_setup_executor_adds_it_to_the_lab_when_nothing_defines_it(api_experiment, own_lab):
    """The setup page's Quest step must leave a usable executor, not a login nerd ignores."""
    from nerd.settings.tomlio import read_toml
    from nerd.settings.user import load_user_config

    _drop_lab_executor(own_lab, "quest")
    client = api_experiment.client
    status = client.get("/api/setup/executor/quest").json()
    assert status["defined"] is False and status["lab"]
    body = {"name": "quest", "ssh_host": "quest-me", "netid": "ekc", "account": "b1044", "partition": "buyin",
            "container_sif": status["suggested_container_sif"]}
    refused = client.post("/api/setup/executor", json=body)
    assert refused.status_code == 400 and refused.json()["type"] == "LabWriteNotConfirmed"
    assert "quest" not in load_user_config().executors
    saved = client.post("/api/setup/executor", json=dict(body, confirm_lab=True))
    assert saved.status_code == 200, saved.text
    table = read_toml(own_lab / "lab.toml", "lab file")["executors"]["quest"]
    assert table["preset"] == "quest" and table["account"] == "b1044" and table["partition"] == "buyin"
    assert table["container_sif"].endswith("/shapemapper2-v2.3-release.sif")
    assert load_user_config().executors["quest"]["host"] == "quest-me"
    after = client.get("/api/setup/executor/quest").json()
    assert after["defined"] is True and after["account"] == "b1044" and after["host"] == "quest-me"
    assert after["container_sif"] == table["container_sif"]


def test_setup_identity_and_lab(api_experiment, own_lab):
    client = api_experiment.client
    assert client.post("/api/setup/identity", json={"name": "New Name", "netid": "ekc"}).status_code == 200
    assert client.get("/api/me").json()["person"]["name"] == "New Name"
    joined = client.post("/api/setup/lab", json={"path": str(own_lab)})
    assert joined.status_code == 200, joined.text
    assert client.post("/api/setup/lab", json={"path": str(api_experiment.root)}).status_code == 400
    assert isinstance(client.get("/api/setup/ssh-aliases").json()["aliases"], list)


def test_add_registry_entry(api_experiment, own_lab):
    client = api_experiment.client
    added = client.post("/api/lab/registry", json={"kind": "probe", "fields": {"name": "1M7"}})
    assert added.status_code == 200, added.text
    assert added.json()["status"] == "added"
    assert client.post("/api/lab/registry", json={"kind": "probe", "fields": {"name": "1M7"}}).json()["status"] == "unchanged"
    buffer = client.post("/api/lab/registry", json={"kind": "buffer", "fields": {"name": "B1", "ph": 7.0, "components": "MgCl2=10mM, NaCl=50mM"}})
    assert buffer.status_code == 200, buffer.text
    assert client.post("/api/lab/registry", json={"kind": "probe", "fields": {"name": "x", "ph": 1}}).status_code == 400


def test_setup_adds_the_quest_host_as_nerd_setup_does(tmp_path, monkeypatch):
    """The web app's first-run setup: no Host reaches Quest, nerd offers its block, adds it; then it is found."""
    from nerd.services import actions

    monkeypatch.setenv("HOME", str(tmp_path))
    found = actions.quest_ssh("ekc")
    assert found["reaching"] == [] and found["suggested"]["alias"] == "quest"
    assert "HostName login.quest.northwestern.edu" in found["suggested"]["block"]
    assert "User ekc" in found["suggested"]["block"] and "ControlPersist 15m" in found["suggested"]["block"]
    added = actions.add_quest_ssh_host("ekc")
    assert added["alias"] == "quest" and "\nHost quest\n" in (tmp_path / ".ssh" / "config").read_text()
    again = actions.quest_ssh("ekc")
    assert again["reaching"] == ["quest"] and again["suggested"] is None
    # a second one gets a free alias; an alias in use is refused
    with pytest.raises(Exception):
        actions.add_quest_ssh_host("ekc", "quest")
    assert actions.add_quest_ssh_host("ekc")["alias"] == "quest-nerd"


def test_setup_routes(api_experiment, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    client = api_experiment.client
    got = client.get("/api/setup/quest-ssh", params={"netid": "ekc"})
    assert got.status_code == 200 and got.json()["suggested"]["alias"] == "quest"
    made = client.post("/api/setup/quest-ssh", json={"netid": "ekc"})
    assert made.status_code == 200 and made.json()["alias"] == "quest"
    checks = client.get("/api/setup/checks", params={"executor": "none-such"})
    assert checks.status_code == 200 and checks.json()["summary"]
