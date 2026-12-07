"""The web API's who and runs routes (B3c), with TestClient against a temp demo experiment.

One test per endpoint at least; the services behind them are tested
without HTTP in test_services_who.py and test_services_launch.py. Nothing
here opens an SSH connection: the executor check uses B2's FakeCluster
through ``nerd.settings.remote.default_runner_factory``.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from nerd.services import launch  # noqa: E402

from tests.helpers_api_runs import EXP, api_experiment  # noqa: E402,F401
from tests.read_helpers import FIT_SITES  # noqa: E402
from tests.test_services_who import ListingCluster, _quest  # noqa: E402

SITES = list(FIT_SITES[:4])
FIXTURES = Path(__file__).resolve().parents[1] / "docs" / "design" / "fixtures"


def _fixture_keys(name: str, key: str) -> set:
    data = json.loads((FIXTURES / name).read_text())
    # "synthetic" and "this_fixture" mark the fixtures' made-up rows; they are not API fields.
    # "reaction_of" marks the fixtures' top-up sequencing samples, which the store has no
    # column for: the web UI reads a re-sequenced reaction from the tree instead.
    return set().union(*(set(item) for item in data[key])) - {"synthetic", "this_fixture", "reaction_of"}


def _sse(text: str):
    """The JSON data of each SSE message in a response body."""
    return [json.loads(line[len("data: "):]) for line in text.splitlines() if line.startswith("data: ")]


def test_me(api_experiment):
    body = api_experiment.client.get("/api/me").json()
    assert body["person"] == {"id": "ppl_ekc", "netid": "ekc", "name": "E. K. C."}
    assert body["lab"]["name"] == "Test Lab" and body["setup_needed"] is False and body["now"]


def test_experiments_keeps_the_fixture_fields(api_experiment):
    body = api_experiment.client.get("/api/experiments").json()
    (item,) = body["experiments"]
    fixture = _fixture_keys("experiments.json", "experiments")
    assert fixture <= set(item)
    assert item["id"] == EXP and item["loaded"] is True and item["role"] == "owner" and item["kind"] == "both"


def test_experiment_header(api_experiment):
    response = api_experiment.client.get(api_experiment.base)
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "demo" and body["owner"] == "ppl_ekc" and body["role"] == "owner"
    assert body["counts"]["samples"] == len(api_experiment.project.samples)
    assert body["default_executor"] == "local"


def test_an_unknown_experiment_is_404(api_experiment):
    response = api_experiment.client.get("/api/experiments/exp_" + "9" * 32)
    assert response.status_code == 404 and response.json()["type"] == "NotFoundError"


def test_inputs_keep_the_fixture_fields(api_experiment):
    body = api_experiment.client.get(api_experiment.base + "/inputs").json()
    assert _fixture_keys("inputs.json", "samples") <= set(body["samples"][0])
    assert _fixture_keys("inputs.json", "reaction_groups") <= set(body["reaction_groups"][0])
    assert _fixture_keys("inputs.json", "sequencing_runs") <= set(body["sequencing_runs"][0])
    assert _fixture_keys("nmr.json", "nmr_reactions") <= set(body["nmr_reactions"][0])
    assert set(body["registry"]) == {"constructs", "buffers", "additives", "probes", "people"}
    assert body["experiment"] == EXP and body["owner"] == "ppl_ekc"


def test_specs(api_experiment):
    body = api_experiment.client.get("/api/specs/timecourse", params={"experiment": EXP}).json()
    assert body["step"] == "timecourse" and body["schema"]["title"] == "timecourse"
    prop = body["properties"]["min_points"]
    assert {"type", "default", "description", "x-unit", "x-source", "x-kind"} <= set(prop)
    assert prop["x-source"] == "nerd"
    assert api_experiment.client.get("/api/specs/create").status_code == 400


def test_settings(api_experiment):
    path = api_experiment.root / ".nerd" / "experiment.toml"
    path.write_text(path.read_text() + "\n[defaults.mut_count]\nparams = {dms_mode = true}\n", encoding="utf-8")
    body = api_experiment.client.get("/api/settings", params={"experiment": EXP}).json()
    section = next(s for s in body["sections"] if s["section"] == "mut_count defaults")
    row = next(r for r in section["rows"] if r["key"] == "params.dms_mode")
    assert row == {"key": "params.dms_mode", "value": True, "source": "experiment", "origin": str(path),
                   "overrides": "nerd: false"}
    assert body["experiment"] == EXP
    assert api_experiment.client.get("/api/settings").json()["experiment"] is None
    assert api_experiment.client.get("/api/settings", params={"experiment": "exp_nope"}).status_code == 404


def test_lab_registry(api_experiment):
    body = api_experiment.client.get("/api/lab/registry").json()
    assert set(body) == {"constructs", "buffers", "additives", "probes", "people", "sequencing_runs"}
    inputs = api_experiment.client.get("%s/inputs" % api_experiment.base).json()["registry"]
    assert {c["id"] for c in inputs["constructs"]} <= {c["id"] for c in body["constructs"]}
    construct = body["constructs"][0]
    assert construct["length_nt"] == len(construct["nucleotides"]) > 0


def test_executor_check(api_experiment, monkeypatch):
    _quest(api_experiment)
    cluster = ListingCluster()
    monkeypatch.setattr("nerd.settings.remote.default_runner_factory", lambda: cluster.factory)
    body = api_experiment.client.post("/api/executors/quest/check", params={"experiment": EXP}).json()
    assert set(body) >= {"ok", "host", "user", "message", "checked_at"}
    assert body["ok"] is True and body["host"] == "quest" and body["user"] == "ekc"
    assert cluster.commands() == ["ls -1A -- /projects/b1234/ekc/nerd"]


def test_executor_check_of_an_unknown_executor_is_400(api_experiment):
    response = api_experiment.client.post("/api/executors/nowhere/check", params={"experiment": EXP})
    assert response.status_code == 400 and "nowhere" in response.json()["error"]


def test_run_dry_run(api_experiment):
    body = api_experiment.client.post(api_experiment.base + "/run", json={
        "step": "timecourse", "subjects": [api_experiment.project.groups["25_4"]], "set": {"sites": SITES},
        "dry_run": True}).json()
    assert body["dry_run"] is True and body["selection"] == [api_experiment.project.groups["25_4"]]
    assert body["makes"] == 1 and body["commands"] == [] and body["command"].startswith("nerd run timecourse")


def test_run_refuses_a_bad_key_with_400(api_experiment):
    response = api_experiment.client.post(api_experiment.base + "/run", json={
        "step": "timecourse", "subjects": ["25_4"], "set": {"min_pointz": 3}})
    assert response.status_code == 400 and "min_pointz" in response.json()["error"]
    assert response.json()["hint"]


def test_run_returns_a_task_id_and_the_task_finishes(api_experiment):
    client = api_experiment.client
    response = client.post(api_experiment.base + "/run", json={
        "step": "timecourse", "subjects": ["25_4"], "set": {"sites": SITES}, "force": True})
    assert response.status_code == 200
    started = response.json()
    task_id = started["task_id"]
    assert task_id.startswith("tsk_") and started["remote"] is False
    # The task is visible at once, then finishes in the server's thread.
    assert client.get("/api/tasks/%s" % task_id).status_code == 200
    assert launch.join(task_id, timeout=120) == "completed"
    task = client.get("/api/tasks/%s" % task_id).json()
    assert task["state"] == "completed" and task["owner"] == "ppl_ekc" and task["step"] == "timecourse"
    assert task["subjects"] == [api_experiment.project.groups["25_4"]] and task["result_count"] == 1
    assert task["progress"] == 1.0 and task["refreshed"] is False
    logs = client.get("/api/tasks/%s/logs" % task_id)
    assert logs.headers["content-type"].startswith("text/plain")
    assert "started from the web UI by ekc" in logs.text


def test_tasks_lists_everyones_tasks(api_experiment):
    body = api_experiment.client.get(api_experiment.base + "/tasks").json()
    assert body["experiment"] == EXP
    fixture = _fixture_keys("tasks.json", "tasks")
    (abc,) = [task for task in body["tasks"] if task["owner"] == "ppl_abc"]
    assert fixture <= set(abc)
    assert abc["id"] == api_experiment.project.results["abc_task"] and abc["state"] == "running"
    assert abc["step"] == "mut_count" and abc["progress"] == 0.0
    mine = api_experiment.client.get(api_experiment.base + "/tasks", params={"owner": "ekc"}).json()["tasks"]
    assert all(task["owner"] == "ppl_ekc" for task in mine)


def test_task_and_logs_of_an_unknown_task_are_404(api_experiment):
    assert api_experiment.client.get("/api/tasks/tsk_" + "0" * 32).status_code == 404
    assert api_experiment.client.get("/api/tasks/tsk_" + "0" * 32 + "/logs").status_code == 404


def test_task_shows_someone_elses_task_without_writing(api_experiment):
    results = api_experiment.root / ".nerd" / "results" / "abc.sqlite"
    before = results.stat().st_mtime_ns
    task_id = api_experiment.project.results["abc_task"]
    body = api_experiment.client.get("/api/tasks/%s" % task_id, params={"refresh": True}).json()
    assert body["id"] == task_id and body["owner"] == "ppl_abc" and body["refreshed"] is False
    assert results.stat().st_mtime_ns == before


def test_result_log_serves_the_shapemapper_log(api_experiment):
    # A mut_count result whose run directory holds ShapeMapper's log (as the demo stub writes it).
    conn = sqlite3.connect(api_experiment.root / ".nerd" / "results" / "ekc.sqlite")
    try:
        result_id = api_experiment.project.results["ekc_count_first"]
        (output_dir,) = conn.execute("SELECT output_dir FROM mut_count_details WHERE result_id = ?",
                                     (result_id,)).fetchone()
    finally:
        conn.close()
    sample_dir = Path(output_dir)
    log = Path(__file__).parent / "data" / "shapemapper" / "035-EKC-A8C-75c-b-5-p_shapemapper_log.txt"
    shutil.copy(log, sample_dir / ("%s_shapemapper_log.txt" % sample_dir.name))
    response = api_experiment.client.get("/api/results/%s/log" % result_id)
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/plain")
    assert "ShapeMapper v2.2.0" in response.text
    no_log = api_experiment.client.get("/api/results/%s/log" % api_experiment.project.results["smf_count_37_4"])
    assert no_log.status_code == 404


def test_events_stream_a_task_change(api_experiment):
    """Start a run while a stream is open: the stream sends the task, then its result and the tree."""
    client = api_experiment.client
    started = {}

    def run_soon():
        time.sleep(0.4)
        started.update(launch.start(launch.RunRequest("timecourse", subjects=["37_4"], set={"sites": SITES},
                                                      force=True), api_experiment.root, person="ekc"))

    thread = threading.Thread(target=run_soon)
    thread.start()
    try:
        response = client.get(api_experiment.base + "/events",
                              params={"poll": 0.05, "max_seconds": 60, "max_messages": 3})
    finally:
        thread.join()
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    messages = _sse(response.text)
    assert messages[0]["type"] == "ready" and messages[0]["experiment"] == EXP
    tasks = [m["task"] for m in messages if m["type"] == "task"]
    assert tasks and tasks[0]["id"] == started["task_id"] and tasks[0]["owner"] == "ppl_ekc"
    assert launch.join(started["task_id"], timeout=120) == "completed"


def test_events_stream_is_quiet_when_nothing_changes(api_experiment):
    files = sorted((api_experiment.root / ".nerd").rglob("*.sqlite"))
    before = {path: path.stat().st_mtime_ns for path in files}
    response = api_experiment.client.get(api_experiment.base + "/events",
                                         params={"poll": 0.05, "max_seconds": 0.3, "heartbeat": 0.1})
    messages = _sse(response.text)
    assert [m["type"] for m in messages] == ["ready"]
    assert ": keep-alive" in response.text
    assert {path: path.stat().st_mtime_ns for path in files} == before  # the stream wrote nothing
    assert not list((api_experiment.root / ".nerd").rglob("*-journal"))


def test_openapi_documents_every_route(api_experiment):
    paths = api_experiment.client.get("/api/openapi.json").json()["paths"]
    for path in ("/api/me", "/api/experiments", "/api/experiments/{e}", "/api/experiments/{e}/inputs",
                 "/api/specs/{step}", "/api/executors/{name}/check", "/api/experiments/{e}/run",
                 "/api/experiments/{e}/tasks", "/api/tasks/{task_id}", "/api/tasks/{task_id}/logs",
                 "/api/experiments/{e}/events", "/api/results/{result_id}/log", "/api/settings",
                 "/api/lab/registry"):
        assert path in paths, path


def test_post_experiment_makes_one_and_lists_it(api_experiment, tmp_path):
    target = tmp_path / "EKC.07.00.003"
    response = api_experiment.client.post("/api/experiments", json={"path": str(target), "name": "EKC.07.00.003"})
    assert response.status_code == 200, response.text
    item = response.json()
    assert item["name"] == "EKC.07.00.003" and item["id"].startswith("exp_") and item["role"] == "owner"
    assert (target / ".nerd" / "experiment.toml").is_file() and (target / ".nerd" / "inputs.sqlite").is_file()
    listed = api_experiment.client.get("/api/experiments").json()["experiments"]
    assert listed[0]["id"] == item["id"]


def test_post_experiment_refuses_a_folder_with_files_unless_existing(api_experiment, tmp_path):
    target = tmp_path / "has-files"
    target.mkdir()
    (target / "reads.fastq.gz").write_bytes(b"")
    refused = api_experiment.client.post("/api/experiments", json={"path": str(target)})
    assert refused.status_code == 400 and "not empty" in refused.json()["error"]
    made = api_experiment.client.post("/api/experiments", json={"path": str(target), "existing": True})
    assert made.status_code == 200 and made.json()["name"] == "has-files"
    again = api_experiment.client.post("/api/experiments", json={"path": str(target), "existing": True})
    assert again.status_code == 400 and "already exists" in again.json()["error"]


def test_folder_info_and_find(tmp_path, monkeypatch):
    from nerd.services import folders

    (tmp_path / "empty").mkdir()
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "a.txt").write_text("x")
    assert folders.folder_info(tmp_path / "empty")["empty"] is True
    assert folders.folder_info(tmp_path / "full")["empty"] is False
    assert folders.folder_info(tmp_path / "nope")["exists"] is False
    api_root = tmp_path / "full"
    assert folders.folder_info(api_root)["experiment"] is False

    class Done:
        stdout = "%s\n%s\n%s\n" % (tmp_path / "full", tmp_path / "full" / "a.txt", tmp_path / "fullish")

    monkeypatch.setattr(folders.sys, "platform", "darwin")
    monkeypatch.setattr(folders.subprocess, "run", lambda *a, **k: Done())
    found = folders.find_folder("full", home=tmp_path)
    assert [f["path"] for f in found] == [str(api_root)]
    assert folders.find_folder("a/b", home=tmp_path) == []


def test_choose_folder_cancel_is_none(monkeypatch):
    from nerd.services import folders

    class Cancelled:
        returncode, stdout, stderr = 1, "", "execution error: User canceled. (-128)"

    monkeypatch.setattr(folders.sys, "platform", "darwin")
    monkeypatch.setattr(folders.subprocess, "run", lambda *a, **k: Cancelled())
    assert folders.choose_folder() is None
