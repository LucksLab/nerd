"""Tasks, logs and the event stream's tracker (nerd.services.live), without HTTP."""

from __future__ import annotations

import sqlite3

import pytest

from nerd.services import live
from nerd.store.connect import open_store, transaction

from tests.helpers_api_runs import EXP, make_api_experiment


@pytest.fixture
def experiment(tmp_path_factory, tmp_path):
    pytest.importorskip("fastapi")
    return make_api_experiment(tmp_path_factory, tmp_path)


def _finish_abc(root, state="completed"):
    conn = open_store(root / ".nerd" / "results" / "abc.sqlite", "results", owner="abc")
    try:
        with transaction(conn):
            conn.execute("UPDATE core_tasks SET state = ?, message = 'done' WHERE owner = 'ppl_abc'", (state,))
    finally:
        conn.close()


def test_list_tasks_reads_everyones_files(experiment):
    tasks = live.list_tasks(experiment.root, EXP)
    assert {task["owner"] for task in tasks} == {"ppl_abc"}  # the demo's results were recorded without tasks
    (abc,) = tasks
    assert abc["experiment"] == EXP and abc["scope"] and abc["subjects"]


def test_the_tracker_starts_quiet_then_reports_a_task_change_and_the_tree(experiment):
    tracker = live.Tracker(experiment.root, EXP)
    assert tracker.poll() == []
    assert tracker.poll() == []
    _finish_abc(experiment.root)
    messages = tracker.poll()
    assert [m["type"] for m in messages] == ["task", "tree"]
    assert messages[0]["task"]["state"] == "completed" and messages[0]["task"]["message"] == "done"
    assert tracker.poll() == []


def test_a_file_that_cannot_be_read_is_read_at_the_next_poll(experiment, monkeypatch):
    tracker = live.Tracker(experiment.root, EXP)
    tracker.poll()
    _finish_abc(experiment.root)
    real = live.connect_ro

    def mid_sync(path, timeout=2.0):
        raise sqlite3.OperationalError("database disk image is malformed")

    monkeypatch.setattr(live, "connect_ro", mid_sync)
    assert tracker.poll() == []
    monkeypatch.setattr(live, "connect_ro", real)
    assert [m["type"] for m in tracker.poll()] == ["task", "tree"]


def test_a_results_file_that_arrives_later_is_news(experiment, tmp_path):
    # smf's results file is not here when the stream starts; Dropbox brings it later.
    results = experiment.root / ".nerd" / "results" / "smf.sqlite"
    held = tmp_path / "smf.sqlite"
    results.rename(held)
    tracker = live.Tracker(experiment.root, EXP)
    assert tracker.poll() == []
    held.rename(results)
    messages = tracker.poll()
    owners = {m["result"]["owner"] for m in messages if m["type"] == "result"}
    assert owners == {"ppl_smf"} and messages[-1] == {"type": "tree"}


def test_a_sync_copy_is_not_news(experiment):
    import shutil

    tracker = live.Tracker(experiment.root, EXP)
    tracker.poll()
    results = experiment.root / ".nerd" / "results"
    shutil.copy(results / "smf.sqlite", results / "smf (conflicted copy 2026-12-06).sqlite")
    assert tracker.poll() == []


def test_watchers_added_later_and_tables_a_file_lacks(experiment, monkeypatch):
    seen = []

    def watch_events(conn, store, memory):
        conn.execute("SELECT * FROM a_table_added_later")  # no such table yet: skipped, not an error
        seen.append(store.path)
        return []

    def watch_paths(conn, store, memory):
        if memory.get("seen"):
            return [{"type": "staged"}]
        memory["seen"] = True
        return []

    monkeypatch.setattr(live, "WATCHERS", list(live.WATCHERS))
    live.add_watcher(watch_events)
    live.add_watcher(watch_paths)
    tracker = live.Tracker(experiment.root, EXP)
    assert tracker.poll() == [] and seen == []
    _finish_abc(experiment.root)
    types = [m["type"] for m in tracker.poll()]
    assert "staged" in types and "task" in types


def test_sse_framing():
    text = live.sse({"type": "tree"}, event_id=4)
    assert text == 'id: 4\ndata: {"type":"tree"}\n\n'
