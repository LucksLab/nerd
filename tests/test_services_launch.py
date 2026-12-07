"""Starting a step for the web API (nerd.services.launch), without HTTP.

The demo experiment of tests/helpers_api_runs.py: a dry run shows what
`nerd run` would do; a real timecourse run returns its task ID at once and
finishes in a thread of this process.
"""

from __future__ import annotations

import sqlite3

import pytest

from nerd.errors import ConfigError, SelectionError
from nerd.services import launch

from tests.helpers_api_runs import make_api_experiment
from tests.read_helpers import FIT_SITES

SITES = list(FIT_SITES[:4])


@pytest.fixture
def experiment(tmp_path_factory, tmp_path):
    pytest.importorskip("fastapi")
    return make_api_experiment(tmp_path_factory, tmp_path)


def _tasks(root):
    conn = sqlite3.connect(root / ".nerd" / "results" / "ekc.sqlite")
    try:
        return {row[0]: row[1] for row in conn.execute("SELECT id, state FROM core_tasks")}
    finally:
        conn.close()


def test_the_request_becomes_the_command_line_request(experiment):
    groups = experiment.project.groups
    sample = experiment.project.samples[sorted(experiment.project.samples)[0]]
    request = launch.step_request(launch.RunRequest(
        "mut_count", subjects=[groups["25_4"], sample, "37_4"], set={"params.n_proc": 2, "run.label": "web"},
        uses={}, force=True), experiment.root)
    assert list(request.groups) == [groups["25_4"], "37_4"] and list(request.samples) == [sample]
    assert "params.n_proc=2" in request.sets and "run.label=web" in request.sets and request.force
    line = launch.command_line(request, remote=False)
    assert line.startswith("nerd run mut_count --groups %s,37_4 --samples %s" % (groups["25_4"], sample))
    assert "--set params.n_proc=2" in line and line.endswith("--force")


def test_a_subject_the_step_does_not_take_is_refused(experiment):
    sample = experiment.project.samples[sorted(experiment.project.samples)[0]]
    with pytest.raises(SelectionError, match="timecourse runs on reaction groups, not samples"):
        launch.step_request(launch.RunRequest("timecourse", subjects=[sample]), experiment.root)


def test_dry_run_lists_the_selection_and_writes_nothing(experiment):
    before = _tasks(experiment.root)
    plan = launch.dry_run(launch.RunRequest("timecourse", subjects=["25_4", "37_4"], set={"sites": SITES}),
                          experiment.root, person="ekc")
    assert plan["dry_run"] is True and plan["executor"] == "local" and plan["remote"] is False
    groups = experiment.project.groups
    assert plan["selection"] == [groups["25_4"], groups["37_4"]]
    assert plan["makes"] == 2 and plan["commands"] == []
    assert plan["command"].startswith("nerd run timecourse --groups 25_4,37_4 --set")
    assert plan["config"]["timecourse"]["sites"] == SITES
    assert _tasks(experiment.root) == before


def test_mut_count_dry_run_shows_the_shapemapper_commands(experiment):
    sample = sorted(experiment.project.samples)[0]
    plan = launch.dry_run(launch.RunRequest("mut_count", subjects=[experiment.project.samples[sample]],
                                            force=True), experiment.root, person="ekc")
    assert plan["selection"] == [experiment.project.samples[sample]]
    assert any("shapemapper" in command for command in plan["commands"])


def test_a_bad_key_or_no_selection_is_an_error_before_anything_starts(experiment):
    with pytest.raises(ConfigError, match="min_pointz"):
        launch.start(launch.RunRequest("timecourse", subjects=["25_4"], set={"min_pointz": 3}), experiment.root)
    with pytest.raises(SelectionError):
        launch.start(launch.RunRequest("timecourse"), experiment.root)
    assert launch.running() == []


def test_a_run_returns_its_task_id_at_once_and_finishes_in_a_thread(experiment):
    started = launch.start(launch.RunRequest("timecourse", subjects=["25_4"], set={"sites": SITES}, force=True),
                           experiment.root, person="ekc")
    task_id = started["task_id"]
    assert task_id.startswith("tsk_") and started["state"] in ("pending", "running", "completed")
    assert started["executor"] == "local" and started["remote"] is False
    assert task_id in _tasks(experiment.root)  # the row exists by the time the ID is returned
    assert launch.join(task_id, timeout=120) == "completed"
    assert _tasks(experiment.root)[task_id] == "completed"
    log = launch.run_log_path(experiment.root / "outputs", task_id)
    assert "started from the web UI by ekc" in log.read_text()


def test_a_group_fit_can_choose_the_global_rounds_sites(experiment):
    """The web app's Global fit sites: bases and a minimum round-1 R^2, as dotted engine_options keys."""
    chosen = {"engine_options.global_filters.bases": ["A", "C"], "engine_options.global_filters.r2_threshold": 0.8}
    plan = launch.dry_run(launch.RunRequest("timecourse", subjects=["25_4"], set={"sites": SITES, **chosen}),
                          experiment.root, person="ekc")
    assert plan["config"]["timecourse"]["engine_options"]["global_filters"] == {"bases": ["A", "C"],
                                                                               "r2_threshold": 0.8}
    assert "engine_options.global_filters.bases=" in plan["command"]
    started = launch.start(launch.RunRequest("timecourse", subjects=["25_4"], set={"sites": SITES, **chosen},
                                             force=True), experiment.root, person="ekc")
    assert launch.join(started["task_id"], timeout=120) == "completed"
