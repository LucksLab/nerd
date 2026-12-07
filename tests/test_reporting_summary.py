"""The task summary contract (TaskSummary 2.0) and how `nerd run` and `nerd task list` emit it."""

import json

import pytest

from nerd.cli import app
from nerd.reporting.summary import (
    ArtifactReference,
    TaskIssue,
    TaskSummary,
    render_human,
    render_json,
)
from nerd.settings.services import project_new
from nerd.tasks.service import TaskOutcome


EXPECTED_KEYS = [
    "schema_version", "status", "workflow", "task_id", "source_task_id",
    "label", "plugin", "engine", "version", "started_at", "ended_at",
    "duration_seconds", "timings", "counts", "metrics", "warnings",
    "failures", "checks", "artifacts", "log_path", "store_path", "next_actions",
]


def test_summary_schema_is_json_native_and_stable(tmp_path):
    summary = TaskSummary(
        status="completed", workflow="mut_count", task_id="tsk_0123",
        counts={"succeeded": 2, "attempted": 2},
        metrics={"rate": 1.0},
        warnings=[TaskIssue("minor", "A warning")],
        artifacts=[ArtifactReference("output", str(tmp_path))],
        store_path=str(tmp_path / ".nerd" / "results" / "ekc.sqlite"),
    )
    payload = summary.to_dict()
    assert list(payload) == EXPECTED_KEYS
    assert payload["schema_version"] == "2.0" and payload["task_id"] == "tsk_0123"
    assert list(payload["counts"]) == ["attempted", "succeeded"]
    assert json.loads(render_json(summary)) == payload


def test_human_renderer_covers_success_warning_failure_and_cached():
    for status in ("completed", "cached", "skipped"):
        assert status in render_human(TaskSummary(status=status, workflow="create"))
    text = render_human(TaskSummary(
        status="partial_success", workflow="timecourse",
        warnings=[TaskIssue("missing", "one missing")],
        failures=[TaskIssue("update", "one failed")],
    ))
    assert "warning [missing]" in text
    assert "failure [update]" in text


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    project_new(root, name="EKC.07.00.000")
    config = root / "configs" / "create.yaml"
    config.parent.mkdir()
    config.write_text("run:\n  label: json-test\ncreate:\n  buffers: [{name: b}]\n")
    return root, config


def test_task_list_json_is_machine_readable(cli_runner, project):
    root, _ = project
    result = cli_runner.invoke(app, ["--experiment", str(root), "task", "list", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"schema_version": "2.0", "tasks": []}


def _fake_run(monkeypatch, outcome):
    calls = []

    def run_task(name, config, **kwargs):
        calls.append((name, kwargs))
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr("nerd.tasks.service.run_task", run_task)
    return calls


def test_run_json_stdout_contains_only_the_summary(cli_runner, project, monkeypatch):
    root, config = project
    calls = _fake_run(monkeypatch, TaskOutcome("create", "completed", task_id="tsk_1", summary=TaskSummary(
        status="completed", workflow="create", task_id="tsk_1")))
    result = cli_runner.invoke(app, ["--experiment", str(root), "create", "samples", str(config), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert (payload["workflow"], payload["task_id"]) == ("create", "tsk_1")
    assert payload["log_path"]  # a sync run keeps a run log
    assert [name for name, _ in calls] == ["create"] and calls[0][1]["dry_run"] is False


@pytest.mark.parametrize("status, code", [
    ("partial_success", 2), ("completed_with_warnings", 3), ("failed_qc", 1), ("cached", 0),
])
def test_run_exit_codes_follow_the_status(cli_runner, project, monkeypatch, status, code):
    root, config = project
    _fake_run(monkeypatch, TaskOutcome("create", status, summary=TaskSummary(status=status, workflow="create")))
    result = cli_runner.invoke(app, ["--experiment", str(root), "create", "samples", str(config), "--json"])
    assert result.exit_code == code, result.output
    assert json.loads(result.stdout)["status"] == status


def test_a_failed_run_still_emits_one_json_summary(cli_runner, project, monkeypatch):
    root, config = project
    _fake_run(monkeypatch, ValueError("invalid scientific configuration"))
    failed = cli_runner.invoke(app, ["--experiment", str(root), "create", "samples", str(config), "--json"])
    assert failed.exit_code == 1
    payload = json.loads(failed.stdout)
    assert payload["status"] == "failed" and payload["workflow"] == "create"
    assert payload["failures"][0]["message"] == "invalid scientific configuration"
    # Times are UTC, as the stores and `task list --json` write them.
    assert payload["started_at"].endswith("Z") and payload["ended_at"].endswith("Z")
