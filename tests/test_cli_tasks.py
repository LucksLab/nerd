"""nerd task over real tasks, --json results, exit codes, and the renamed export."""

import json

import pytest

from nerd.cli import app
from nerd.settings.services import current_person
from tests.helpers_cli import cli_project, import_meta, words, write_create_config


@pytest.fixture
def project(tmp_path):
    return cli_project(tmp_path / "proj")


def _invoke(cli_runner, root, *args):
    return cli_runner.invoke(app, [*args, "--project", str(root)])


def test_detached_create_tasks_through_their_lifecycle(cli_runner, project):
    first = import_meta(cli_runner, project, "--detach", "--json")
    assert first.exit_code == 0, first.output
    submitted = json.loads(first.stdout)  # --json: one result on stdout, nothing else
    task_id = submitted["task_id"]
    assert task_id.startswith("tsk_") and submitted["status"] == "completed"
    assert submitted["workflow"] == "create" and submitted["label"] == "meta"

    again = import_meta(cli_runner, project, "--detach")
    assert again.exit_code == 0, again.output  # cached exits 0
    assert "Status cached" in words(again.stdout)

    listed = _invoke(cli_runner, project, "task", "list", "--json")
    assert listed.exit_code == 0, listed.output
    payload = json.loads(listed.stdout)
    assert payload["schema_version"] == "2.0"
    assert [task["status"] for task in payload["tasks"]] == ["cached", "completed"]  # newest first
    assert payload["tasks"][1]["task_id"] == task_id
    assert {task["owner"] for task in payload["tasks"]} == {"ppl_%s" % current_person()}
    assert {task["workflow"] for task in payload["tasks"]} == {"create"}
    only = json.loads(_invoke(cli_runner, project, "task", "list", "--json", "--state", "completed").stdout)
    assert [task["task_id"] for task in only["tasks"]] == [task_id]
    human = _invoke(cli_runner, project, "task", "list", "--workflow", "nmr_create", "--label", "meta")
    assert human.stdout.splitlines()[0].split("\t") == [
        "ID", "TASK", "LABEL", "STATE", "PROGRESS", "ATTEMPT", "EXECUTOR", "SCHEDULER ID"]
    assert len(human.stdout.splitlines()) == 3

    shown = _invoke(cli_runner, project, "task", "show", task_id, "--json")
    assert shown.exit_code == 0, shown.output
    summary = json.loads(shown.stdout)
    assert (summary["task_id"], summary["status"]) == (task_id, "completed")
    assert summary["metrics"]["executor_type"] == "controller"
    assert summary["metrics"]["message"].startswith("Imported 2 registry entries, 1 sequencing run")
    assert summary["store_path"].endswith("inputs.sqlite")  # create's tasks are in the inputs store
    details = words(_invoke(cli_runner, project, "task", "show", task_id, "--details").stdout)
    assert "Task %s · create" % task_id in details
    assert "Attempt ID %s/1" % task_id in details
    assert "Executor type controller" in details
    assert "Paths" in details and "Store" in details
    assert "nerd task logs %s" % task_id in details

    for command in (["task", "wait", task_id, "--json"], ["task", "watch", task_id], ["task", "logs", task_id]):
        result = _invoke(cli_runner, project, *command)
        assert result.exit_code == 0, (command, result.output)
    assert json.loads(_invoke(cli_runner, project, "task", "wait", task_id, "--json").stdout)["status"] == "completed"
    logged = _invoke(cli_runner, project, "task", "logs", task_id)
    assert "ran inside nerd and wrote no command log" in words(logged.stdout)

    # A task that ran inside nerd has no job to collect, cancel or retry.
    for action in ("collect", "cancel", "retry"):
        result = _invoke(cli_runner, project, "task", action, task_id)
        assert result.exit_code == 1, result.output
        assert "ran inside nerd, so there is nothing to %s" % action in result.stderr
    failed = _invoke(cli_runner, project, "task", "collect", task_id, "--json")
    assert failed.exit_code == 1
    failure = json.loads(failed.stdout)
    assert failure["status"] == "failed" and failure["workflow"] == "task_collect"
    assert "ran inside nerd" in failure["failures"][0]["message"]


def test_an_unknown_task_of_the_project_exits_1(cli_runner, project):
    result = _invoke(cli_runner, project, "task", "show", "tsk_" + "f" * 32)
    assert result.exit_code == 1
    assert "is not one of ppl_%s's tasks" % current_person() in result.stderr
    assert "hint: Run `nerd task list` to see your tasks." in result.stderr


def test_sync_run_json_is_one_result_and_cached_exits_0(cli_runner, project):
    config = write_create_config(project, untreated=True)
    first = cli_runner.invoke(app, ["run", "create", str(config), "--json"])
    assert first.exit_code == 0, first.output
    summary = json.loads(first.stdout)
    assert summary["schema_version"] == "2.0" and summary["status"] == "completed"
    assert summary["task_id"].startswith("tsk_")
    assert summary["log_path"].endswith(".log")

    cached = cli_runner.invoke(app, ["run", "create", str(config), "--json"])
    assert cached.exit_code == 0, cached.output
    assert json.loads(cached.stdout)["status"] == "cached"


@pytest.mark.parametrize(("level", "status", "code"), [("warn", "completed_with_warnings", 3), ("fail", "failed_qc", 1)])
def test_a_qc_threshold_sets_the_status_and_exit_code(cli_runner, project, level, status, code):
    # rg_1 has no untreated control; at least one is asked for.
    config = write_create_config(project, qc={"group_untreated_controls": {level: 1}})
    result = cli_runner.invoke(app, ["run", "create", str(config), "--json"])
    assert result.exit_code == code, result.output
    summary = json.loads(result.stdout)
    assert summary["status"] == status
    check = next(c for c in summary["checks"] if c["name"] == "group_untreated_controls")
    assert (check["status"], check["observed"]) == (level, 0)


def test_partial_success_exits_2(cli_runner, project, monkeypatch):
    from nerd.reporting.summary import TaskSummary
    from nerd.tasks import service

    def partial(workflow, config, **kwargs):
        return service.TaskOutcome(workflow, "partial_success", "tsk_" + "0" * 32,
                                   summary=TaskSummary(status="partial_success", workflow=workflow))

    monkeypatch.setattr(service, "run_task", partial)
    config = write_create_config(project)
    result = cli_runner.invoke(app, ["run", "create", str(config), "--json"])
    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["status"] == "partial_success"


def test_a_bad_config_exits_1_with_one_json_failure(cli_runner, project):
    config = project / "bad.yaml"
    config.write_text("run:\n  label: bad\ncreate:\n  sampels: []\n")
    human = cli_runner.invoke(app, ["run", "create", str(config)])
    assert human.exit_code == 1
    assert "Run failed:" in human.stderr and "samples" in human.stderr  # the did-you-mean
    assert "Traceback" not in human.output

    result = cli_runner.invoke(app, ["run", "create", str(config), "--json"])
    assert result.exit_code == 1
    summary = json.loads(result.stdout)
    assert summary["status"] == "failed" and summary["workflow"] == "create"
    assert summary["failures"][0]["code"] == "execution_failed"
    assert list((project / "outputs").iterdir()) == []  # nothing was claimed or written, not even a log
    assert not (project / ".nerd" / "results").exists()


def test_export_probe_timecourse_is_refused_and_task_ids_are_strings(cli_runner, project):
    renamed = _invoke(cli_runner, project, "export", "probe_timecourse", "--all")
    assert renamed.exit_code == 2
    assert "`nerd export probe_timecourse` was renamed `nerd export timecourse`." in renamed.stderr
    assert "hint:" in renamed.stderr

    integer = _invoke(cli_runner, project, "export", "timecourse", "--task-id", "1")
    assert integer.exit_code == 2
    assert "'1' is not a task ID" in integer.stderr
