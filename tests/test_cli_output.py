"""Semantic CLI help/output assertions that avoid Rich rendering snapshots."""

import pytest
from typer.main import get_command

from nerd import specs
from nerd.cli import app
from nerd.commands.task import _show_task_row
from tests.helpers_cli import TASK_ID, cli_project, task_row, words


TOP_LEVEL_COMMANDS = {
    "create", "run", "results", "init", "demo", "config", "task", "plugin", "image", "db", "webui", "ui", "upgrade", "export",
    "query", "status", "samples", "doctor", "describe", "setup", "lab", "experiment", "executor", "defaults",
}
#: 0.2's top-level wrappers: `nerd run --detach` and `nerd task ...` replace them.
REMOVED_WRAPPERS = {"submit", "logs", "cancel", "collect", "retry", "prepare-image", "ls"}


def test_top_level_help_and_command_inventory(cli_runner):
    root = get_command(app)
    result = cli_runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert set(root.commands) == TOP_LEVEL_COMMANDS
    assert not any(getattr(command, "hidden", False) for command in root.commands.values())
    normalized_help = words(result.output)
    assert "NERD: A toolkit for quantitative analysis of RNA reactivity, energetics, and kinetics" in normalized_help
    for command_name in TOP_LEVEL_COMMANDS:
        assert command_name in normalized_help
    for removed in REMOVED_WRAPPERS:
        assert cli_runner.invoke(app, [removed]).exit_code == 2


@pytest.mark.parametrize(
    ("command_name", "semantic_help"),
    [
        ("run", "Run a step now, or submit it with --detach"),
        ("create", "Import inputs: samples, NMR reactions and reaction groups"),
        ("results", "pick, reject or unpick your own"),
        ("task", "manage your durable tasks"),
        ("plugin", "plugin maintenance"),
        ("image", "immutable tool images"),
        ("db", "experiment's store files (read-only)"),
        ("export", "Export results as CSV"),
    ],
)
def test_relevant_subcommand_help_remains_available(cli_runner, command_name, semantic_help):
    result = cli_runner.invoke(app, [command_name, "--help"])

    assert result.exit_code == 0
    normalized_help = words(result.output)
    assert "Usage" in normalized_help
    assert semantic_help in normalized_help


def test_hidden_removed_subcommands_stay_out_of_help(cli_runner):
    db_help = cli_runner.invoke(app, ["db", "--help"]).output
    export_help = cli_runner.invoke(app, ["export", "--help"]).output
    assert "migrate" not in db_help
    assert "probe_timecourse" not in export_help
    assert {"info", "schema", "summary", "check"} <= set(words(db_help).split())
    assert {"mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit"} <= set(words(export_help).split())


def test_bare_run_guides_instead_of_erroring(cli_runner):
    result = cli_runner.invoke(app, ["run"])

    assert result.exit_code == 0, result.output
    normalized_help = words(result.output)
    assert "Error" not in result.output
    assert "Run a step now" in normalized_help
    for name in specs.WORKFLOW_SPECS:
        assert name in normalized_help  # the steps, and `nerd create` for inputs


def test_run_create_names_its_replacement(cli_runner):
    result = cli_runner.invoke(app, ["run", "create"])

    assert result.exit_code == 2
    assert "Error: `nerd run create` was replaced by `nerd create samples`." in result.stderr


def test_detached_run_output_exposes_durable_identifiers(cli_runner, tmp_path, monkeypatch):
    from nerd.tasks import service

    root = cli_project(tmp_path / "proj")
    config_path = root / "config.yaml"
    config_path.write_text(
        "run:\n  label: submit-test\n"
        "executors:\n  quest:\n    type: local\n  laptop:\n    type: local\n"
        "mut_count:\n  reaction_groups: [rg_1]\n"
    )

    def fake_submit_task(workflow, config, *, executor=None, project=None, **kwargs):
        return service.TaskOutcome(workflow, "submitted", TASK_ID, detached=True)

    def fake_show_task(session, task_id, *, refresh=True):
        return task_row(task_id, task_name="mut_count", executor_type="local")

    monkeypatch.setattr(service, "submit_task", fake_submit_task)
    monkeypatch.setattr(service, "show_task", fake_show_task)
    result = cli_runner.invoke(app, ["run", "mut_count", str(config_path), "--detach", "--profile", "quest"])

    assert result.exit_code == 0, result.output
    normalized = words(result.output)
    for semantic_field in (
        "Task %s · mut_count" % TASK_ID,
        "Status submitted",
        "Executor quest · job fake-41",
        "Attempt 1",
        "Next",
        "nerd task logs %s" % TASK_ID,
        "nerd task watch %s" % TASK_ID,
        "nerd task cancel %s" % TASK_ID,
    ):
        assert semantic_field in normalized
    assert "Attempt ID" not in normalized


def test_remote_task_output_hides_internal_paths_until_requested(capsys):
    row = task_row(
        task_name="mut_count", task_state="running", try_index=3, scheduler_attempt_id=TASK_ID + "/3",
        scheduler_state="running", scheduler_id="3675949", task_message="RUNNING",
        unit_label="HIV_U4_1_HIV_U4", output_dir="/local/output", remote_workdir="/scratch/remote-run",
        log_path="/local/output/command.log", store="/proj/.nerd/results/ekc.sqlite",
    )

    _show_task_row(row, no_color=True)
    concise = words(capsys.readouterr().out)
    assert "Task %s · mut_count" % TASK_ID in concise
    assert "quest · Slurm job 3675949" in concise
    assert "Work unit HIV_U4_1_HIV_U4" in concise
    assert "Message RUNNING" not in concise  # the same as the state
    assert "Attempt ID" not in concise
    assert "/local/output" not in concise
    assert "/scratch/remote-run" not in concise
    assert ".sqlite" not in concise

    _show_task_row(row, detailed=True, no_color=True)
    detailed = words(capsys.readouterr().out)
    assert "Attempt ID %s/3" % TASK_ID in detailed
    assert "Executor type ssh_slurm" in detailed
    assert "Remote work /scratch/remote-run" in detailed
    assert "Log /local/output/command.log" in detailed
    assert "Store /proj/.nerd/results/ekc.sqlite" in detailed


def test_controller_task_names_its_process_and_offers_retry_when_failed(capsys):
    row = task_row(task_name="timecourse", task_state="failed", executor_profile="controller",
                   executor_type="controller", scheduler_id="host:4242", scheduler_state="validation_failed",
                   exit_code=1, task_message="ValueError: no sites")
    _show_task_row(row, no_color=True)
    output = words(capsys.readouterr().out)
    assert "Executor controller · process host:4242" in output
    assert "Exit code 1" in output
    assert "Message ValueError: no sites" in output
    assert "nerd task retry %s" % TASK_ID in output
    assert "nerd task watch" not in output


def test_remote_batch_table_omits_per_unit_log_paths(capsys):
    child = "tsk_" + "0" * 30 + "%d"
    row = {
        "is_parent": True,
        "task_id": TASK_ID,
        "task_name": "mut_count",
        "task_state": "running",
        "counts": {"completed": 1, "running": 1},
        "total_units": 2,
        "output_dir": "/local/output",
        "scheduler_state": "batch",
        "children": [
            {"unit_label": "HIV_A27C_1", "task_state": "completed", "task_id": child % 37,
             "scheduler_id": "3673074", "log_path": "/local/output/rg-1/command.log"},
            {"unit_label": "HIV_U4_1_HIV_U4", "task_state": "running", "task_id": child % 45,
             "scheduler_id": "3673228", "log_path": "/local/output/rg-9/command.log"},
        ],
    }

    _show_task_row(row, no_color=True)
    output = words(capsys.readouterr().out)
    assert "Progress 1/2 complete · 0 failed" in output
    assert "UNIT STATE TASK SCHEDULER JOB" in output
    assert "HIV_U4_1_HIV_U4 running %s 3673228" % (child % 45) in output
    assert "LOG" not in output
    assert "command.log" not in output
