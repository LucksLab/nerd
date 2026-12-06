"""Workflow names, their aliases and removed names, and command-line option aliases."""

import pytest
from typer.main import get_command

from nerd import specs
from nerd.cli import app
from nerd.commands.describe import WORKFLOW_SUMMARIES
from nerd.tasks.service import TASKS
from tests.helpers_cli import cli_project, import_meta, words

WORKFLOWS = ("create", "mut_count", "timecourse", "nmr_kinetic_fit", "tempgrad")


def _command(*path):
    command = get_command(app)
    for name in path:
        command = command.commands[name]
    return command


def _option_spellings(*path):
    return {parameter.name: set(parameter.opts) for parameter in _command(*path).params}


def test_run_lists_the_declared_workflows_and_their_alias(cli_runner):
    assert tuple(specs.WORKFLOW_SPECS) == WORKFLOWS
    assert tuple(WORKFLOW_SUMMARIES) == WORKFLOWS
    assert set(TASKS) == set(WORKFLOWS)
    assert specs.ALIASES == {"nmr_create": "create"}
    assert "submit" not in get_command(app).commands  # `nerd run --detach` submits

    help_text = words(cli_runner.invoke(app, ["run", "--help"]).output)
    for name in WORKFLOWS[1:]:
        assert "%s - %s" % (name, WORKFLOW_SUMMARIES[name]) in help_text
    assert "create - " not in help_text
    assert "Inputs are imported with nerd create samples|nmr|group." in help_text


@pytest.mark.parametrize(
    ("old", "message"),
    [
        ("probe_timecourse", "`probe_timecourse` was renamed `timecourse`."),
        ("tempgrad_fit", "`tempgrad_fit` was renamed `tempgrad`."),
        ("drop", "`drop` was removed:"),
        ("probe_tc_kinetics", "No workflow 'probe_tc_kinetics'."),
        ("tc_free", "No workflow 'tc_free'."),
        ("nmr_deg_kinetics", "No workflow 'nmr_deg_kinetics'."),
        ("nmr_add_kinetics", "No workflow 'nmr_add_kinetics'."),
    ],
)
def test_removed_workflow_names_exit_2_naming_the_replacement(cli_runner, tmp_path, old, message):
    assert old not in TASKS
    config_path = tmp_path / "config.yaml"
    config_path.write_text("{}\n")

    result = cli_runner.invoke(app, ["run", old, str(config_path)])
    assert result.exit_code == 2, result.output
    assert "Error: %s" % message in result.stderr
    assert "hint: Workflows: create, mut_count, timecourse, nmr_kinetic_fit, tempgrad" in result.stderr
    if old == "drop":
        assert "exclude:" in result.stderr

    # `nerd task list --workflow` reads names the same way, before opening anything.
    listed = cli_runner.invoke(app, ["task", "list", "--workflow", old])
    assert listed.exit_code == 2
    assert message in listed.stderr


def test_run_create_and_nmr_create_name_their_replacements(cli_runner, tmp_path):
    root = cli_project(tmp_path / "proj")
    assert specs.workflow_name("nmr_create") == "create"
    result = import_meta(cli_runner, root, "--dry-run")
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("create (dry run): nothing was written")

    for old, new in (("create", "nerd create samples"), ("nmr_create", "nerd create nmr")):
        renamed = cli_runner.invoke(app, ["run", old, str(root / "meta.yaml"), "--dry-run"])
        assert renamed.exit_code == 2, renamed.output
        assert "Error: `nerd run %s` was replaced by `%s`." % (old, new) in renamed.stderr
        assert "hint: Import a sample sheet or create config with `nerd create samples`" in renamed.stderr

    # A create config given to a step names the command that imports it (a config error: exit 1).
    step = cli_runner.invoke(app, ["run", "mut_count", str(root / "meta.yaml"), "--dry-run"])
    assert step.exit_code == 1, step.output
    assert "Run failed: meta.yaml imports inputs; `nerd run` runs steps." in step.stderr
    assert "hint: Import it with `nerd create samples meta.yaml`." in step.stderr


def test_current_short_option_aliases_are_characterized():
    root_options = {parameter.name: set(parameter.opts) for parameter in get_command(app).params}

    assert root_options["verbose"] == {"--verbose", "-v"}
    assert root_options["quiet"] == {"--quiet", "-q"}
    assert _option_spellings("run")["profile"] == {"--profile", "-p"}
    assert _option_spellings("task", "logs")["tail"] == {"--tail", "-n"}
    assert _option_spellings("task", "list")["label"] == {"--label", "-l"}
    assert _option_spellings("task", "list")["state"] == {"--state", "-s"}
    assert _option_spellings("task", "list")["workflow"] == {"--workflow", "--task", "-w"}
    assert _option_spellings("doctor")["profile"] == {"--profile", "-p"}
    assert _option_spellings("image", "prepare")["profile"] == {"--profile", "-p"}
    assert _option_spellings("image", "inspect")["profile"] == {"--profile", "-p"}
    assert _option_spellings("plugin", "doctor", "shapemapper")["profile"] == {"--profile", "-p"}
    assert _option_spellings("export", "mut_count")["group"] == {"--group", "-g"}
    assert _option_spellings("export", "timecourse")["output"] == {"--output", "-o"}
