"""nerd --help, nerd create samples into a project's inputs store, and an unknown workflow."""

from nerd.cli import app
from tests.helpers_cli import cli_project, inputs_rows, write_create_config


def _listed_commands(help_text: str) -> set:
    """Return the first word of each help line, ignoring Rich box characters.

    This keeps the assertions independent of whether Typer renders help with
    Rich panels or as plain Click text.
    """
    names = set()
    for line in help_text.splitlines():
        stripped = line.strip().strip("│╭╮╰╯─").strip()
        if stripped:
            names.add(stripped.split()[0])
    return names


def test_cli_help_lists_commands(cli_runner):
    result = cli_runner.invoke(app, ["--help"])
    # Click 8.2+ exits 2 for a no_args_is_help group; older Click exits 0.
    no_args = cli_runner.invoke(app, [])
    assert result.exit_code == 0
    assert no_args.exit_code in (0, 2)
    assert "Usage" in no_args.output
    assert {"run", "task"} <= _listed_commands(no_args.output)
    assert "Usage" in result.stdout
    assert "Run a step now" in result.stdout
    assert "durable tasks" in result.stdout
    commands = _listed_commands(result.stdout)
    assert {"create", "run", "results", "task", "status", "query", "db", "export"} <= commands
    # `nerd run --detach` submits; `nerd status` is the project QC matrix.
    assert "submit" not in commands


def test_cli_run_create_populates_the_inputs_store(cli_runner, tmp_path):
    root = cli_project(tmp_path / "proj")
    cfg_path = write_create_config(root)

    result = cli_runner.invoke(app, ["create", "samples", str(cfg_path)])
    assert result.exit_code == 0, result.output

    assert inputs_rows(root, "SELECT disp_name FROM constructs") == [("test_construct",)]
    assert inputs_rows(root, "SELECT disp_name FROM buffers") == [("test_buffer",)]
    assert inputs_rows(root, "SELECT run_name FROM sequencing_runs") == [("RUN001",)]
    assert inputs_rows(root, "SELECT sample_name, fq_dir FROM samples ORDER BY sample_name") == [
        ("sample_1", "experiment:fastqs"), ("sample_2", "experiment:fastqs")]
    assert inputs_rows(root, "SELECT label FROM reaction_groups") == [("rg_1",)]
    assert inputs_rows(root, "SELECT task_name, label, state FROM core_tasks") == [("create", "cli_run", "completed")]
    assert not (root / ".nerd" / "results").exists()  # create writes only the inputs store

    # output_dir is relative to the config, and the run log goes under it.
    assert (root / "outputs" / "run_logs").is_dir()
    assert any((root / "outputs" / "cli_run" / "create").iterdir())


def test_cli_run_unknown_workflow_errors(cli_runner, tmp_path):
    cfg_path = write_create_config(tmp_path)
    result = cli_runner.invoke(app, ["run", "nonexistent_step", str(cfg_path)])
    assert result.exit_code == 2
    assert "Error: No workflow 'nonexistent_step'." in result.stderr
    assert "hint: Workflows: create, mut_count, timecourse, nmr_kinetic_fit, tempgrad." in result.stderr
    assert not (tmp_path / "outputs").exists()
