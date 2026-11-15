import sqlite3
from pathlib import Path

import yaml

from nerd.cli import app


def _write_create_config(base_dir: Path) -> Path:
    """
    Create a minimal yet valid create-task configuration and return its path.
    This mirrors the structure that CreateTask.prepare expects on disk.
    """
    output_dir = base_dir / "outputs"
    label = "cli_run"
    label_dir = output_dir / label
    fq_dir = base_dir / "fastqs"

    fq_dir.mkdir(parents=True, exist_ok=True)
    (fq_dir / "R1.fastq.gz").write_text("placeholder\n")
    (fq_dir / "R2.fastq.gz").write_text("placeholder\n")

    cfg = {
        "run": {
            "label": label,
            "output_dir": str(output_dir),
            "backend": "local",
        },
        "create": {
            "constructs": {
                "family": "TestFamily",
                "name": "TestConstruct",
                "version": 1,
                "sequence": "ACGT",
                "disp_name": "test_construct",
            },
            "buffers": {
                "name": "TestBuffer",
                "pH": 7.0,
                "composition": "Mock buffer",
                "disp_name": "test_buffer",
            },
            "sequencing_runs": {
                "run_name": "RUN001",
                "date": "20240101",
                "sequencer": "Illumina_MiSeq",
                "run_manager": "Tester",
            },
            "samples": [
                {
                    "sample_name": "sample_1",
                    "fq_dir": "fastqs",
                    "r1_file": "R1.fastq.gz",
                    "r2_file": "R2.fastq.gz",
                    "reaction_group": "rg_1",
                    "temperature": 42,
                    "replicate": 1,
                    "reaction_time": 20,
                    "probe": "dms",
                    "probe_concentration": 0.01,
                    "rt_protocol": "standard",
                    "treated": 1,
                    "construct": "test_construct",
                    "buffer": "test_buffer",
                    "done_by": "Tester",
                }
            ],
        },
    }

    cfg_path = base_dir / "create_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    return cfg_path


def _listed_commands(help_text: str) -> set[str]:
    """Return the first word of each help line, ignoring Rich box characters.

    This keeps the assertions independent of whether Typer renders help with
    Rich panels or as plain Click text.
    """
    names = set()
    for line in help_text.splitlines():
        stripped = line.strip().strip("\u2502\u256d\u256e\u2570\u256f\u2500").strip()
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
    no_args_commands = _listed_commands(no_args.output)
    assert {"run", "task"} <= no_args_commands
    assert "Usage" in result.stdout
    assert "scientific workflow" in result.stdout
    assert "durable tasks" in result.stdout
    commands = _listed_commands(result.stdout)
    assert {"run", "task"} <= commands
    # submit lives under `nerd task`; `nerd status` is the project QC matrix.
    assert "submit" not in commands
    assert "status" in commands


def test_cli_run_create_populates_database(cli_runner, tmp_path):
    cfg_path = _write_create_config(tmp_path)
    db_path = tmp_path / "nerd.sqlite"

    result = cli_runner.invoke(app, ["--db", str(db_path), "run", "create", str(cfg_path)])
    assert result.exit_code == 0, result.stdout

    assert db_path.is_file()

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        assert cur.execute("SELECT COUNT(*) FROM meta_constructs").fetchone()[0] == 1
        assert cur.execute("SELECT COUNT(*) FROM meta_buffers").fetchone()[0] == 1
        assert cur.execute("SELECT COUNT(*) FROM sequencing_samples").fetchone()[0] == 1
        assert cur.execute("SELECT COUNT(*) FROM probe_reaction_groups").fetchone()[0] == 1
    finally:
        conn.close()

    run_logs = cfg_path.parent / "outputs" / "run_logs"
    assert run_logs.is_dir()


def test_cli_run_unknown_step_errors(cli_runner, tmp_path):
    cfg_path = _write_create_config(tmp_path)
    result = cli_runner.invoke(app, ["run", "nonexistent_step", str(cfg_path)])
    assert result.exit_code != 0
    message = result.output.lower()
    assert "invalid value" in message
