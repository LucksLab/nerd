"""Shared helpers for the CLI tests (tests/test_cli*.py and friends).

A CLI project is made with ``project_new``, like ``nerd project new``: its
owner is whoever runs the tests (the isolated user config from conftest
names no NetID, so it is the OS login), so ``nerd create samples`` may import
into it.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

from nerd.cli import app

#: One construct (wt), buffer (buf) and sequencing run (r1).
META = (
    "run:\n  label: meta\ncreate:\n"
    "  constructs:\n    - {family: f, name: WT, version: 1, sequence: ACGU, disp_name: wt}\n"
    "  buffers:\n    - {name: bis, pH: 6.5, composition: x, disp_name: buf}\n"
    "  sequencing_runs:\n    - {run_name: r1, date: '240101', sequencer: MiSeq, run_manager: EKC}\n"
)

TASK_ID = "tsk_" + "0" * 31 + "41"


def cli_project(root: Path, name: str = "cli") -> Path:
    """A new project, with its empty inputs store, owned by whoever runs the tests."""
    from nerd.settings.services import project_new

    project_new(root, name=name)
    return root


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def import_meta(cli_runner, root: Path, *args: str):
    """``nerd create samples meta.yaml`` (with ``args``): imports wt, buf and r1; returns the result."""
    return cli_runner.invoke(app, ["create", "samples", str(write(root / "meta.yaml", META)), *args])


def write_create_config(base_dir: Path, *, label: str = "cli_run", untreated: bool = False,
                        qc: Optional[Mapping[str, Any]] = None) -> Path:
    """A create config in ``base_dir`` (with its FASTQs): one construct, buffer and run, and group rg_1.

    rg_1 has two treated samples (20 and 40 s; a group needs a condition
    that varies among its treated samples) and, with ``untreated``, an
    untreated control. ``qc`` becomes the create block's ``qc:``.
    """
    samples = [(1, 20, 1), (2, 40, 1)] + ([(3, 40, 0)] if untreated else [])
    fq_dir = base_dir / "fastqs"
    fq_dir.mkdir(parents=True, exist_ok=True)
    for n, _, _ in samples:
        for read in ("R1", "R2"):
            (fq_dir / ("s%d_%s.fastq.gz" % (n, read))).write_text("placeholder\n")
    block: Dict[str, Any] = {
        "constructs": {"family": "TestFamily", "name": "TestConstruct", "version": 1, "sequence": "ACGT",
                       "disp_name": "test_construct"},
        "buffers": {"name": "TestBuffer", "pH": 7.0, "composition": "Mock buffer", "disp_name": "test_buffer"},
        "sequencing_runs": {"run_name": "RUN001", "date": "20240101", "sequencer": "Illumina_MiSeq",
                            "run_manager": "Tester"},
        "samples": [{
            "sample_name": "sample_%d" % n, "fq_dir": "fastqs", "r1_file": "s%d_R1.fastq.gz" % n,
            "r2_file": "s%d_R2.fastq.gz" % n, "reaction_group": "rg_1", "temperature": 42, "replicate": 1,
            "reaction_time": time, "probe": "dms", "probe_concentration": 0.01, "rt_protocol": "standard",
            "treated": treated, "construct": "test_construct", "buffer": "test_buffer", "done_by": "Tester",
        } for n, time, treated in samples],
    }
    if qc is not None:
        block["qc"] = dict(qc)
    cfg = {"run": {"label": label, "output_dir": "outputs"}, "create": block}
    return write(base_dir / ("%s.yaml" % label), yaml.safe_dump(cfg, sort_keys=False))


def inputs_rows(root: Path, sql: str) -> List[Tuple[Any, ...]]:
    """Rows of a query on the project's inputs store, opened read-only."""
    path = Path(root) / ".nerd" / "inputs.sqlite"
    conn = sqlite3.connect("%s?mode=ro" % path.resolve().as_uri(), uri=True)
    try:
        return [tuple(row) for row in conn.execute(sql)]
    finally:
        conn.close()


def task_row(task_id: str = TASK_ID, **fields: Any) -> Dict[str, Any]:
    """A task overview as ``nerd.tasks.service.show_task`` returns it, for tests that fake the service."""
    row = {
        "task_id": task_id, "task_name": "create", "task_state": "submitted", "try_index": 1,
        "scheduler_attempt_id": "%s/1" % task_id, "scheduler_state": "queued",
        "executor_profile": "quest", "executor_type": "ssh_slurm", "scheduler_id": "fake-41",
        "exit_code": None, "error": None,
    }
    row.update(fields)
    return row


def words(text: str) -> str:
    """Text with runs of whitespace (Rich's padding and wrapping) collapsed to one space."""
    return " ".join(text.split())


__all__ = ["META", "TASK_ID", "cli_project", "write", "import_meta", "write_create_config", "inputs_rows",
           "task_row", "words"]
