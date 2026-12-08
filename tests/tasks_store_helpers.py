"""Shared helpers for the tests of nerd.tasks (tests/test_tasks_store_*.py).

A test project is a folder with ``.nerd/experiment.toml`` naming its owner and
UUID, and a local executor. The demo's create configs import into it (with
a lab holding the demo's probes), and ``scripts/demo_stubs/shapemapper``
stands in for ShapeMapper, as in ``scripts/run_demo.sh``: it writes the
fourU WT fixture profiles for every sample, so mut_count runs end to end
and the numbers mean nothing.

:class:`FakeCluster` replaces the subprocess calls of the ``ssh_slurm``
executor (ssh and rsync) with a "remote" folder on this computer, where
``sbatch`` runs the job script at once.
"""

from __future__ import annotations

import glob
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import yaml

from nerd import ids
from nerd.project import render_project_toml
from nerd.scheduler.executors import RESULT_FILE, SSHSlurmExecutor
from nerd.tasks.session import Session, open_session
from tests.inputs_helpers import make_lab

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "demo_folder"
DEMO_CONFIGS = DEMO / "01_create_samples" / "configs"
STUB_DIR = REPO / "scripts" / "demo_stubs"
#: The demo's melted reaction groups (04_run_mutcounts counts these).
MELTED = ["70_3", "75_3", "80_3"]


def new_project(tmp_path: Path, owner: str = "ekc", *, name: str = "EKC.07.00.001",
                executors: Optional[Mapping[str, Mapping[str, Any]]] = None, root: Optional[Path] = None,
                with_uuid: bool = True) -> Path:
    """A project folder owned by ``owner``, with a local executor (and ``executors``).

    ``root`` writes the project file into an existing folder (a
    :class:`tests.steps_helpers.Project`, whose inputs store holds the UUID:
    pass ``with_uuid=False``).
    """
    root = Path(root) if root is not None else Path(tmp_path) / "proj"
    (root / ".nerd").mkdir(parents=True, exist_ok=True)
    text = render_project_toml(name, owner=owner, project_uuid=ids.new_id("experiment") if with_uuid else None)
    for profile, options in (executors or {}).items():
        text += "\n[executors.%s]\n" % profile
        for key, value in options.items():
            text += "%s = %s\n" % (key, json.dumps(value))
    (root / ".nerd" / "experiment.toml").write_text(text, encoding="utf-8")
    return root


def session(root: Path, person: str = "ekc") -> Session:
    return open_session(root, person)


def stub_on_path(monkeypatch) -> None:
    """Put the ShapeMapper stub first on PATH (jobs inherit it)."""
    monkeypatch.setenv("PATH", "%s%s%s" % (STUB_DIR, os.pathsep, os.environ.get("PATH", "")))


def write_config(root: Path, name: str, data: Mapping[str, Any]) -> Path:
    """A YAML config in the project's ``configs/`` folder."""
    path = Path(root) / "configs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(data), sort_keys=False), encoding="utf-8")
    return path


def import_demo(root: Path, tmp_path: Path, *, owner: str = "ekc", nmr: bool = False) -> List[Any]:
    """Import the demo's constructs, buffers, runs and probing samples (and NMR deg reactions)."""
    from nerd.tasks.service import run_task

    lab = make_lab(Path(tmp_path))
    configs = ["create_meta.yaml", "create_probing_samples.yaml"]
    if nmr:
        configs.append("create_nmr_deg_samples.yaml")
    outcomes = []
    for name in configs:
        outcome = run_task("create", DEMO_CONFIGS / name, project=root, person=owner, task_kwargs={"lab": lab})
        assert outcome.status in ("completed", "completed_with_warnings"), outcome.summary.failures[:3]
        outcomes.append(outcome)
    return outcomes


def mut_count_config(groups: Iterable[str] = MELTED, **block: Any) -> Dict[str, Any]:
    """The demo's 04_run_mutcounts config (stub ShapeMapper on PATH) for ``groups``."""
    settings = {"plugin": "shapemapper", "tool": {"bin": "shapemapper", "execution": "native", "version": "2.3"},
                "reaction_groups": list(groups), "params": {"dms_mode": True, "amplicon": True, "n_proc": 1}}
    settings.update(block)
    return {"run": {"label": "mut_count"}, "mut_count": settings}


def query(path: Path, sql: str, params: Iterable[Any] = ()) -> List[sqlite3.Row]:
    conn = sqlite3.connect("%s?mode=ro" % Path(path).resolve().as_uri(), uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql, tuple(params)).fetchall()
    finally:
        conn.close()


def results_file(root: Path, person: str = "ekc") -> Path:
    return Path(root) / ".nerd" / "results" / ("%s.sqlite" % person)


def statuses(root: Path, step: str, person: str = "ekc") -> Dict[str, int]:
    """Result status -> count for one step in a person's results file."""
    return {str(r[0]): int(r[1]) for r in query(results_file(root, person),
                                                "SELECT status, COUNT(*) FROM results WHERE step = ? GROUP BY status",
                                                (step,))}


def dead_pid() -> int:
    """The PID of a process that has exited."""
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


class FakeCluster:
    """ssh and rsync for :class:`SSHSlurmExecutor`, over a folder on this computer.

    ``sbatch`` runs the job script at once (with ``bash``, in its work
    directory, its log in ``command.log``); ``squeue`` finds nothing, so
    ``sacct`` reports COMPLETED or FAILED from the job's result file.
    ``commands`` lists every remote command, for assertions.
    """

    def __init__(self, monkeypatch, host: str = "fakehpc") -> None:
        self.host = host
        self.commands: List[List[str]] = []
        self.jobs: Dict[str, Path] = {}
        self.cancelled: set = set()
        #: False: sbatch queues the job and never runs it (sacct says RUNNING until cancelled).
        self.run_jobs = True
        #: Set: sbatch refuses with this message.
        self.refuse: Optional[str] = None
        cluster = self

        def _run(executor, args, timeout: int = 30):
            return cluster.run(list(args))

        monkeypatch.setattr(SSHSlurmExecutor, "_run", _run)

    @staticmethod
    def _done(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess([], returncode, stdout, stderr)

    def run_script(self, workdir: Path) -> None:
        """Run a submitted job's script now (for a cluster whose ``run_jobs`` is off)."""
        workdir = Path(workdir)
        with (workdir / "command.log").open("ab") as log:
            subprocess.run(["bash", str(workdir / ".nerd-job.sh")], cwd=str(workdir), stdout=log,
                           stderr=subprocess.STDOUT, check=False)

    def _local(self, text: str) -> str:
        prefix = "%s:" % self.host
        return text[len(prefix):] if text.startswith(prefix) else text

    def run(self, args: List[str]) -> subprocess.CompletedProcess:
        if args[0] == "ssh":
            return self.remote(shlex.split(args[-1]))
        if args[0] == "rsync":
            return self.rsync(args)
        raise AssertionError("unexpected command %s" % args)

    def remote(self, command: List[str]) -> subprocess.CompletedProcess:
        self.commands.append(command)
        name = command[0]
        if name == "mkdir":
            Path(command[-1]).mkdir(parents=True, exist_ok=True)
            return self._done()
        if name == "sbatch":
            if self.refuse:
                return self._done(1, stderr=self.refuse)
            workdir = Path(command[command.index("--chdir") + 1])
            job_id = str(4000 + len(self.jobs))
            self.jobs[job_id] = workdir
            if self.run_jobs:
                with (workdir / "command.log").open("ab") as log:
                    subprocess.run(["bash", command[-1]], cwd=str(workdir), stdout=log, stderr=subprocess.STDOUT,
                                   check=False)
            return self._done(stdout="%s\n" % job_id)
        if name == "squeue":
            return self._done()
        if name == "sacct":
            job_id = command[command.index("-j") + 1]
            if job_id in self.cancelled:
                return self._done(stdout="CANCELLED by 501|0:0|2026-01-01T00:00:00|2026-01-01T00:01:00\n")
            result = self.jobs[job_id] / RESULT_FILE
            if not result.exists():
                return self._done(stdout="RUNNING|0:0|2026-01-01T00:00:00|\n")
            code = int(json.loads(result.read_text())["exit_code"])
            state = "COMPLETED" if code == 0 else "FAILED"
            return self._done(stdout="%s|%d:0|2026-01-01T00:00:00|2026-01-01T00:01:00\n" % (state, code))
        if name == "tail":
            path = Path(command[-1])
            return self._done(stdout=path.read_text() if path.exists() else "")
        if name == "scancel":
            self.cancelled.add(command[-1])
            return self._done()
        raise AssertionError("unexpected remote command %s" % command)

    def rsync(self, args: List[str]) -> subprocess.CompletedProcess:
        src, dst = self._local(args[-2]), self._local(args[-1])
        if "--relative" in args:
            base, _, pattern = src.partition("/./")
            matched = [Path(p) for p in glob.glob(os.path.join(base, pattern))]
            for path in matched:
                target = Path(dst) / path.relative_to(base)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
            return self._done(0 if matched else 23)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return self._done()
