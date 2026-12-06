"""Shared helpers for the lifecycle, executor and QC tests of the 0.3 task layer.

The smallest real task is an NMR degradation fit: two reactions (25 and 30
C, from the demo's traces) inserted into an inputs store, fitted in this
process in well under a second. It stands in for "a task run with ``nerd
run``" wherever a test needs one that is recorded in a results file.

:class:`FileJobHandler` is a :class:`~nerd.scheduler.lifecycle.TaskHandler`
for jobs that are plain shell commands: it lets the scheduler tests drive
the generic lifecycle (submit, reconcile, collect, cancel, retry, wait,
watch) over a :class:`~nerd.tasks.records.StoreTaskRecords` without any
step or inputs.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Tuple

from nerd.scheduler.models import JobSpec
from nerd.steps.stores import inputs_path
from nerd.store import open_store
from nerd.tasks.records import StoreTaskRecords
from tests.steps_helpers import NMR_DEG, Project, count, time_course
from tests.tasks_store_helpers import new_project, write_config

PROJECT_UUID = "prj_" + "0" * 31 + "1"


def nmr_fit_config(**block: Any) -> Dict[str, Any]:
    """An nmr_kinetic_fit config for the degradation reactions (``block`` adds to its block)."""
    settings = {"fit_type": "degradation", "plugin": "lmfit_deg", "species": "dms"}
    settings.update(block)
    return {"run": {"label": "nmr"}, "nmr_kinetic_fit": settings}


def nmr_project(tmp_path: Path, temperatures=(25, 30), *, executors: Optional[Mapping[str, Any]] = None,
                **block: Any) -> Tuple[Path, Path]:
    """(project root, fit config): NMR degradation reactions in a project owned by ``ekc``."""
    project = Project(Path(tmp_path) / "proj")
    for temperature in temperatures:
        project.add_nmr_reaction(float(temperature), 1, NMR_DEG / ("dms_schwalbe_%dC_rep1.csv" % temperature))
    project.close()
    root = new_project(tmp_path, root=project.root, with_uuid=False, executors=executors)
    return root, write_config(root, "fit.yaml", nmr_fit_config(**block))


def add_nmr_reaction(root: Path, temperature: float) -> str:
    """Add one degradation reaction to an existing project's inputs store."""
    conn = open_store(inputs_path(root), "inputs")
    try:
        # Project.add_nmr_reaction only needs the connection.
        return Project.add_nmr_reaction(SimpleNamespace(conn=conn), float(temperature), 1,
                                        NMR_DEG / ("dms_schwalbe_%dC_rep1.csv" % temperature))
    finally:
        conn.close()


def timecourse_project(tmp_path: Path, groups=(("warm", 45.0), ("cold", 25.0))) -> Tuple[Path, Dict[str, Any]]:
    """(project root, label -> time course): synthetic time-axis groups with mut_count results."""
    project = Project(Path(tmp_path) / "proj")
    made = {label: time_course(project, label, temperature) for label, temperature in groups}
    ws = project.workspace()
    for group in made.values():
        count(ws, group["samples"], group["rates"], Path(tmp_path) / "counts")
    ws.close()
    project.close()
    return new_project(tmp_path, root=project.root, with_uuid=False), made


def store_records(tmp_path: Path, person: str = "ekc") -> StoreTaskRecords:
    """A results file's task records, outside any project (for the generic lifecycle)."""
    return StoreTaskRecords(Path(tmp_path) / "results" / ("%s.sqlite" % person), "results", person, PROJECT_UUID)


def local_config(tmp_path: Path, profile: str = "laptop", **options: Any) -> Path:
    """A config naming one executor profile (local unless ``options`` say otherwise)."""
    settings = {"type": "local"}
    settings.update(options)
    lines = ["run:", "  label: lifecycle", "  executor: %s" % profile, "executors:", "  %s:" % profile]
    lines += ["    %s: %s" % (key, value) for key, value in settings.items()]
    path = Path(tmp_path) / "config.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class FileJobHandler:
    """Collects a shell job by checking the file it was meant to write.

    ``expected`` is the file name and content a good job leaves in its work
    directory; a job that left something else fails output validation.
    ``abandoned`` and ``retried`` record the lifecycle's calls.
    """

    def __init__(self, expected: Tuple[str, str] = ("result.txt", "scientific output"),
                 final_state: str = "completed") -> None:
        self.expected = expected
        self.final_state = final_state
        self.abandoned: List[Tuple[Any, Optional[str]]] = []
        self.retried: List[Any] = []

    def collect(self, records, row: Mapping[str, Any], spec: JobSpec) -> Tuple[str, Optional[str]]:
        name, content = self.expected
        value = (spec.workdir / name).read_text().strip()
        if value != content:
            raise ValueError("invalid output")
        (spec.workdir / "validated.txt").write_text(value)
        return self.final_state, None

    def abandon(self, records, task_id, message: Optional[str]) -> None:
        self.abandoned.append((task_id, message))

    def prepare_retry(self, records, row: Mapping[str, Any], spec: JobSpec) -> JobSpec:
        self.retried.append(row["task_id"])
        return spec


def begin(records: StoreTaskRecords, tmp_path: Path, name: str = "example", label: str = "lifecycle") -> str:
    """A task row with no attempt yet."""
    return records.begin_task(task_name=name, scope_kind="global", output_dir=Path(tmp_path), label=label)


def as_person(netid: str = "ekc") -> None:
    """Make ``netid`` the user the CLI runs as (the test's isolated user config, from conftest)."""
    path = Path(os.environ["NERD_CONFIG"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[user]\nnetid = "%s"\n' % netid, encoding="utf-8")


__all__ = ["PROJECT_UUID", "nmr_fit_config", "nmr_project", "add_nmr_reaction", "timecourse_project",
           "store_records", "local_config", "FileJobHandler", "begin", "as_person"]
