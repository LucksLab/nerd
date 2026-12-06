"""Shared helpers for the workflow-task tests: test_tasks_*, test_mutcount_*,
test_fastq_sources, test_timecourse_selection and test_tempgrad_*.

They build on tests/tasks_store_helpers.py: a project folder owned by
``ekc``, the demo's inputs imported by the create task, and the demo's stub
ShapeMapper on PATH, so mut_count runs end to end (its numbers mean
nothing). Each config is written into the project's ``configs/`` folder
and run through :func:`nerd.tasks.service.run_task`, as `nerd run` does.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from nerd.tasks import service
from tests.tasks_store_helpers import (
    import_demo, mut_count_config, new_project, query, stub_on_path, write_config,
)

PERSON = "ekc"


def inputs_store(root: Path) -> Path:
    return Path(root) / ".nerd" / "inputs.sqlite"


def config(workflow: str, block: Mapping[str, Any], label: Optional[str] = None, **sections: Any) -> Dict[str, Any]:
    """A config with a run block, the workflow's block and any further root ``sections``."""
    cfg: Dict[str, Any] = {"run": {"label": label or workflow}, workflow: dict(block)}
    cfg.update(sections)
    return cfg


def run(root: Path, workflow: str, cfg: Mapping[str, Any], *, name: Optional[str] = None,
        dry_run: bool = False, **kwargs: Any):
    """Write ``cfg`` into the project's configs/ and run it (``kwargs`` go to run_task)."""
    path = write_config(root, name or "%s.yaml" % workflow, cfg)
    kwargs.setdefault("person", PERSON)
    return service.run_task(workflow, path, project=root, dry_run=dry_run, **kwargs)


def demo_project(tmp_path: Path, monkeypatch, *, counted: Sequence[str] = (), nmr: bool = False) -> Path:
    """The demo's probing inputs (and NMR deg reactions) in a new project; ``counted`` groups get mut_count."""
    stub_on_path(monkeypatch)
    root = new_project(tmp_path)
    import_demo(root, tmp_path, nmr=nmr)
    if counted:
        outcome = run(root, "mut_count", mut_count_config(counted), name="counted.yaml")
        assert outcome.status == "completed", outcome.summary.failures[:3]
    return root


def unit_labels(outcome) -> List[str]:
    """The labels of a dry run's units, in order."""
    return [unit["label"] for unit in outcome.plan["units"]]


def group_samples(root: Path, label: str, treated: Optional[int] = None) -> List[str]:
    """The sample names of a reaction group (only treated or untreated ones when ``treated`` is set)."""
    sql = ("SELECT s.sample_name FROM samples s JOIN reaction_group_members m ON m.sample_id = s.id "
           "JOIN reaction_groups g ON g.id = m.group_id WHERE g.label = ?")
    params: List[Any] = [label]
    if treated is not None:
        sql += " AND s.treated = ?"
        params.append(treated)
    return [str(row[0]) for row in query(inputs_store(root), sql + " ORDER BY s.sample_name", params)]


def group_id(root: Path, label: str) -> str:
    return str(query(inputs_store(root), "SELECT id FROM reaction_groups WHERE label = ?", (label,))[0][0])


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(header))
        writer.writerows(rows)
    return path


__all__ = [
    "PERSON", "inputs_store", "config", "run", "demo_project", "unit_labels", "group_samples", "group_id",
    "write_csv", "mut_count_config", "new_project", "query", "stub_on_path", "write_config",
]
