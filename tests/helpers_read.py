"""Small projects for the read, export and web UI tests.

:func:`fit_project` is a project folder (``.nerd/experiment.toml`` and an
inputs store owned by ``ekc``) holding one time-axis reaction group of the
tiny construct: an untreated control and two treated samples, each with a
mut_count result. :func:`record_rounds` records a timecourse result whose
rounds the test writes by hand, so a test can pin each site's best fit,
round notes and parameters exactly, as 0.2's tests seeded fit rows.

Larger read tests use the shared demo project in ``tests/read_helpers.py``.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from nerd.pipeline.plugins.timecourse import PerNucleotideFit, RoundResult, TimecourseResult
from nerd.project import render_project_toml
from nerd.steps import timecourse as tc

from tests.steps_helpers import BUFFER, DMS_M, PROBE, Project, TINY_SEQUENCE, count

FREE, GLOBAL, PROFILED, CONSTRAINED = "round1_free", "round2_global", "round2_global_profiled", "round3_constrained"
GROUP = "WT_25C_rep1"
#: Synthetic modrate of each sample (by name), per site of the tiny construct.
RATES = {
    "control": [0.01 + 0.001 * i for i in range(len(TINY_SEQUENCE))],
    "time-30": [0.04 + 0.001 * i for i in range(len(TINY_SEQUENCE))],
    "time-60": [0.08 + 0.001 * i for i in range(len(TINY_SEQUENCE))],
}


LEGACY_FIXTURE = Path(__file__).parent / "data" / "legacy_v0.sqlite"


def make_legacy_database(path: Path, *, released: bool = False) -> Path:
    """A nerd 0.2 database at ``path``, for the refusal tests (nothing here reads 0.2 data).

    ``released`` copies the 0.2 database kept in tests/data (it predates
    nerd_meta); otherwise this writes the shape later 0.2 releases had: a
    ``nerd_meta`` table without a role and 0.2's table names.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if released:
        shutil.copy(LEGACY_FIXTURE, path)
        return path
    conn = sqlite3.connect(path)
    with conn:
        conn.execute("CREATE TABLE nerd_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.executemany("INSERT INTO nerd_meta VALUES (?, ?)", [("schema_version", "3"), ("nerd_version", "0.2.0")])
        conn.execute("CREATE TABLE meta_constructs (id INTEGER PRIMARY KEY, disp_name TEXT)")
        conn.execute("CREATE TABLE core_tasks (id INTEGER PRIMARY KEY, task_name TEXT)")
    conn.close()
    return path


def write_project_toml(root: Path, *, owner: str = "ekc", name: str = "test") -> Path:
    """The ``.nerd/experiment.toml`` that makes ``root`` a project for Session.connect and the CLI."""
    path = Path(root) / ".nerd" / "experiment.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_project_toml(name, owner=owner), encoding="utf-8")
    return path


def write_legacy_project_toml(root: Path, *, name: str = "old") -> Path:
    """The ``.nerd/project.toml`` of a nerd 0.2 project (no experiment.toml)."""
    path = Path(root) / ".nerd" / "project.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[project]\nname = "%s"\n\n[paths]\ndatabase = ".nerd/nerd.sqlite"\noutput = "outputs"\n'
                    % name, encoding="utf-8")
    return path


def fit_project(tmp_path: Path) -> Dict[str, Any]:
    """One counted time-axis group of the tiny construct; see the module docstring."""
    project = Project(tmp_path / "proj")
    write_project_toml(project.root)
    samples = {
        "control": project.add_sample("control", temperature=25.0, treated=False),
        "time-30": project.add_sample("time-30", temperature=25.0, time_s=30.0),
        "time-60": project.add_sample("time-60", temperature=25.0, time_s=60.0),
    }
    # The fixed conditions a create import records for a time-axis group.
    group_id = project.add_group(GROUP, "time", samples.values(), construct_id=project.tiny, buffer_id=BUFFER,
                                 probe_id=PROBE, temperature_c=25.0, probe_concentration_m=DMS_M, rt_protocol="MRT")
    with project.workspace() as ws:
        counted = count(ws, samples.values(), {sid: RATES[name] for name, sid in samples.items()},
                        tmp_path / "work")
    project.close()
    return {"root": project.root, "construct_id": project.tiny, "group_id": group_id, "samples": samples,
            "counts": {name: counted[sid].result_id for name, sid in samples.items()}}


def site_fit(site: int, valtype: str = "modrate", *, diagnostics: Optional[Mapping[str, Any]] = None,
             **params: Any) -> PerNucleotideFit:
    return PerNucleotideFit(site, valtype, dict(params), dict(diagnostics or {}))


def record_rounds(root: Path, rounds: Sequence[RoundResult], *, person: str = "ekc", label: str = GROUP):
    """Record a timecourse result with these rounds for the group; returns the Recorded."""
    from nerd.steps.stores import Workspace

    with Workspace(root, person) as ws:
        (unit,) = tc.select_timecourse(ws, reaction_groups=[label])
        result = TimecourseResult("python_baseline", "1", {}, rounds=tuple(rounds))
        # force: each call is a new version, even with the same settings.
        return tc.record_timecourse(ws, unit, result, force=True)


__all__ = ["LEGACY_FIXTURE", "make_legacy_database", "FREE", "GLOBAL", "PROFILED", "CONSTRAINED", "GROUP", "RATES",
           "RoundResult", "write_project_toml", "fit_project", "site_fit", "record_rounds"]
