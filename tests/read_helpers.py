"""A realistic project for the read-layer tests (tests/test_read_*.py).

The inputs are the demo's: ``create_meta.yaml`` plus the demo sheet
(78 samples in 11 time-axis reaction groups of 4U_wt) and the NMR
degradation reactions, imported with :func:`nerd.inputs.create_inputs`.
Three people record results with the :mod:`nerd.steps` select and record
functions:

* **ekc** counts every sample (v1), then recounts group 25_4 with other
  settings (v2), fits timecourses on 25_4, 37_4 and 45_3 (25_4 twice: v1
  and v2), fits a tempgrad series over those three groups, and fits three
  NMR degradation reactions.
* **smf** recounts group 37_4 (v1, newer than ekc's), fits 37_4 on those
  counts, and refits one NMR reaction.
* **abc** has a failed mut_count result on one sample of 52_1 and a pending
  claim on another, with the running task's core_tasks row.

The mut_count profiles are the ShapeMapper fixture profiles the demo stub
writes (``tests/data/samples``), with each treated sample's rates turned
into a synthetic time course so the timecourse engine has something to
fit. Building takes a few seconds, so it happens once per test session;
tests that change files copy the project first (:func:`copy_project`).
"""

from __future__ import annotations

import csv
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from nerd import ids
from nerd.inputs import create_inputs, read_create_config
from nerd.steps import mut_count as mc
from nerd.steps import nmr_kinetic_fit as nk
from nerd.steps import tempgrad as tg
from nerd.steps import timecourse as tc
from nerd.steps.common import claim
from nerd.steps.stores import Workspace, inputs_path, results_path
from nerd.store.connect import open_store, transaction

from tests.inputs_helpers import DEMO_CONFIGS, make_lab
from tests.steps_helpers import REPO, write_profile

FIXTURE = (REPO / "tests" / "data" / "samples" / "fourU_WT_65c_rep1_tp1__subsample-n10000-s42"
           / ("fourU_WT_65c_rep1_tp1__subsample-n10000-s42_" * 2).rstrip("_"))
PROJECT_UUID = "exp_" + "0" * 31 + "a"
#: Sites fitted by the timecourse results: enough to be realistic, few enough to be quick.
FIT_SITES = tuple(range(20, 36))
TIMECOURSE_GROUPS = ("25_4", "37_4", "45_3")
NMR_TEMPERATURES = (25.0, 30.0, 37.0)


def fixture_rates() -> List[float]:
    """Modified_rate of the ShapeMapper fixture profile, per site (NaN as 0)."""
    path = FIXTURE.with_name(FIXTURE.name + "_profile.txt")
    with path.open(newline="") as handle:
        rates = []
        for row in csv.DictReader(handle, delimiter="\t"):
            value = float(row["Modified_rate"])
            rates.append(0.0 if math.isnan(value) else value)
    return rates


def sample_rates(base: List[float], temperature: float, time_s: float, treated: bool,
                 scale: float = 1.0) -> List[Optional[float]]:
    """A synthetic profile: the fixture's rates as kappa, reacted for ``time_s`` at ``temperature``."""
    kdeg = 1e-4 * math.exp((temperature - 25.0) / 12.0)
    rates = []
    for value in base:
        kappa = (0.02 + 4.0 * value) * scale
        fmod0 = 0.002 + 0.1 * value
        if not treated:
            rates.append(fmod0)
            continue
        rates.append(1.0 - math.exp(-kappa * (1.0 - math.exp(-kdeg * time_s))) + fmod0)
    return rates


@dataclass
class DemoProject:
    root: Path
    lab: Path
    groups: Dict[str, str] = field(default_factory=dict)  # label -> grp_ ID
    samples: Dict[str, str] = field(default_factory=dict)  # name -> smp_ ID
    nmr: Dict[float, str] = field(default_factory=dict)  # temperature (rep 1) -> nmr_ ID
    results: Dict[str, str] = field(default_factory=dict)  # name -> res_ ID, for assertions

    @property
    def nerd_dir(self) -> Path:
        return self.root / ".nerd"


def _count(ws: Workspace, project: DemoProject, sample_names, work: Path, *, scale: float = 1.0,
           params=None) -> Dict[str, object]:
    """Record a mut_count result for each named sample from fixture-based profiles."""
    base = fixture_rates()
    units = mc.select_mut_count(ws, samples=list(sample_names), params=params or {})
    recorded = {}
    for unit in units:
        row = ws.inputs.execute("SELECT temperature_c, reaction_time_s, treated FROM samples WHERE id = ?",
                                (unit.subject_id,)).fetchone()
        bases = [nt["base"] for nt in unit.data.nucleotides]
        rates = sample_rates(base, float(row[0]), float(row[1]), bool(row[2]), scale)
        sample_dir = work / ws.owner / ("v%s" % scale) / unit.data.sample_name
        write_profile(sample_dir, unit.data.sample_name, bases, rates)
        recorded[unit.data.sample_name] = mc.record_mut_count(ws, unit, sample_dir)
    return recorded


def _group_samples(ws: Workspace, label: str) -> List[str]:
    return [str(row[0]) for row in ws.inputs.execute(
        "SELECT s.sample_name FROM reaction_group_members m JOIN reaction_groups g ON g.id = m.group_id "
        "JOIN samples s ON s.id = m.sample_id WHERE g.label = ? ORDER BY s.reaction_time_s, s.id", (label,))]


def _fit_groups(ws: Workspace, labels, **options) -> Dict[str, object]:
    recorded = {}
    for unit in tc.select_timecourse(ws, reaction_groups=list(labels), sites=FIT_SITES, **options):
        recorded[unit.label] = tc.record_timecourse(ws, unit, tc.run_timecourse(unit))
    return recorded


def build_demo_project(base: Path) -> DemoProject:
    """Import the demo inputs and record three people's results under ``base``."""
    base.mkdir(parents=True, exist_ok=True)
    lab = make_lab(base)
    root = base / "proj"
    inputs = read_create_config(DEMO_CONFIGS / "create_meta.yaml")
    inputs.update(read_create_config(DEMO_CONFIGS / "create_probing_samples.yaml"))
    inputs.update(read_create_config(DEMO_CONFIGS / "create_nmr_deg_samples.yaml"))
    report = create_inputs(inputs_path(root), inputs, owner="ekc", project_uuid=PROJECT_UUID, lab=lab,
                           project_root=root)
    assert report.ok and report.written, [issue.line() for issue in report.errors]
    project = DemoProject(root, lab)
    work = base / "work"

    with Workspace(root, "ekc") as ekc:
        project.groups = {str(r[0]): str(r[1]) for r in ekc.inputs.execute("SELECT label, id FROM reaction_groups")}
        project.samples = {str(r[0]): str(r[1]) for r in ekc.inputs.execute("SELECT sample_name, id FROM samples")}
        project.nmr = {float(r[0]): str(r[1]) for r in ekc.inputs.execute(
            "SELECT temperature_c, id FROM nmr_reactions WHERE replicate = 1")}

        everyone = sorted(project.samples)
        counted = _count(ekc, project, everyone, work)
        project.results["ekc_count_first"] = counted[everyone[0]].result_id
        time.sleep(0.01)
        recount = _count(ekc, project, _group_samples(ekc, "25_4"), work, scale=1.1, params={"dms_mode": True})
        project.results["ekc_count_25_4_v2"] = next(iter(recount.values())).result_id
        time.sleep(0.01)

    with Workspace(root, "smf") as smf:
        smf_counts = _count(smf, project, _group_samples(smf, "37_4"), work, scale=0.9)
        project.results["smf_count_37_4"] = next(iter(smf_counts.values())).result_id
    time.sleep(0.01)

    with Workspace(root, "ekc") as ekc:
        fits = _fit_groups(ekc, TIMECOURSE_GROUPS)
        project.results.update({"ekc_tc_%s" % label: rec.result_id for label, rec in fits.items()})
        time.sleep(0.01)
        refit = _fit_groups(ekc, ["25_4"], min_points=4)
        project.results["ekc_tc_25_4_v2"] = refit["25_4"].result_id
        time.sleep(0.01)
    with Workspace(root, "smf") as smf:
        project.results["smf_tc_37_4"] = _fit_groups(smf, ["37_4"])["37_4"].result_id
    time.sleep(0.01)

    with Workspace(root, "ekc") as ekc:
        unit = tg.select_tempgrad(ekc, source="timecourse", reaction_groups=list(TIMECOURSE_GROUPS),
                                  fits=[{"mode": "arrhenius"}], sites=FIT_SITES[:6])
        project.results["ekc_tempgrad"] = tg.record_tempgrad(ekc, unit, tg.run_tempgrad(unit)).result_id
        reactions = [project.nmr[t] for t in NMR_TEMPERATURES]
        for temperature, unit in zip(NMR_TEMPERATURES, nk.select_nmr_kinetic_fit(
                ekc, fit_type="degradation", reactions=reactions)):
            rec = nk.record_nmr_kinetic_fit(ekc, unit, nk.run_nmr_fit(unit, work / "nmr" / "ekc"))
            project.results["ekc_nmr_%g" % temperature] = rec.result_id
    time.sleep(0.01)
    with Workspace(root, "smf") as smf:
        (unit,) = nk.select_nmr_kinetic_fit(smf, fit_type="degradation", reactions=[project.nmr[37.0]])
        rec = nk.record_nmr_kinetic_fit(smf, unit, nk.run_nmr_fit(unit, work / "nmr" / "smf"))
        project.results["smf_nmr_37"] = rec.result_id

    with Workspace(root, "abc") as abc:
        failed_unit, pending_unit = mc.select_mut_count(abc, samples=_group_samples(abc, "52_1")[:2])
        project.results["abc_failed"] = mc.record_mut_count(abc, failed_unit, work / "abc" / "missing").result_id
        task_id = ids.new_id("task")
        (claimed,) = claim(abc, [pending_unit], task_id=task_id)
        project.results["abc_pending"] = claimed.result_id
    project.results["abc_task"] = task_id
    _record_task(root, "abc", task_id, pending_unit.subject_id, work / "abc" / "task")
    return project


def _record_task(root: Path, person: str, task_id: str, sample_id: str, output_dir: Path) -> None:
    """The core_tasks row a task layer writes beside its claim, so task_id resolves."""
    conn = open_store(results_path(root, person), "results", owner=person)
    try:
        with transaction(conn):
            conn.execute(
                "INSERT INTO core_tasks (id, owner, task_name, scope_kind, scope_id, output_dir, label, state) "
                "VALUES (?, ?, 'mut_count', 'sample', ?, ?, 'mut_count', 'running')",
                (task_id, "ppl_" + person, sample_id, str(output_dir)))
    finally:
        conn.close()


def demo_project(tmp_path_factory) -> DemoProject:
    """The session's shared demo project, built on first use. Never write to it; copy it."""
    cached = getattr(demo_project, "_built", None)
    if cached is not None:
        return cached
    base = tmp_path_factory.getbasetemp() / "read_demo"
    # Build outside the developer's settings, as conftest's autouse fixture does per test.
    with pytest.MonkeyPatch.context() as patch:
        home = base / "home"
        home.mkdir(parents=True, exist_ok=True)
        patch.setenv("HOME", str(home))
        patch.setenv("NERD_CONFIG", str(home / ".config" / "nerd" / "config.toml"))
        patch.delenv("XDG_CONFIG_HOME", raising=False)
        project = build_demo_project(base)
    demo_project._built = project
    return project


def copy_project(project: DemoProject, destination: Path) -> DemoProject:
    """A copy of the project folder (inputs and results files) that a test may change."""
    root = Path(destination) / "proj"
    shutil.copytree(project.root, root)
    return DemoProject(root, project.lab, dict(project.groups), dict(project.samples), dict(project.nmr),
                       dict(project.results))


def snapshot(folder: Path) -> Dict[str, tuple]:
    """Every file under ``folder``: (size, mtime_ns, bytes), to show nothing was written."""
    found = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file():
            stat = path.stat()
            found[str(path.relative_to(folder))] = (stat.st_size, stat.st_mtime_ns, path.read_bytes())
    return found


def side_files(folder: Path) -> List[str]:
    """SQLite side files (journals, WAL) anywhere under ``folder``."""
    return sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*")
                  if p.name.endswith(("-journal", "-wal", "-shm")))


__all__ = ["DemoProject", "build_demo_project", "demo_project", "copy_project", "snapshot", "side_files",
           "PROJECT_UUID", "FIT_SITES", "TIMECOURSE_GROUPS", "NMR_TEMPERATURES", "fixture_rates"]
