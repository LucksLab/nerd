"""What every 0.3 task shares: selection, claims, records and the run directory.

A task turns one config block into results, in four moves:

1. **select** (no lease): the step's ``select_<step>`` reads the inputs and
   every results file and returns one unit per result to make;
2. **claim** (lease, one short transaction per unit): a pending result per
   unit, owned by this task (``results.task_id``). A unit whose identical
   result already exists, whatever its status, is a cache hit and is not
   run; a failed one is reset and retried in place;
3. **engine** (no lease): the step's engine, or for mut_count the job
   script, inside this process or on an executor;
4. **record** (lease, one transaction per unit): the payload and QC fill
   the claimed result.

One task makes as many results as it has units. Its run directory
(``<output_dir>/<label>/<workflow>/<workflow>_<time>__cfg-<hash>``) holds the
config snapshot, the unit plan, engine work files, ``qc.json`` and
``report.html``. Its task record (``core_tasks``) is in the person's results
file (create: the inputs store).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

from nerd import qc
from nerd.reporting.summary import ArtifactReference, QCCheck, TaskIssue, TaskSummary
from nerd.steps.common import Recorded, Unit, claim
from nerd.steps.stores import Workspace
from nerd.store import results as R
from nerd.store import schema
from nerd.specs.workflows import WorkflowOptions as TaskOptions
from nerd.tasks.records import StoreTaskRecords
from nerd.tasks.session import Session
from nerd.utils.config import output_dir_for
from nerd.utils.hashing import config_hash
from nerd.utils.paths import make_run_dir

SNAPSHOT_FILE = ".nerd-submitted-config.yaml"
UNITS_FILE = ".nerd-units.json"
#: Result statuses a claim of a live task may have.
CLAIMED_STATUSES = ("pending", "running")


@dataclass
class Skipped:
    """A subject the selection left out, and why."""

    label: str
    reason: str
    subject_kind: Optional[str] = None
    subject_id: Optional[str] = None


@dataclass
class Outcome:
    """What happened to one unit."""

    unit: Unit
    recorded: Optional[Recorded] = None
    cached: bool = False
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        rec = self.recorded
        return {
            "subject_kind": self.unit.subject_kind, "subject_id": self.unit.subject_id, "label": self.unit.label,
            "result_id": rec.result_id if rec else None, "version": rec.version if rec else None,
            "status": rec.status if rec else None, "cached": self.cached,
            "message": (rec.message if rec else None) or self.error,
        }


@dataclass
class TaskRun:
    """One running task: where it writes, and what it has claimed and recorded."""

    task: "StepTask"
    ws: Workspace
    records: StoreTaskRecords
    task_id: str
    run_dir: Path
    outcomes: List[Outcome] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def force(self) -> bool:
        return bool(getattr(self.task.options, "force", False))

    @property
    def thresholds(self) -> Dict[str, Dict[str, float]]:
        return self.task.thresholds


class StepTask:
    """One workflow over the stores; subclasses select and run their step."""

    workflow: str = ""
    step: Optional[str] = None
    #: Which file the task record goes in: the person's results file, or the inputs store.
    records_role: str = "results"
    #: True when the engine is an external command (a job an executor can run).
    external: bool = False

    def __init__(self, session: Session, cfg: Mapping[str, Any], options: TaskOptions) -> None:
        self.session = session
        self.cfg = cfg
        self.options = options
        self.thresholds = qc.thresholds_for(cfg, self.workflow)
        self.skipped: List[Skipped] = []
        self.notes: List[str] = []
        #: Report plots the engine runs produced (python steps add to it as they go).
        self.plots: List[Dict[str, Any]] = []

    # -- what subclasses provide ------------------------------------------------

    def select(self, ws: Workspace) -> List[Unit]:
        raise NotImplementedError

    def run_unit(self, run: TaskRun, unit: Unit) -> Recorded:
        """Run the engine on one claimed unit and record it (python steps)."""
        raise NotImplementedError

    def task_observations(self, run: TaskRun) -> List[Dict[str, Any]]:
        """QC observations about the task as a whole (beyond each result's own)."""
        return []

    def describe(self, unit: Unit) -> Dict[str, Any]:
        """What a dry run shows for one unit."""
        return {}

    def report_plots(self, run: "TaskRun") -> List[Dict[str, Any]]:
        """Plots for ``report.html``."""
        return list(self.plots)

    def tool(self) -> Optional[str]:
        return None

    def tool_version(self) -> Optional[str]:
        return None

    def engine_name(self) -> Optional[str]:
        return None

    # -- shared ----------------------------------------------------------------

    @property
    def label(self) -> str:
        run = self.cfg.get("run") or {}
        if run.get("label"):
            return str(run["label"])
        source = getattr(self.cfg, "source_path", None)
        return Path(source).stem if source else self.workflow

    def output_dir(self) -> Path:
        run = self.cfg.get("run") or {}
        if run.get("output_dir") or getattr(self.cfg, "source_path", None) is not None:
            return output_dir_for(self.cfg)
        project = self.session.project
        return Path(project.output_dir) if project is not None else self.session.root / "outputs"

    def scope(self, units: Sequence[Unit]) -> Tuple[str, Optional[str]]:
        """(scope_kind, scope_id) of the task record: the subject when there is one."""
        if len(units) == 1:
            return units[0].subject_kind, units[0].subject_id
        kinds = {unit.subject_kind for unit in units}
        return ("%s_batch" % kinds.pop() if len(kinds) == 1 else "batch"), None

    def scope_members(self, units: Sequence[Unit]) -> List[Tuple[str, str, Optional[str], Optional[Dict[str, Any]]]]:
        members = [(unit.subject_kind, unit.subject_id, unit.label, None) for unit in units]
        members += [(item.subject_kind, item.subject_id, item.label, {"skipped": item.reason})
                    for item in self.skipped if item.subject_kind and item.subject_id]
        return members

    def make_run_dir(self) -> Path:
        suffix = "%s__cfg-%s" % (datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
                                 config_hash(dict(getattr(self.cfg, "hash_data", self.cfg)), length=7))
        return make_run_dir(self.output_dir() / self.label, self.workflow, suffix=suffix)

    def write_snapshot(self, run_dir: Path) -> Path:
        """The resolved config, so collection and retries never depend on the working directory."""
        path = Path(run_dir) / SNAPSHOT_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(_plain(dict(self.cfg)), sort_keys=False), encoding="utf-8")
        return path


def _plain(value: Any) -> Any:
    """A config as plain YAML types (resolved paths are str subclasses)."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, str):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    return value


# ---------------------------------------------------------------------------
# Claims
# ---------------------------------------------------------------------------

def claim_units(run: TaskRun, units: Sequence[Unit]) -> Tuple[List[Unit], List[Outcome]]:
    """Claim every unit for the task; return (units to run, cache hits)."""
    claimed = claim(run.ws, units, task_id=run.task_id, force=run.force)
    to_run: List[Unit] = []
    cached: List[Outcome] = []
    for unit, rec in zip(units, claimed):
        if rec.cached:
            cached.append(Outcome(unit, rec, cached=True))
        else:
            to_run.append(unit)
    return to_run, cached


def set_claims(ws: Workspace, task_id: str, status: str, message: Optional[str] = None,
               *, only: Optional[Iterable[str]] = None) -> List[str]:
    """Move this task's pending or running results to ``status``; returns their IDs.

    Used to mark claims ``running`` when the engine starts, and ``failed``
    when the task ends without recording them.
    """
    with ws.writer.write() as conn:
        rows = conn.execute(
            "SELECT id FROM results WHERE task_id = ? AND status IN ('pending', 'running')", (task_id,)).fetchall()
        wanted = {str(r[0]) for r in rows}
        if only is not None:
            wanted &= {str(item) for item in only}
        for result_id in sorted(wanted):
            R.set_status(conn, result_id, status, message)
    return sorted(wanted)


def claimed_ids(ws: Workspace, units: Sequence[Unit], task_id: str) -> List[str]:
    """The IDs of the pending or running results this task holds for ``units``."""
    conn = ws.results.connection_of(ws.owner)
    if conn is None:
        return []
    found = []
    for unit in units:
        row = conn.execute(
            "SELECT id FROM results WHERE owner = ? AND step = ? AND subject_kind = ? AND subject_id = ? "
            "AND settings_hash = ? AND uses_hash = ? AND task_id = ? AND status IN ('pending', 'running')",
            (ws.owner, unit.step, unit.subject_kind, unit.subject_id, R.settings_hash(unit.settings),
             R.uses_hash(unit.uses), task_id)).fetchone()
        if row is not None:
            found.append(str(row[0]))
    return found


def write_unit_plan(run_dir: Path, units: Sequence[Unit], cached: Sequence[Outcome] = (),
                    extra: Optional[Mapping[str, Any]] = None) -> Path:
    """The units a task claimed, so a later collection records exactly these."""
    path = Path(run_dir) / UNITS_FILE
    payload = {
        "units": [{"subject_kind": u.subject_kind, "subject_id": u.subject_id, "label": u.label} for u in units],
        "cached": [o.to_dict() for o in cached],
    }
    payload.update(dict(extra or {}))
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def read_unit_plan(run_dir: Path) -> Dict[str, Any]:
    path = Path(run_dir) / UNITS_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot read the unit plan %s: %s" % (path, exc)) from None


# ---------------------------------------------------------------------------
# QC and the summary
# ---------------------------------------------------------------------------

def result_checks(ws: Workspace, result_ids: Sequence[str]) -> List[QCCheck]:
    """The QC rows of recorded results, as checks."""
    if not result_ids:
        return []
    conn = ws.results.connection_of(ws.owner)
    if conn is None:
        return []
    checks: List[QCCheck] = []
    for result_id in result_ids:
        for row in conn.execute(
                "SELECT check_name, item, status, observed_numeric, observed_text, comparator, warn, fail, message "
                "FROM result_qc WHERE result_id = ? ORDER BY check_name, item", (result_id,)):
            observed: Any = row["observed_numeric"]
            if observed is None and row["observed_text"] is not None:
                observed = row["observed_text"]
            threshold = {key: float(row[key]) for key in ("warn", "fail") if row[key] is not None} or None
            checks.append(QCCheck(name=str(row["check_name"]), status=str(row["status"]), observed=observed,
                                  threshold=threshold, comparator=row["comparator"], item=row["item"] or None,
                                  message=row["message"]))
    return checks


def _base_status(recorded: Sequence[Outcome], failures: Sequence[TaskIssue]) -> str:
    statuses = [o.recorded.status for o in recorded if o.recorded is not None]
    errors = [o for o in recorded if o.recorded is None]
    ok = sum(status in schema.USABLE_STATUSES for status in statuses)
    bad = len(statuses) - ok + len(errors)
    if not recorded:
        return "failed" if failures else "cached"
    if bad == 0:
        return "completed"
    if ok == 0:
        qc_only = statuses and all(status == "failed_qc" for status in statuses) and not errors
        return "failed_qc" if qc_only else "failed"
    return "partial_success"


def _cached_sources(ws: Workspace, cached: Sequence[Outcome]) -> List[str]:
    """The tasks that recorded the cache hits, in order of first appearance."""
    sources: List[str] = []
    for outcome in cached:
        found = ws.results.get(outcome.recorded.result_id) if outcome.recorded is not None else None
        task_id = found.result.task_id if found is not None else None
        if task_id and task_id not in sources:
            sources.append(task_id)
    return sources


def summarize(run: TaskRun, *, observations: Sequence[Mapping[str, Any]] = (),
              failures: Sequence[TaskIssue] = (), plots: Sequence[Mapping[str, Any]] = (),
              distributions: Optional[Mapping[str, Any]] = None,
              metrics: Optional[Mapping[str, Any]] = None, write_files: bool = True,
              base_status: Optional[str] = None, counts: Optional[Mapping[str, int]] = None) -> TaskSummary:
    """Build the task's summary, write ``qc.json`` and ``report.html``, and record them as artifacts.

    The status comes from the recorded results and the QC checks;
    ``base_status`` and ``counts`` replace the results' part for a task that
    records no results (create).
    """
    task = run.task
    ran = [o for o in run.outcomes if not o.cached]
    cached = [o for o in run.outcomes if o.cached]
    issues = list(failures)
    for outcome in ran:
        rec = outcome.recorded
        if rec is None or rec.status == "failed":
            issues.append(TaskIssue("result_failed", (rec.message if rec else outcome.error) or "failed",
                                    item=outcome.unit.label,
                                    details={"result_id": rec.result_id} if rec else {}))
    recorded_ids = [o.recorded.result_id for o in ran if o.recorded is not None]
    result_level = result_checks(run.ws, recorded_ids)
    task_level = qc.evaluate(task.workflow, list(observations), task.thresholds)
    checks = result_level + task_level
    base = base_status or _base_status(ran, issues)
    status = base if base in ("cached", "failed") else qc.combine_status(base, checks)
    if counts is None:
        counts = {
            "attempted": len(ran),
            "succeeded": sum(1 for o in ran
                             if o.recorded is not None and o.recorded.status in schema.USABLE_STATUSES),
            "failed": sum(1 for o in ran if o.recorded is None or o.recorded.status not in schema.USABLE_STATUSES),
            "cached": len(cached),
            "skipped": len(task.skipped) + len(cached),
        }
    warnings = [TaskIssue("skipped", item.reason, item=item.label) for item in task.skipped]
    warnings += [TaskIssue("note", note) for note in task.notes]
    sources = _cached_sources(run.ws, cached)
    if status == "cached" and cached:
        warnings.append(TaskIssue(
            "cached", "Nothing ran: every result was already recorded with these settings and inputs. "
            "Set `force: true` in the %s block to record new versions." % task.workflow,
            details={"source_task_ids": sources}))
    run_metrics: Dict[str, Any] = {"results": [o.to_dict() for o in run.outcomes]}
    run_metrics.update(dict(metrics or {}))
    elapsed = time.monotonic() - run.started
    summary = TaskSummary(
        status=status, workflow=task.workflow, task_id=run.task_id, label=task.label,  # type: ignore[arg-type]
        plugin=task.tool(), engine=task.engine_name(), version=task.tool_version(),
        started_at=run.started_at, ended_at=datetime.now().isoformat(),
        duration_seconds=round(elapsed, 3) if math.isfinite(elapsed) else None,
        counts=dict(counts), metrics=run_metrics, warnings=warnings, failures=issues, checks=checks,
        artifacts=[ArtifactReference("output_directory", str(run.run_dir), exists=run.run_dir.exists())],
        log_path=str(run.run_dir / "command.log") if (run.run_dir / "command.log").exists() else None,
        store_path=str(run.records.path),
        next_actions=["nerd task show %s" % run.task_id],
        source_task_id=sources[0] if len(sources) == 1 else None,
    )
    if write_files:
        entities: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for outcome in run.outcomes:
            rec = outcome.recorded
            entities.setdefault(outcome.unit.subject_kind, {})[outcome.unit.subject_id] = {
                "label": outcome.unit.label, "result_id": rec.result_id if rec else None,
                "status": rec.status if rec else "failed", "cached": outcome.cached,
                "failed": rec is None or rec.status in ("failed", "failed_qc")}
        qc_path, report_path = qc.write_run_files(
            summary, run.run_dir, thresholds=task.thresholds, observations=list(observations),
            distributions=distributions, entities=entities, plots=list(plots))
        summary.artifacts.append(ArtifactReference("qc_json", str(qc_path), exists=True))
        summary.artifacts.append(ArtifactReference("report_html", str(report_path), exists=True))
        run.records.record_artifact(run.task_id, "qc_json", qc_path)
        run.records.record_artifact(run.task_id, "report_html", report_path)
    return summary


def status_message(summary: TaskSummary) -> Optional[str]:
    """The one line a task record keeps: why it failed, or what it skipped."""
    if summary.failures:
        first = summary.failures[0]
        more = len(summary.failures) - 1
        return "%s%s%s" % ("%s: " % first.item if first.item else "", first.message,
                           " (and %d more)" % more if more > 0 else "")
    flagged = [c for c in summary.checks if c.status in ("warn", "fail")]
    if flagged:
        return "QC %s: %s%s" % (flagged[0].status, flagged[0].name,
                                " (%s)" % flagged[0].item if flagged[0].item else "")
    inputs = (summary.metrics or {}).get("inputs")
    if summary.workflow == "create" and isinstance(inputs, Mapping) and inputs.get("counts") is not None:
        from nerd.inputs.issues import added_message  # create records inputs, not results
        return added_message(inputs["counts"])
    counts = summary.counts
    return "%d result(s) recorded, %d cached" % (counts.get("succeeded", 0), counts.get("cached", 0))


__all__ = [
    "SNAPSHOT_FILE", "UNITS_FILE", "Skipped", "Outcome", "TaskRun", "StepTask", "claim_units", "set_claims",
    "claimed_ids", "write_unit_plan", "read_unit_plan", "result_checks", "summarize", "status_message",
]
