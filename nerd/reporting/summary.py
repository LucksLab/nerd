"""Stable, serializable task result contract and terminal renderers.

The schema is intentionally composed only of JSON-native values.  New optional
fields may be added in future schema versions; existing field meanings do not
change within a schema version.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional


SCHEMA_VERSION = "2.0"

# Statuses a finished run can report. ``completed_with_warnings`` and
# ``failed_qc`` come from QC checks (see nerd.qc); the others predate QC.
QC_STATUSES = ("pass", "warn", "fail", "not_configured")


def _json_value(value: Any) -> Any:
    """Convert supported values without leaking rows or exception objects."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    raise TypeError("Task summaries cannot serialize %s" % type(value).__name__)


@dataclass
class TaskIssue:
    code: str
    message: str
    item: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _json_value(asdict(self))


@dataclass
class QCCheck:
    """One named quality check: what was observed and how it compares.

    ``status`` is ``pass``, ``warn``, ``fail`` or ``not_configured`` (no
    threshold is set, so only the observed value is reported). ``threshold``
    holds the configured ``warn``/``fail`` levels, and ``comparator`` says
    which direction passes: ``>=`` (higher is better) or ``<=`` (lower is
    better). ``item`` names what was checked, such as a reaction group.
    """

    name: str
    status: str
    observed: Optional[Any] = None
    threshold: Optional[Dict[str, float]] = None
    comparator: Optional[str] = None
    item: Optional[str] = None
    message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return _json_value(asdict(self))


@dataclass
class ArtifactReference:
    kind: str
    path: str
    label: Optional[str] = None
    exists: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return _json_value(asdict(self))


@dataclass
class TaskSummary:
    """Versioned public result for a workflow or task lifecycle operation."""

    status: str
    workflow: str
    schema_version: str = SCHEMA_VERSION
    task_id: Optional[str] = None
    source_task_id: Optional[str] = None
    label: Optional[str] = None
    plugin: Optional[str] = None
    engine: Optional[str] = None
    version: Optional[str] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    timings: Dict[str, Optional[float]] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[TaskIssue] = field(default_factory=list)
    failures: List[TaskIssue] = field(default_factory=list)
    checks: List[QCCheck] = field(default_factory=list)
    artifacts: List[ArtifactReference] = field(default_factory=list)
    log_path: Optional[str] = None
    #: The store the task recorded in: the inputs store (create) or the
    #: person's results file.
    store_path: Optional[str] = None
    next_actions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        # Explicit order is part of the v1 human-readable JSON contract.
        return _json_value({
            "schema_version": self.schema_version,
            "status": self.status,
            "workflow": self.workflow,
            "task_id": self.task_id,
            "source_task_id": self.source_task_id,
            "label": self.label,
            "plugin": self.plugin,
            "engine": self.engine,
            "version": self.version,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_seconds": self.duration_seconds,
            "timings": dict(sorted(self.timings.items())),
            "counts": dict(sorted(self.counts.items())),
            "metrics": dict(sorted(self.metrics.items())),
            "warnings": [issue.to_dict() for issue in self.warnings],
            "failures": [issue.to_dict() for issue in self.failures],
            "checks": [check.to_dict() for check in self.checks],
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "log_path": self.log_path,
            "store_path": self.store_path,
            "next_actions": list(self.next_actions),
        })


def render_json(summary: TaskSummary, *, indent: Optional[int] = 2) -> str:
    """Render deterministic JSON (stable top-level order and sorted map keys)."""
    return json.dumps(summary.to_dict(), indent=indent, ensure_ascii=False) + "\n"


def render_human(summary: TaskSummary) -> str:
    """Render a concise, color-independent terminal summary."""
    heading = "%s: %s" % (summary.workflow, summary.status)
    identity = []
    if summary.task_id is not None:
        identity.append("task %s" % summary.task_id)
    if summary.label:
        identity.append(summary.label)
    if identity:
        heading += " (%s)" % ", ".join(identity)
    lines = [heading]
    tool = summary.plugin or summary.engine
    if tool:
        lines.append("tool: %s%s" % (tool, " %s" % summary.version if summary.version else ""))
    if summary.counts:
        lines.append("counts: " + ", ".join(
            "%s=%s" % item for item in sorted(summary.counts.items())
        ))
    if summary.metrics:
        # Nested metrics (an import report, per-result details) are for --json.
        shown = ["%s=%s" % (key, value) for key, value in sorted(summary.metrics.items())
                 if not isinstance(value, (dict, list, tuple))]
        nested = sorted(key for key, value in summary.metrics.items() if isinstance(value, (dict, list, tuple)))
        if nested:
            shown.append("%s (see --json)" % ", ".join(nested))
        lines.append("metrics: " + ", ".join(shown))
    for issue in summary.warnings:
        lines.append("warning [%s]: %s" % (issue.code, issue.message))
    for issue in summary.failures:
        lines.append("failure [%s]: %s" % (issue.code, issue.message))
    if summary.checks:
        lines.extend(_render_checks(summary.checks))
    if summary.duration_seconds is not None:
        lines.append("elapsed: %.3fs" % summary.duration_seconds)
    if summary.log_path:
        lines.append("log: %s" % summary.log_path)
    if summary.store_path:
        lines.append("store: %s" % summary.store_path)
    if summary.artifacts:
        lines.append("artifacts: " + ", ".join(item.path for item in summary.artifacts))
    if summary.next_actions:
        lines.append("next: " + "; ".join(summary.next_actions))
    return "\n".join(lines) + "\n"


def _format_observed(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return "%.10g" % value
    return str(value)


def _render_checks(checks: List[QCCheck]) -> List[str]:
    """Summarize QC: flagged checks one per line, the rest as counts."""
    tally: Dict[str, int] = {}
    for check in checks:
        tally[check.status] = tally.get(check.status, 0) + 1
    lines = ["qc: " + ", ".join(
        "%s=%s" % (status, tally[status]) for status in QC_STATUSES if status in tally
    )]
    for check in checks:
        if check.status not in {"warn", "fail"}:
            continue
        where = " (%s)" % check.item if check.item else ""
        lines.append("qc %s [%s]%s: observed %s, %s %s" % (
            check.status, check.name, where, _format_observed(check.observed),
            check.status, (check.threshold or {}).get(check.status, "n/a"),
        ) + ("; %s" % check.message if check.message else ""))
    if tally.get("not_configured"):
        lines.append(
            "qc: %d check(s) have no threshold and only report their observed value; "
            "see qc.json in the run directory." % tally["not_configured"]
        )
    return lines


# Exit codes: 0 success, 1 failure, 2 usage error or partial success,
# 3 completed with QC warnings.
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_PARTIAL = 2
EXIT_WARNINGS = 3

_OK_STATUSES = {
    "success", "completed", "cached", "skipped", "submitted", "queued", "running",
    "awaiting_collection", "pending", "collecting", "cancel_requested",
}


def status_exit_code(status: str) -> int:
    """Map a contract or task state to CLI process semantics."""
    if status in _OK_STATUSES:
        return EXIT_OK
    if status in {"partial_success", "warning"}:
        return EXIT_PARTIAL
    if status == "completed_with_warnings":
        return EXIT_WARNINGS
    return EXIT_FAILED


def summary_exit_code(summary: TaskSummary) -> int:
    """Map contract states to CLI process semantics."""
    return status_exit_code(summary.status)
