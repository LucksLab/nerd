"""Where each sample of a submitted mut_count job is, while the job runs.

A remote mut_count job runs its samples one after another in one Slurm job,
so the task's own state says only "running" until every sample is done.
While the task is followed (``nerd task wait``, or the web UI after a run),
each reconcile reads the last stage line of every sample's ShapeMapper log
in the job's run directory (one SSH call for a remote executor) and writes
``.nerd-progress.json`` into the task's local output directory::

    {"checked_at": "...", "read_at": "...", "units": [{"label": "s1", "subject": "smp_...",
     "stage": "aligning", "since": "..."}, ...]}

Stages, in order: ``queued`` (the job waits for Slurm), ``waiting`` (the
job runs, but not this sample yet), ``started``, ``aligning``,
``counting`` (the rate profiles), ``counting_n7`` (with ``--N7``: the
G→A profiles, ShapeMapper's second pass over its counts; such a unit has
``"n7": true``), ``counted`` (ShapeMapper finished), ``fetching`` (nerd copies
the outputs back), ``done``; or ``failed``, or ``not_run`` (the job was
cancelled before its turn). The task's message summarises
them, so the task changes in the store (and the web UI hears of it) only
when a sample moves on.

Progress never decides anything: a failure to read it is logged and
ignored, and the job's own state is what the lifecycle acts on.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

PROGRESS_FILE = ".nerd-progress.json"
#: A remote job's command log so far, copied at each read (the web app's task log shows it).
LOG_FILE = ".nerd-command-tail.log"
#: Lines of it copied.
LOG_TAIL = 300
UNITS_FILE = ".nerd-units.json"
#: The steps whose jobs report progress per sample.
STEPS = ("mut_count",)
#: Stages in order, and how they read in a task's message.
STAGES = ("queued", "waiting", "started", "aligning", "counting", "counting_n7", "counted", "fetching", "done",
          "failed", "not_run")
_WORDS = {"queued": "queued", "waiting": "waiting", "started": "started", "aligning": "aligning",
          "counting": "counting", "counting_n7": "counting N7", "counted": "counted", "fetching": "fetching", "done": "done",
          "failed": "failed", "not_run": "not run"}
#: Least seconds between two reads of a job's logs (``nerd task wait`` polls every second).
MIN_INTERVAL = 15.0

_log = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def units_of(workdir: Path) -> List[Dict[str, str]]:
    """The job's samples, ``[{label, subject}]``, from ``.nerd-units.json`` (empty when there is none)."""
    try:
        data = json.loads((Path(workdir) / UNITS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [{"label": str(u.get("label")), "subject": str(u.get("subject_id") or "")}
            for u in data.get("units") or [] if u.get("label")]


def read(workdir: Path) -> Optional[Dict[str, Any]]:
    """The progress file of a task's output directory, or None."""
    try:
        data = json.loads((Path(workdir) / PROGRESS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("units"), list) else None


def _write(workdir: Path, units: Sequence[Mapping[str, Any]], *, read_logs: bool = False) -> None:
    """Write the progress file; ``read_at`` says when the logs were last read (for :data:`MIN_INTERVAL`)."""
    path = Path(workdir) / PROGRESS_FILE
    data: Dict[str, Any] = {"checked_at": _now(), "units": list(units)}
    if read_logs:
        data["read_at"] = data["checked_at"]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def summary(units: Sequence[Mapping[str, Any]], where: Optional[str] = None) -> Optional[str]:
    """``"On quest: 2 counted, 1 aligning, 4 waiting"``: how many samples are at each stage."""
    if not units:
        return None
    counts: Dict[str, int] = {}
    for unit in units:
        counts[str(unit.get("stage"))] = counts.get(str(unit.get("stage")), 0) + 1
    parts = ["%d %s" % (counts[stage], _WORDS[stage]) for stage in reversed(STAGES) if counts.get(stage)]
    head = "On %s: " % where if where else ""
    return head + ", ".join(parts)


def _old_unit(old: Optional[Mapping[str, Any]], label: str) -> Optional[Mapping[str, Any]]:
    return next((u for u in (old or {}).get("units") or [] if u.get("label") == label), None)


def _merge(old: Optional[Mapping[str, Any]], units: Sequence[Dict[str, str]],
           stages: Mapping[str, str]) -> List[Dict[str, Any]]:
    """Units with their new stage; ``since`` is kept while a unit's stage stays the same."""
    before = {str(u.get("label")): u for u in (old or {}).get("units") or []}
    now = _now()
    merged = []
    for unit in units:
        stage = stages.get(unit["label"], "waiting")
        previous = before.get(unit["label"]) or {}
        if (previous.get("stage") in STAGES and previous.get("stage") != "failed" and stage != "failed"
                and STAGES.index(previous["stage"]) > STAGES.index(stage)):
            stage = str(previous["stage"])  # a log read late never moves a sample back
        since = previous.get("since") if previous.get("stage") == stage else now
        merged.append({**unit, "stage": stage, "since": since or now})
    return merged


def update(executor: Any, spec: Any, row: Mapping[str, Any], attempt_state: str,
           *, force: bool = False) -> Optional[str]:
    """Read where the job's samples are and record it; return the task's message, or None.

    ``attempt_state`` is the scheduler attempt's state (``queued``,
    ``running``, ...). Only a running job's logs are read, at most every
    :data:`MIN_INTERVAL` seconds unless ``force``; a queued job's samples
    are all ``queued``. None means nothing to say (not a step that reports
    progress, no units, or the read failed): the caller keeps its message.
    """
    if str(row.get("task_name")) not in STEPS:
        return None
    workdir = Path(spec.workdir)
    units = units_of(workdir)
    if not units:
        return None
    where = str(row.get("executor_profile") or "") if row.get("executor_type") != "local" else None
    old = read(workdir)
    try:
        if attempt_state in ("pending", "submitting", "queued"):
            merged = _merge(None, units, {u["label"]: "queued" for u in units})
        elif attempt_state in ("running", "scheduler_completed"):
            if old is not None and not force and _age(old.get("read_at")) < MIN_INTERVAL:
                return summary(old["units"], where)
            from nerd.pipeline.plugins.mutcount import outputs

            names = {outputs.shapemapper_log_name(u["label"]): u["label"] for u in units}
            found = executor.matching_lines(spec, list(names), outputs.STAGE_PATTERN)
            seen = {names[name]: outputs.shapemapper_progress(lines) for name, lines in found.items()}
            stages = {label: stage for label, (stage, _) in seen.items()}
            merged = _merge(old, units, stages)
            for unit in merged:  # N7 runs count G→A as a second pass
                if unit["label"] in seen:
                    unit["n7"] = seen[unit["label"]][1]
                elif (old_unit := _old_unit(old, unit["label"])) is not None and "n7" in old_unit:
                    unit["n7"] = old_unit["n7"]
            _write(workdir, merged, read_logs=True)
            _copy_log(executor, spec, row)
            return summary(merged, where)
        else:
            return None
        _write(workdir, merged)
    except Exception as exc:  # progress is a courtesy; the job's state is what counts
        _log.info("Could not read the progress of task %s: %s", row.get("task_id"), exc)
        return summary(old["units"], where) if old else None
    return summary(merged, where)


def _copy_log(executor: Any, spec: Any, row: Mapping[str, Any]) -> None:
    """Copy the tail of a remote job's command log next to the progress file (a local job's is already here)."""
    if row.get("executor_type") in ("local", "controller", "synchronous") or not row.get("scheduler_id"):
        return
    from .models import JobHandle

    if (Path(spec.workdir) / "command.log").is_file():
        return  # collected already
    try:
        text = executor.logs(JobHandle(str(row["scheduler_id"])), spec, LOG_TAIL)
    except Exception as exc:
        _log.info("Could not read the log of task %s: %s", row.get("task_id"), exc)
        return
    path = Path(spec.workdir) / LOG_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def mark(workdir: Path, stage: str, *, keep_failed: bool = True) -> None:
    """Set every sample's stage (``fetching`` before collecting, ``done`` after), keeping ``failed`` ones."""
    workdir = Path(workdir)
    units = units_of(workdir)
    if not units:
        return
    old = read(workdir)
    before = {str(u.get("label")): u for u in (old or {}).get("units") or []}
    now = _now()
    merged = []
    for unit in units:
        previous = before.get(unit["label"]) or {}
        new = previous.get("stage") if keep_failed and previous.get("stage") == "failed" else stage
        kept = {"n7": previous["n7"]} if "n7" in previous else {}
        merged.append({**unit, **kept, "stage": new,
                       "since": previous.get("since") if previous.get("stage") == new else now})
    try:
        _write(workdir, merged)
    except OSError as exc:
        _log.info("Could not write the progress of %s: %s", workdir, exc)


def settle(workdir: Path) -> None:
    """After a job ends (collected, or cancelled): each sample by its exit code: done, failed or not run.

    A job from before nerd 0.3.11 wrote no exit codes: every sample is done.
    """
    workdir = Path(workdir)
    units = units_of(workdir)
    if not units:
        return
    if not (workdir / ".nerd-exit").is_dir():
        mark(workdir, "done")
        return
    stages = {}
    for unit in units:
        try:
            code = int((workdir / ".nerd-exit" / unit["label"]).read_text().strip())
        except (OSError, ValueError):
            stages[unit["label"]] = "not_run"
            continue
        stages[unit["label"]] = "done" if code == 0 else "failed"
    now = _now()
    try:
        _write(workdir, [{**u, **({"n7": p["n7"]} if (p := _old_unit(read(workdir), u["label"])) and "n7" in p else {}),
                          "stage": stages[u["label"]], "since": now} for u in units])
    except OSError as exc:
        _log.info("Could not write the progress of %s: %s", workdir, exc)


def _age(stamp: Any) -> float:
    try:
        then = datetime.strptime(str(stamp), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return float("inf")
    return time.time() - then.timestamp()


__all__ = ["PROGRESS_FILE", "STAGES", "units_of", "read", "summary", "update", "mark", "settle"]
