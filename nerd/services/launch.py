"""Starting a step from the web API: a dry run answered at once, a real run started without blocking.

``POST /experiments/{e}/run`` mirrors ``nerd run STEP``: a :class:`RunRequest`
becomes the :class:`~nerd.services.runs.StepRequest` the command line
would build (:func:`step_request`), so the same defaults, strict keys and
selection apply, and the dry run shows the equivalent command.

**Not blocking.** A step can run for minutes (a timecourse fit) or hours
(mut_count on the cluster), and an HTTP request must not wait for it.
:func:`start` checks the request (a bad key or an empty selection is an
error at once), chooses the task's ID, and starts the run in a thread of
the server process. It returns as soon as the task's row is in the
person's results file, so ``GET /tasks/{id}`` and the event stream see the
task by the time the caller has its ID; an error before that (another
writer holds the file, nothing selected) is raised to the caller instead.

* With a **local** executor the thread runs the step as ``nerd run STEP``
  does (mut_count's ShapeMapper job included) and records its results.
* With a **remote** executor it submits the step as ``nerd run STEP
  --detach --profile NAME`` does, then follows the task as ``nerd task
  wait`` does, collecting its results when the job ends. If the server
  stops first, the task stays submitted; ``nerd task wait ID`` collects it.

Each run's messages go to ``<output_dir>/run_logs/<task_id>.log`` (the
command line's run logs live there too); ``GET /tasks/{id}/logs`` serves
it after the job's own command log.

B3b's re-fit starts its timecourse with :func:`start` too.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from nerd import ids
from nerd.errors import NerdUserError, SelectionError
from nerd.services import runs

#: How long :func:`start` waits for the task's row before answering anyway (seconds).
START_WAIT = 30.0
#: How often a remote task is followed (seconds): each look asks Slurm and reads the samples' logs.
FOLLOW_POLL = 20.0
#: Which steps take which subjects (grp_ IDs or labels, smp_ IDs, nmr_ IDs).
TAKES = {
    "mut_count": ("reaction_group", "sample"),
    "timecourse": ("reaction_group",),
    "tempgrad": ("reaction_group", "nmr_reaction"),
    "nmr_kinetic_fit": ("nmr_reaction",),
}
_WORDS = {"reaction_group": "reaction groups", "sample": "samples", "nmr_reaction": "NMR reactions"}


@dataclass
class RunRequest:
    """What ``POST /experiments/{e}/run`` takes (§4), plus ``missing``.

    ``subjects`` are the IDs (or group labels) to run on: ``grp_`` for
    reaction groups, ``smp_`` for samples (mut_count), ``nmr_`` for NMR
    reactions. ``set`` maps dotted keys to values, as ``--set KEY=VALUE``
    does (a string is read as the command line reads it; numbers, lists
    and booleans are taken as they are). ``uses`` maps a subject to the
    result it uses; ``exclude`` lists samples to leave out; ``outliers``
    is timecourse's ``outliers`` list. ``missing`` runs every subject
    without a result (``--missing``). ``values`` is a step block merged
    after ``set``, for callers inside nerd (B3b's refit carries the base
    version's settings in it); the API does not take it, and
    :func:`command_line` does not show it.
    """

    step: str
    subjects: Sequence[str] = ()
    set: Mapping[str, Any] = field(default_factory=dict)
    uses: Mapping[str, str] = field(default_factory=dict)
    exclude: Sequence[str] = ()
    outliers: Sequence[str] = ()
    executor: Optional[str] = None
    force: bool = False
    dry_run: bool = False
    missing: bool = False
    values: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# The request as `nerd run` would build it
# ---------------------------------------------------------------------------

def _derived_ids(root: Path, refs: Sequence[str]) -> set:
    """Which of these smp_ IDs are derived samples (read-only)."""
    from nerd.read.files import inputs_path
    from nerd.store.connect import open_store

    if not refs:
        return set()
    conn = open_store(inputs_path(root), "inputs", read_only=True)
    try:
        marks = ", ".join("?" for _ in refs)
        return {str(row[0]) for row in conn.execute(
            "SELECT id FROM derived_samples WHERE id IN (%s)" % marks, tuple(refs))}
    finally:
        conn.close()


def _subjects(step: str, subjects: Sequence[str], root: Path) -> Dict[str, List[str]]:
    """``{kind: [refs]}``: subjects by kind, checked against what the step takes."""
    found: Dict[str, List[str]] = {"reaction_group": [], "sample": [], "nmr_reaction": []}
    for text in (str(s).strip() for s in subjects):
        if not text:
            continue
        if ids.is_id(text, "sample"):
            kind = "sample"
        elif ids.is_id(text, "nmr_reaction"):
            kind = "nmr_reaction"
        else:
            kind = "reaction_group"  # a grp_ ID or a label
        if kind not in TAKES[step]:
            raise SelectionError("%s runs on %s, not %s (%s)." % (
                step, " or ".join(_WORDS[k] for k in TAKES[step]), _WORDS[kind], text),
                hint="Choose %s in the sidebar." % " or ".join(_WORDS[k] for k in TAKES[step]))
        if text not in found[kind]:
            found[kind].append(text)
    if found["sample"]:
        derived = _derived_ids(root, found["sample"])
        found["derived_sample"] = [ref for ref in found["sample"] if ref in derived]
        found["sample"] = [ref for ref in found["sample"] if ref not in derived]
    return found


def _value(value: Any) -> str:
    """A --set value: a string as typed, anything else as JSON (which YAML reads back)."""
    return value if isinstance(value, str) else json.dumps(value)


def _sets(run: RunRequest, found: Mapping[str, List[str]]) -> List[str]:
    sets = ["%s=%s" % (key, _value(value)) for key, value in dict(run.set or {}).items()]
    if found.get("derived_sample"):
        sets.append("derived_samples=%s" % json.dumps(found["derived_sample"]))
    if found.get("nmr_reaction"):
        sets.append("nmr_reactions=%s" % json.dumps(found["nmr_reaction"]))
    if run.outliers:
        sets.append("outliers=%s" % json.dumps([str(item) for item in run.outliers]))
    if run.executor:
        sets.append("run.executor=%s" % run.executor)
    return sets


def step_request(run: RunRequest, root: Path) -> runs.StepRequest:
    """The :class:`~nerd.services.runs.StepRequest` ``nerd run`` builds from the same choices."""
    step = runs.step_name(run.step)
    found = _subjects(step, list(run.subjects or ()), Path(root))
    return runs.StepRequest(
        step, missing=bool(run.missing), groups=found["reaction_group"], samples=found["sample"],
        exclude=[str(item) for item in run.exclude or ()], sets=_sets(run, found),
        uses=["%s=%s" % (subject, result) for subject, result in dict(run.uses or {}).items()],
        force=bool(run.force), executor=run.executor or None, cwd=Path(root), values=dict(run.values or {}))


def command_line(request: runs.StepRequest, *, remote: bool) -> str:
    """The ``nerd run`` command that does the same (``--detach --profile`` for a remote executor)."""
    words = ["nerd", "run", request.step]
    if request.missing:
        words.append("--missing")
    for flag, values in (("--groups", request.groups), ("--samples", request.samples),
                         ("--exclude", request.exclude)):
        if values:
            words += [flag, ",".join(values)]
    for text in request.uses:
        words += ["--uses", text]
    for text in request.sets:
        if remote and text.startswith("run.executor="):
            continue
        words += ["--set", text]
    if request.force:
        words.append("--force")
    if remote and request.executor:
        words += ["--detach", "--profile", request.executor]
    return " ".join(shlex.quote(word) for word in words)


def _executor(built: runs.StepConfig, root: Path) -> Tuple[str, bool]:
    """(executor name, whether it is remote) the run uses."""
    from nerd.project import load_project
    from nerd.settings.executors import executor_profile_for
    from nerd.settings.services import settings_for

    name = str((built.resolved.get("run") or {}).get("executor") or built.executor or "local")
    project = load_project(Path(root))
    try:
        profile = executor_profile_for(name, settings_for(project))
    except NerdUserError:
        if name == "local":
            return name, False
        raise
    return name, profile.executor_type != "local"


def build(run: RunRequest, root: Path) -> Tuple[runs.StepRequest, runs.StepConfig]:
    """The request and its config, checked as ``nerd run`` checks them (strict keys, a selection)."""
    request = step_request(run, root)
    return request, runs.build_step_config(request, project=Path(root))


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------

def dry_run(run: RunRequest, root: Path, *, person: Optional[str] = None) -> Dict[str, Any]:
    """What a run would select and do, without writing anything (``nerd run STEP --dry-run``).

    Keys: ``step``, ``dry_run`` (True), ``executor``, ``remote``,
    ``label``, ``selection`` (the subject IDs it would run on),
    ``units`` (each with the identical existing result, if any, and what
    the step would do), ``makes`` (how many new results it would make),
    ``skipped``, ``notes``, ``commands`` (mut_count's ShapeMapper commands),
    ``command`` (the equivalent ``nerd run`` line), ``config`` (the run and
    step blocks as they would run) and ``sources`` (where each value came
    from).
    """
    request, built = build(run, root)
    executor, remote = _executor(built, root)
    outcome = runs.run_step(built, project=Path(root), person=person, dry_run=True)
    plan = outcome.outcome.plan or {}
    units = [dict(unit) for unit in plan.get("units", [])]
    return {
        "step": built.step, "dry_run": True, "executor": executor, "remote": remote,
        "label": plan.get("label") or built.label,
        "selection": [str(unit["subject_id"]) for unit in units],
        "units": units, "makes": sum(1 for unit in units if not unit.get("existing_result")),
        "skipped": list(plan.get("skipped", [])), "notes": list(plan.get("notes", [])),
        "commands": [str(command) for command in plan.get("commands", []) or []],
        "command": command_line(request, remote=remote),
        "config": built.blocks(), "sources": dict(built.sources),
    }


# ---------------------------------------------------------------------------
# A real run, in a thread
# ---------------------------------------------------------------------------

@dataclass
class _Run:
    task_id: str
    root: Path
    person: str
    built: runs.StepConfig
    executor: str
    remote: bool
    log_path: Path
    follow: bool = True
    done: threading.Event = field(default_factory=threading.Event)
    error: Optional[BaseException] = None
    status: Optional[str] = None


_RUNS: Dict[str, _Run] = {}
_LOCK = threading.Lock()
_ACTIVE = [0]
_LEVEL: List[Optional[int]] = [None]


class _ThisThread(logging.Filter):
    def __init__(self, ident: int) -> None:
        super().__init__()
        self.ident = ident

    def filter(self, record: logging.LogRecord) -> bool:
        return record.thread == self.ident


def _start_log(path: Path) -> logging.Handler:
    """Send this thread's ``nerd`` messages (INFO and up) to ``path``."""
    logger = logging.getLogger("nerd")
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    handler.addFilter(_ThisThread(threading.get_ident()))
    with _LOCK:
        if _ACTIVE[0] == 0:
            _LEVEL[0] = logger.level
            if logger.getEffectiveLevel() > logging.INFO:
                logger.setLevel(logging.INFO)
        _ACTIVE[0] += 1
        logger.addHandler(handler)
    return handler


def _stop_log(handler: logging.Handler) -> None:
    logger = logging.getLogger("nerd")
    with _LOCK:
        logger.removeHandler(handler)
        _ACTIVE[0] -= 1
        if _ACTIVE[0] == 0 and _LEVEL[0] is not None:
            logger.setLevel(_LEVEL[0])
    handler.close()


def _follow(job: _Run) -> None:
    """Follow a submitted task until it ends, collecting its results (``nerd task wait``)."""
    from nerd.services import tasks

    tasks.watch_task(job.root, job.task_id, on_update=lambda view: None, person=job.person, collect=True,
                     poll_interval=FOLLOW_POLL)


def _work(job: _Run) -> None:
    log = logging.getLogger("nerd.web.run")
    handler = _start_log(job.log_path)
    try:
        log.info("Task %s: %s on %s, started from the web UI by %s.", job.task_id, job.built.step,
                 job.executor, job.person)
        if job.remote:
            outcome = runs.submit_step(job.built, project=job.root, person=job.person, executor=job.executor,
                                       task_id=job.task_id)
            job.status = outcome.status
            log.info("Task %s: %s.", job.task_id, outcome.status)
            if job.follow and outcome.status not in ("completed", "completed_with_warnings", "partial_success",
                                                     "failed", "failed_qc", "cancelled"):
                _follow(job)
        else:
            outcome = runs.run_step(job.built, project=job.root, person=job.person, task_id=job.task_id)
            job.status = outcome.status
        log.info("Task %s ended: %s.", job.task_id, job.status)
    except BaseException as exc:  # recorded on the task when it had begun; kept for start()
        job.error = exc
        log.error("Task %s failed: %s", job.task_id, exc, exc_info=not isinstance(exc, NerdUserError))
    finally:
        _stop_log(handler)
        job.done.set()


def task_state(root: Path, person: str, task_id: str) -> Optional[str]:
    """The task's state in the person's results file (read-only), or None when it is not there (yet)."""
    from nerd.steps.stores import results_path

    path = results_path(Path(root), person)
    if not path.is_file():
        return None
    try:
        conn = sqlite3.connect("file:%s?mode=ro" % path.as_posix(), uri=True, timeout=2.0)
        try:
            row = conn.execute("SELECT state FROM core_tasks WHERE id = ?", (task_id,)).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return str(row[0]) if row is not None else None


def run_log_path(output_dir: Path, task_id: str) -> Path:
    """Where a web run's messages go: ``<output_dir>/run_logs/<task_id>.log``."""
    return Path(output_dir) / "run_logs" / ("%s.log" % task_id)


def _output_dir(built: runs.StepConfig, root: Path) -> Path:
    from nerd.project import load_project

    run = built.resolved.get("run") or {}
    if run.get("output_dir"):
        from nerd.utils.config import output_dir_for

        return output_dir_for(built.resolved)
    return Path(load_project(Path(root)).output_dir)


def start(run: RunRequest, root: Path, *, person: Optional[str] = None, wait: float = START_WAIT,
          follow: bool = True, task_id: Optional[str] = None) -> Dict[str, Any]:
    """Start a run in a thread and return ``{task_id, step, executor, remote, state, command}`` without
    waiting for it to finish.

    Raises the run's error when it fails before its task exists (a bad
    key, nothing selected, another writer holding the file). ``follow``
    (remote executors) keeps collecting the task until it ends.
    ``task_id`` names the task (default: a new ID).
    """
    from nerd.settings.services import current_person

    who = person or current_person()
    request, built = build(run, root)
    executor, remote = _executor(built, root)
    task_id = task_id or ids.new_id("task")
    job = _Run(task_id, Path(root), who, built, executor, remote, run_log_path(_output_dir(built, root), task_id),
               follow=follow)
    with _LOCK:
        _RUNS[task_id] = job
    threading.Thread(target=_work, args=(job,), name="nerd-run-%s" % task_id, daemon=True).start()
    deadline = time.monotonic() + max(0.0, wait)
    state = None
    while True:
        state = task_state(job.root, who, task_id)
        if state is not None or job.done.is_set() or time.monotonic() >= deadline:
            break
        job.done.wait(0.05)
    if state is None and job.done.is_set():
        state = task_state(job.root, who, task_id)
        if state is None:
            error = job.error
            if isinstance(error, NerdUserError):
                raise error
            raise NerdUserError("The run did not start: %s" % (error or "no task was recorded."),
                                hint="The server log has the details.")
    return {"task_id": task_id, "step": built.step, "executor": executor, "remote": remote,
            "state": state or "starting", "command": command_line(request, remote=remote)}


def join(task_id: str, timeout: Optional[float] = None) -> Optional[str]:
    """Wait for a run started here to stop (tests, shutdown); its final status, or None if still going."""
    job = _RUNS.get(task_id)
    if job is None:
        return None
    if not job.done.wait(timeout):
        return None
    return job.status if job.error is None else "failed"


#: Tasks followed by :func:`resume` (task ID -> its thread).
_FOLLOWED: Dict[str, threading.Thread] = {}
#: Task states of a submitted job that still needs following.
_UNFINISHED = ("submitted", "running", "awaiting_collection", "collecting")


def resume(root: Path, person: str) -> List[str]:
    """Follow the person's submitted jobs in ``root`` that nothing in this server follows; their task IDs.

    A run started from the web app is followed by the thread that started
    it, until the server stops. A server started later (or a job submitted
    with ``nerd run --detach``) picks the job up here, so its progress,
    state and results keep coming in. Reads only, unless there is a job to
    follow.
    """
    from nerd.steps.stores import results_path

    if os.environ.get("NERD_NO_FOLLOW"):  # a second, look-only server
        return []
    path = results_path(Path(root), person)
    if not path.is_file():
        return []
    try:
        conn = sqlite3.connect("file:%s?mode=ro" % path.as_posix(), uri=True, timeout=2.0)
        try:
            rows = conn.execute(
                "SELECT DISTINCT t.id FROM core_tasks t JOIN core_scheduler_attempts a ON a.task_id = t.id "
                "WHERE t.parent_task_id IS NULL AND t.state IN (%s) "
                "AND a.executor_type NOT IN ('controller', 'synchronous')" % ", ".join("?" for _ in _UNFINISHED),
                _UNFINISHED).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    started = []
    with _LOCK:
        for (task_id,) in rows:
            task_id = str(task_id)
            mine = _RUNS.get(task_id)
            if mine is not None and not mine.done.is_set():
                continue
            thread = _FOLLOWED.get(task_id)
            if thread is not None and thread.is_alive():
                continue
            thread = threading.Thread(target=_resume_one, args=(Path(root), person, task_id),
                                      name="nerd-follow-%s" % task_id, daemon=True)
            _FOLLOWED[task_id] = thread
            thread.start()
            started.append(task_id)
    return started


def _resume_one(root: Path, person: str, task_id: str) -> None:
    from nerd.services import tasks

    log = logging.getLogger("nerd.web.run")
    try:
        log.info("Task %s: following it again.", task_id)
        tasks.watch_task(root, task_id, on_update=lambda view: None, person=person, collect=True,
                         poll_interval=FOLLOW_POLL)
    except Exception as exc:  # the next resume tries again
        log.warning("Task %s: could not follow it: %s", task_id, exc)


def running() -> List[str]:
    """IDs of the runs this server started that have not stopped."""
    with _LOCK:
        return [task_id for task_id, job in _RUNS.items() if not job.done.is_set()]


__all__ = ["RunRequest", "START_WAIT", "TAKES", "step_request", "command_line", "build", "dry_run", "start",
           "join", "running", "resume", "task_state", "run_log_path"]
