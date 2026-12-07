"""Run, submit and follow 0.3 tasks: what ``nerd run`` and ``nerd task`` call once A4c switches them.

Three entry points:

* :func:`run_task`: run a task now, in this process (``nerd run``).
  ``dry_run=True`` selects and returns the plan, writing nothing.
* :func:`submit_task`: run a task as a durable task on an executor
  profile (``nerd run --detach``). mut_count's job goes to the executor
  (local process, Slurm, Slurm over SSH) and this call returns once it is
  submitted; collection records its results later. Every other task runs
  inside this process at submission, as in 0.2.
* :func:`reconcile`, :func:`collect`, :func:`cancel`, :func:`retry`,
  :func:`logs`, :func:`wait`, :func:`watch`, :func:`list_tasks`,
  :func:`show_task`: the lifecycle (:mod:`nerd.scheduler.lifecycle`) over
  the person's task records, with :class:`StoreTaskHandler` recording
  collected outputs.

A task's record is in the results file of the person who ran it
(``.nerd/results/<netid>.sqlite``); create's is in the inputs store. Every
task starts by reaping stale claims (:func:`nerd.tasks.stale.reap_stale_claims`),
so a result whose task died is retried rather than taken for a cache hit.

A task running inside nerd has one *controller* attempt, with scheduler ID
``<host>:<pid>``, so a task left ``running`` by a process that died is
recognized and failed by the next launch, list or show.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Type, Union

from nerd.errors import NerdUserError
from nerd.reporting.summary import TaskIssue, TaskSummary
from nerd.scheduler import lifecycle
from nerd.scheduler.models import AttemptState, JobHandle, JobSpec, JobStatus, TaskState
from nerd.scheduler.profiles import ExecutorProfile, load_executor_profile, profile_resources
from nerd.steps.common import Unit, claim
from nerd.steps.stores import Workspace
from nerd.tasks.base import (
    Outcome, StepTask, TaskRun, claim_units, claimed_ids, read_unit_plan, set_claims, status_message, summarize,
    write_unit_plan,
)
from nerd.tasks.create import CreateTask
from nerd.tasks.mut_count import MutCountTask, clear_retry_outputs
from nerd.tasks.nmr_kinetic_fit import NmrKineticFitTask
from nerd.specs.workflows import parse_options, workflow_name
from nerd.tasks.records import StoreTaskRecords
from nerd.tasks.session import Session, open_session
from nerd.tasks.stale import reap_stale_claims
from nerd.tasks.tempgrad import TempgradTask
from nerd.tasks.timecourse import TimecourseTask
from nerd.utils.hashing import config_hash

PathLike = Union[str, os.PathLike]

#: The task class of each workflow.
TASKS: Dict[str, Type[StepTask]] = {
    "create": CreateTask,
    "mut_count": MutCountTask,
    "timecourse": TimecourseTask,
    "tempgrad": TempgradTask,
    "nmr_kinetic_fit": NmrKineticFitTask,
}
UNRECORDED = "The task ended without recording this result."
_TASK_STATES = {state.value for state in TaskState}


@dataclass
class TaskOutcome:
    """What a run or submission did: the task, its status and (when it ran here) its summary."""

    workflow: str
    status: str
    task_id: Optional[str] = None
    run_dir: Optional[Path] = None
    store: Optional[Path] = None
    summary: Optional[TaskSummary] = None
    detached: bool = False
    plan: Optional[Dict[str, Any]] = None
    children: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workflow": self.workflow, "status": self.status, "task_id": self.task_id,
            "run_dir": str(self.run_dir) if self.run_dir else None, "store": str(self.store) if self.store else None,
            "detached": self.detached, "children": list(self.children),
            "summary": self.summary.to_dict() if self.summary is not None else None, "plan": self.plan,
        }


# ---------------------------------------------------------------------------
# Loading a task
# ---------------------------------------------------------------------------

def _config(config: Union[PathLike, Mapping[str, Any]], project: Optional[PathLike],
            executor: Optional[str]) -> Tuple[Mapping[str, Any], Any]:
    """(config, experiment config): a path is resolved with the experiment's defaults."""
    from nerd.configuration import resolve_config
    from nerd.project import ProjectContext
    from nerd.utils.config import LoadedConfig

    if isinstance(config, Mapping) and not isinstance(config, LoadedConfig):
        cfg = dict(config)
        if executor:
            cfg["run"] = dict(cfg.get("run") or {}, executor=executor)
        return cfg, None
    context = ProjectContext(project=Path(project) if project is not None else None)
    return resolve_config(config, context=context, executor=executor)  # type: ignore[arg-type]


def load_task(
    workflow: str,
    config: Union[PathLike, Mapping[str, Any]],
    *,
    session: Optional[Session] = None,
    person: Optional[str] = None,
    project: Optional[PathLike] = None,
    executor: Optional[str] = None,
    lease_options: Optional[Mapping[str, Any]] = None,
    task_kwargs: Optional[Mapping[str, Any]] = None,
) -> StepTask:
    """The task for ``workflow`` and a config (a YAML path, or a mapping with ``project`` or ``session``).

    ``task_kwargs`` go to the task class (create: ``inputs``, ``origin``, ``lab``).
    """
    name = workflow_name(workflow)
    cfg, project_cfg = _config(config, project, executor)
    options = parse_options(name, cfg)
    if session is None:
        source = getattr(cfg, "source_path", None)
        session = open_session(project, person, config_path=source, project_config=project_cfg,
                               lease_options=lease_options)
    return TASKS[name](session, cfg, options, **dict(task_kwargs or {}))


def _config_dir(cfg: Mapping[str, Any]) -> Optional[str]:
    base = getattr(cfg, "base_dir", None)
    return str(base) if base is not None else None


def _config_hash(task: StepTask) -> str:
    return config_hash(dict(getattr(task.cfg, "hash_data", task.cfg)), length=64)


def _job_env(cfg: Mapping[str, Any], profile: Optional[ExecutorProfile]) -> Dict[str, str]:
    run = cfg.get("run") or {}
    env = {str(k): str(v) for k, v in (run.get("env") or {}).items()}
    if profile is not None:
        env.update({str(k): str(v) for k, v in (profile.options.get("env") or {}).items()})
    return env


def _profile(task: StepTask, name: Optional[str] = None) -> ExecutorProfile:
    try:
        return load_executor_profile(dict(task.cfg), name)
    except ValueError as exc:
        raise NerdUserError(str(exc), hint="Define the profile under executors: in the config or the experiment.") \
            from None


def _note_claims_in_progress(task: StepTask, cached: Sequence[Outcome]) -> None:
    for outcome in cached:
        rec = outcome.recorded
        if rec is not None and rec.status in ("pending", "running"):
            task.notes.append("%s: result %s is still being made by another task; it was not run again."
                              % (outcome.unit.label, rec.result_id))


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------

def plan_task(task: StepTask, units: Sequence[Unit], profile: Optional[ExecutorProfile] = None) -> Dict[str, Any]:
    """What a task would do: its units (with any identical existing result), skips and commands.

    With ``force``, an identical result is no cache hit: every unit would run.
    """
    force = bool(getattr(task.options, "force", False))

    def existing(unit: Unit) -> Any:
        return None if force else unit.existing

    plan: Dict[str, Any] = {
        "workflow": task.workflow, "label": task.label, "person": task.session.person,
        "results_file": str(task.session.results_store), "force": force,
        "units": [{"subject_kind": u.subject_kind, "subject_id": u.subject_id, "label": u.label,
                   "existing_result": existing(u).id if existing(u) is not None else None,
                   "existing_status": existing(u).status if existing(u) is not None else None,
                   "detail": task.describe(u), "notes": list(u.notes)} for u in units],
        "skipped": [{"label": s.label, "reason": s.reason} for s in task.skipped],
        "notes": list(task.notes),
    }
    if isinstance(task, MutCountTask):
        job = task.build_job(units, profile=profile)
        plan["commands"] = job.commands
        plan["stage_in"] = job.stage_in
        plan["unprepared"] = job.failures
        if len(task.partitions(units)) > 1:
            plan["work_units"] = [{"key": key, "label": label, "units": len(items)}
                                  for key, label, items in task.partitions(units)]
    return plan


# ---------------------------------------------------------------------------
# Running inside this process
# ---------------------------------------------------------------------------

def _controller_attempt(records: StoreTaskRecords, task_id: str, run_dir: Path, snapshot: Path,
                        cfg: Mapping[str, Any]) -> str:
    """A running controller attempt: this process, so a later launch can tell when it dies."""
    spec = JobSpec(command="", workdir=Path(run_dir), controller_cwd=_config_dir(cfg),
                   provenance={"controller_host": lifecycle.this_host()})
    row = records.create_attempt(task_id, lifecycle.CONTROLLER, lifecycle.CONTROLLER, spec, snapshot)
    key = row["scheduler_attempt_id"]
    records.transition_attempt(key, AttemptState.RUNNING, handle=JobHandle(lifecycle.controller_id()))
    records.transition_task(task_id, TaskState.RUNNING)
    return key


def _finish(records: StoreTaskRecords, task_id: str, key: str, summary: TaskSummary) -> None:
    records.transition_attempt(key, AttemptState.COMPLETED, status=JobStatus(AttemptState.COMPLETED, exit_code=0),
                               collected=True)
    records.transition_task(task_id, summary.status, status_message(summary))


def _fail(records: StoreTaskRecords, ws: Optional[Workspace], task_id: str, key: Optional[str],
          exc: BaseException) -> None:
    """Record a task that raised: release its claims, fail its attempt and the task."""
    message = "%s: %s" % (type(exc).__name__, exc) if str(exc) else type(exc).__name__
    try:
        if ws is not None:
            set_claims(ws, task_id, "failed", message)
        if key is not None:
            records.transition_attempt(key, AttemptState.VALIDATION_FAILED, collected=True,
                                       status=JobStatus(AttemptState.VALIDATION_FAILED, message=message))
        records.transition_task(task_id, TaskState.FAILED, message)
    except Exception:
        pass  # the original error matters more; the reaper releases what this missed


def _begin(task: StepTask, records: StoreTaskRecords, units: Sequence[Unit], run_dir: Path, backend: str, *,
           members: Optional[Sequence[Tuple[str, str, Optional[str], Any]]] = None, **extra: Any) -> str:
    """Record the task (``extra`` goes to ``begin_task``: a chosen ``task_id``, batch fields)."""
    scope_kind, scope_id = task.scope(units) if units else ("experiment", None)
    task_id = records.begin_task(
        task_name=task.workflow, scope_kind=scope_kind, scope_id=scope_id, output_dir=task.output_dir(),
        label=task.label, backend=backend, tool=task.tool(), tool_version=task.tool_version(),
        config_hash=_config_hash(task), **extra)
    records.record_scope_members(task_id, task.scope_members(units) if members is None else members)
    records.record_artifact(task_id, "run_dir", run_dir)
    return task_id


def _run_job_here(task: MutCountTask, run: TaskRun, units: Sequence[Unit],
                  profile: ExecutorProfile) -> List[TaskIssue]:
    """mut_count's job, run now in the run directory; then each unit recorded."""
    from nerd.containers import write_provenance
    from nerd.pipeline.runners.local import LocalRunner
    from nerd.utils.io import tail_lines

    issues: List[TaskIssue] = []
    execution, provenance = task.prepare_execution(profile, str(run.run_dir))
    job = task.build_job(units, profile=profile, container_execution=execution)
    runnable = []
    for unit in units:
        if unit.subject_id in job.failures:
            run.outcomes.append(Outcome(unit, task.record_unit(run, unit, failure=job.failures[unit.subject_id])))
        else:
            runnable.append(unit)
    if not runnable:
        return issues
    script = run.run_dir / "nerd-command.sh"
    script.write_text(job.script, encoding="utf-8")
    run.records.record_artifact(run.task_id, "job_script", script)
    if provenance is not None:
        provenance["command"] = job.script
        write_provenance(run.run_dir / ".nerd-container-provenance.json", provenance)
        run.records.record_container_provenance(run.task_id, provenance)
    code = LocalRunner().run(job.script, run.run_dir, env=_job_env(task.cfg, profile) or None)
    if code != 0:
        log_path = run.run_dir / "command.log"
        tail = tail_lines(log_path, 20)
        lines = [line for line in tail.splitlines() if line.strip()]
        issues.append(TaskIssue("job_failed", "The job exited with code %d%s" % (
            code, ": %s" % lines[-1].strip() if lines else "."),
            details={"exit_code": code, "log_path": str(log_path), "log_tail": tail}))
    for unit in runnable:
        run.outcomes.append(Outcome(unit, task.record_unit(run, unit)))
    return issues


def _run_here(task: StepTask, ws: Workspace, records: StoreTaskRecords, units: Sequence[Unit], *,
              backend: str, profile: Optional[ExecutorProfile] = None, task_id: Optional[str] = None) -> TaskOutcome:
    run_dir = task.make_run_dir()
    snapshot = task.write_snapshot(run_dir)
    task_id = _begin(task, records, units, run_dir, backend, task_id=task_id)
    key: Optional[str] = None
    run = TaskRun(task, ws, records, task_id, run_dir)
    try:
        key = _controller_attempt(records, task_id, run_dir, snapshot, task.cfg)
        to_run, cached = claim_units(run, units)
        _note_claims_in_progress(task, cached)
        run.outcomes.extend(cached)
        write_unit_plan(run_dir, to_run, cached)
        issues: List[TaskIssue] = []
        if to_run:
            set_claims(ws, task_id, "running")
            if isinstance(task, MutCountTask):
                issues = _run_job_here(task, run, to_run, profile or _profile(task))
            else:
                for unit in to_run:
                    run.outcomes.append(Outcome(unit, task.run_unit(run, unit)))
        set_claims(ws, task_id, "failed", UNRECORDED)
        summary = summarize(run, observations=task.task_observations(run) if to_run else [],
                            plots=task.report_plots(run), failures=issues)
        _finish(records, task_id, key, summary)
    except BaseException as exc:
        _fail(records, ws, task_id, key, exc)
        raise
    return TaskOutcome(task.workflow, summary.status, task_id, run_dir, records.path, summary)


def _run_create(task: CreateTask, *, backend: str, dry_run: bool) -> TaskOutcome:
    task.check_owner()
    if dry_run:
        return TaskOutcome(task.workflow, "dry_run", plan=task.plan())
    records = task.session.records("inputs")
    run_dir = task.make_run_dir()
    snapshot = task.write_snapshot(run_dir)
    task_id = _begin(task, records, [], run_dir, backend)
    key: Optional[str] = None
    try:
        key = _controller_attempt(records, task_id, run_dir, snapshot, task.cfg)
        summary = task.execute(TaskRun(task, None, records, task_id, run_dir))  # type: ignore[arg-type]
        _finish(records, task_id, key, summary)
    except BaseException as exc:
        _fail(records, None, task_id, key, exc)
        raise
    return TaskOutcome(task.workflow, summary.status, task_id, run_dir, records.path, summary)


def run_task(
    workflow: str,
    config: Union[PathLike, Mapping[str, Any]],
    *,
    dry_run: bool = False,
    session: Optional[Session] = None,
    person: Optional[str] = None,
    project: Optional[PathLike] = None,
    lease_options: Optional[Mapping[str, Any]] = None,
    task_kwargs: Optional[Mapping[str, Any]] = None,
    task_id: Optional[str] = None,
) -> TaskOutcome:
    """Run a task now, in this process; with ``dry_run``, return its plan and write nothing.

    mut_count runs its job here too, so its executor must be local; use
    :func:`submit_task` for any other. ``task_id`` names the new task
    (default: a new ID).
    """
    task = load_task(workflow, config, session=session, person=person, project=project,
                     lease_options=lease_options, task_kwargs=task_kwargs)
    return run_loaded(task, dry_run=dry_run, task_id=task_id)


def run_loaded(task: StepTask, *, dry_run: bool = False, task_id: Optional[str] = None) -> TaskOutcome:
    """:func:`run_task` for a task already loaded."""
    if isinstance(task, CreateTask):
        return _run_create(task, backend="local", dry_run=dry_run)
    session = task.session
    ws = session.workspace()
    records = session.records(task.records_role)
    profile = None
    if task.external:
        profile = _profile(task)
        if profile.executor_type != "local" and not dry_run:
            raise NerdUserError("The config runs %s on executor %s (%s), which only a detached task can use."
                                % (task.workflow, profile.name, profile.executor_type),
                                hint="Submit it with --detach, or choose a local executor.")
        task.validate_execution(profile)  # type: ignore[attr-defined]
    if not dry_run:
        reap_stale_claims(ws, records=records)
    units = task.select(ws)
    if dry_run:
        return TaskOutcome(task.workflow, "dry_run", plan=plan_task(task, units, profile))
    return _run_here(task, ws, records, units, backend=profile.name if profile else "local", profile=profile,
                     task_id=task_id)


# ---------------------------------------------------------------------------
# Submitting (detached)
# ---------------------------------------------------------------------------

def _remote_workdir(profile: ExecutorProfile, unit_dir: Path, batch_dir: Optional[Path]) -> Optional[str]:
    if profile.executor_type != "ssh_slurm":
        return None
    base = profile.options.get("remote_base_dir")
    if not base:
        raise NerdUserError("ssh_slurm profile %s has no remote_base_dir." % profile.name,
                            hint="Set remote_base_dir: the folder on the cluster where jobs run.")
    root = PurePosixPath(str(base))
    return str(root / batch_dir.name / unit_dir.name) if batch_dir is not None else str(root / unit_dir.name)


def _stage_out(profile: ExecutorProfile, patterns: Sequence[str]) -> List[str]:
    configured = profile.options.get("stage_out") or []
    if isinstance(configured, str):
        configured = [item.strip() for item in configured.split(",") if item.strip()]
    return list(dict.fromkeys([str(item) for item in configured] + list(patterns)))


def _finish_unsubmitted(run: TaskRun, issues: Sequence[TaskIssue] = ()) -> None:
    """A unit task with no job (all cached, or nothing could be prepared): finish it now."""
    task = run.task
    summary = summarize(run, observations=task.task_observations(run) if run.outcomes else [], failures=issues)
    run.records.transition_task(run.task_id, summary.status, status_message(summary))


def _submit_unit(task: MutCountTask, ws: Workspace, records: StoreTaskRecords, profile: ExecutorProfile,
                 resources: Mapping[str, Any], unit_dir: Path, units: Sequence[Unit], *,
                 batch_dir: Optional[Path] = None, parent_id: Optional[str] = None, unit_key: Optional[str] = None,
                 unit_label: Optional[str] = None, unit_index: Optional[int] = None,
                 task_id: Optional[str] = None) -> str:
    """Claim ``units`` for a new task (``task_id``, else a new ID) and submit their job; returns its ID."""
    from nerd.containers import write_provenance

    unit_dir.mkdir(parents=True, exist_ok=True)
    snapshot = task.write_snapshot(unit_dir)
    members = None if parent_id is None else [(u.subject_kind, u.subject_id, u.label, None) for u in units]
    task_id = _begin(task, records, units, unit_dir, profile.name, members=members, parent_task_id=parent_id,
                     unit_key=unit_key, unit_label=unit_label, unit_index=unit_index, task_id=task_id)
    run = TaskRun(task, ws, records, task_id, unit_dir)
    try:
        to_run, cached = claim_units(run, units)
        _note_claims_in_progress(task, cached)
        run.outcomes.extend(cached)
        if not to_run:
            write_unit_plan(unit_dir, [], cached)
            _finish_unsubmitted(run)
            return task_id
        remote = _remote_workdir(profile, unit_dir, batch_dir)
        execution, provenance = task.prepare_execution(profile, remote or str(unit_dir))
        job = task.build_job(to_run, profile=profile, container_execution=execution)
        runnable = []
        for unit in to_run:
            if unit.subject_id in job.failures:
                run.outcomes.append(Outcome(unit, task.record_unit(run, unit, failure=job.failures[unit.subject_id])))
            else:
                runnable.append(unit)
        write_unit_plan(unit_dir, runnable, cached, extra={"prepared_failures": job.failures})
        if not runnable:
            _finish_unsubmitted(run)
            return task_id
        spec = JobSpec(
            command=job.script, workdir=unit_dir, env=_job_env(task.cfg, profile), resources=dict(resources),
            remote_workdir=remote, preamble=profile.options.get("preamble"), stage_in=job.stage_in,
            stage_out=_stage_out(profile, job.stage_out), controller_cwd=_config_dir(task.cfg),
            provenance=dict(provenance or {}, controller_host=lifecycle.this_host()))
        if provenance is not None:
            provenance["command"] = job.script
            write_provenance(unit_dir / ".nerd-container-provenance.json", provenance)
            records.record_container_provenance(task_id, provenance)
    except BaseException as exc:
        _fail(records, ws, task_id, None, exc)
        raise
    # submit_attempt fails the task and releases its claims itself when the executor refuses.
    lifecycle.submit_attempt(records, task_id, spec, profile, snapshot, handler=StoreTaskHandler(task.session))
    return task_id


def submit_task(
    workflow: str,
    config: Union[PathLike, Mapping[str, Any]],
    *,
    executor: Optional[str] = None,
    session: Optional[Session] = None,
    person: Optional[str] = None,
    project: Optional[PathLike] = None,
    lease_options: Optional[Mapping[str, Any]] = None,
    task_kwargs: Optional[Mapping[str, Any]] = None,
    task_id: Optional[str] = None,
) -> TaskOutcome:
    """Submit a task on an executor profile (``executor``, else the config's ``run.executor``).

    mut_count returns once its job is submitted (``status`` is the task's
    state, e.g. ``submitted``); a selection spanning two or more reaction
    groups fans out into one job per group under a batch task. Other tasks
    run here and return finished. ``task_id`` names the task submitted (a
    batch's own task), default a new ID.
    """
    task = load_task(workflow, config, session=session, person=person, project=project, executor=executor,
                     lease_options=lease_options, task_kwargs=task_kwargs)
    return submit_loaded(task, executor=executor, task_id=task_id)


def submit_loaded(task: StepTask, *, executor: Optional[str] = None, task_id: Optional[str] = None) -> TaskOutcome:
    """:func:`submit_task` for a task already loaded."""
    profile = _profile(task, executor)
    if isinstance(task, CreateTask):
        outcome = _run_create(task, backend=profile.name, dry_run=False)
        outcome.detached = True
        return outcome
    session = task.session
    ws = session.workspace()
    records = session.records(task.records_role)
    if not isinstance(task, MutCountTask):
        reap_stale_claims(ws, records=records)
        units = task.select(ws)
        outcome = _run_here(task, ws, records, units, backend=profile.name, task_id=task_id)
        outcome.detached = True
        return outcome
    task.validate_execution(profile)
    reap_stale_claims(ws, records=records)
    units = task.select(ws)
    resources = profile_resources(profile, dict(task.cfg.get("run") or {}))
    run_dir = task.make_run_dir()
    partitions = task.partitions(units)
    if len(partitions) == 1:
        task_id = _submit_unit(task, ws, records, profile, resources, run_dir, units, task_id=task_id)
        row = records.latest_attempt_for_task(task_id)
        return TaskOutcome(task.workflow, str(row["task_state"]), task_id, run_dir, records.path, detached=True)
    task.write_snapshot(run_dir)
    parent_id = _begin(task, records, units, run_dir, profile.name, task_id=task_id)
    records.transition_task(parent_id, TaskState.SUBMITTED, "%d work units planned" % len(partitions))
    children: List[str] = []
    for index, (key, label, items) in enumerate(partitions):
        try:
            children.append(_submit_unit(task, ws, records, profile, resources, run_dir / key, items,
                                         batch_dir=run_dir, parent_id=parent_id, unit_key=key, unit_label=label,
                                         unit_index=index))
        except Exception:
            # Recorded on the unit's task; one bad group must not stop the others.
            children.extend(child for child in records.child_task_ids(parent_id) if child not in children)
    if not records.child_task_ids(parent_id):
        records.transition_task(parent_id, TaskState.FAILED, "No work units could be submitted.")
    state = str(records.rollup_parent(parent_id)["state"]) if records.child_task_ids(parent_id) else "failed"
    return TaskOutcome(task.workflow, state, parent_id, run_dir, records.path, detached=True,
                       children=records.child_task_ids(parent_id))


# ---------------------------------------------------------------------------
# Collection: the lifecycle's handler
# ---------------------------------------------------------------------------

class StoreTaskHandler:
    """Records what a detached task's job wrote; see :class:`nerd.scheduler.lifecycle.TaskHandler`."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def _task(self, row: Mapping[str, Any]) -> StepTask:
        from nerd.utils.config import load_config

        workflow = workflow_name(str(row["task_name"]))
        cfg = load_config(Path(str(row["config_path"])))
        return TASKS[workflow](self.session, cfg, parse_options(workflow, cfg))

    def _units(self, task: StepTask, ws: Workspace, workdir: Path) -> Tuple[List[Unit], Dict[str, Any]]:
        plan = read_unit_plan(workdir)
        pairs = [(item["subject_kind"], item["subject_id"]) for item in plan.get("units", [])]
        units = task.select(ws, only=pairs) if pairs else []  # type: ignore[call-arg]
        return units, plan

    def collect(self, records: StoreTaskRecords, row: Mapping[str, Any], spec: JobSpec) -> Tuple[str, Optional[str]]:
        task = self._task(row)
        if not isinstance(task, MutCountTask):
            raise ValueError("Task %s (%s) ran inside nerd; there is nothing to collect." % (
                row["task_id"], row["task_name"]))
        task_id = str(row["task_id"])
        ws = self.session.workspace()
        units, plan = self._units(task, ws, Path(spec.workdir))
        run = TaskRun(task, ws, records, task_id, Path(spec.workdir))
        for unit in units:
            if not claimed_ids(ws, [unit], task_id):
                task.notes.append("%s: this task no longer holds its claim, so the result was not recorded."
                                  % unit.label)
                continue
            run.outcomes.append(Outcome(unit, task.record_unit(run, unit)))
        set_claims(ws, task_id, "failed", "The job's outputs did not record this result.")
        failures = [TaskIssue("job_preparation", message, item=subject_id)
                    for subject_id, message in (plan.get("prepared_failures") or {}).items()]
        summary = summarize(run, observations=task.task_observations(run), plots=task.report_plots(run),
                            failures=failures, metrics={"cached_results": plan.get("cached", [])})
        status = summary.status if summary.status in _TASK_STATES else TaskState.COMPLETED.value
        return status, status_message(summary)

    def abandon(self, records: StoreTaskRecords, task_id: str, message: Optional[str]) -> None:
        if Path(records.path) != self.session.results_store:
            return  # create's records: it claims no results
        set_claims(self.session.workspace(), task_id, "failed", message or UNRECORDED)

    def prepare_retry(self, records: StoreTaskRecords, row: Mapping[str, Any], spec: JobSpec) -> JobSpec:
        task = self._task(row)
        if isinstance(task, MutCountTask):
            spec = clear_retry_outputs(spec)
        ws = self.session.workspace()
        units, _ = self._units(task, ws, Path(spec.workdir))
        # The failed results of this task are claimed again, in place.
        claim(ws, units, task_id=str(row["task_id"]), force=bool(getattr(task.options, "force", False)))
        return spec


# ---------------------------------------------------------------------------
# The lifecycle over a person's task records
# ---------------------------------------------------------------------------

def records_for(session: Session, task_id: str) -> StoreTaskRecords:
    """The records holding ``task_id``: your results file, or (the owner's create tasks) the inputs store."""
    results = session.records("results")
    if results.exists(task_id):
        return results
    if session.is_owner and session.inputs_store.is_file():
        inputs = session.records("inputs")
        if inputs.exists(task_id):
            return inputs
    raise NerdUserError("Task %s is not one of %s's tasks in %s." % (task_id, session.person, session.root),
                        hint="Run `nerd task list` to see your tasks.")


def _with_handler(action: Callable[..., Any]) -> Callable[..., Any]:
    def wrapped(session: Session, task_id: str, *args: Any, **kwargs: Any) -> Any:
        return action(records_for(session, task_id), task_id, *args, handler=StoreTaskHandler(session), **kwargs)
    wrapped.__name__ = action.__name__
    wrapped.__doc__ = action.__doc__
    return wrapped


reconcile = _with_handler(lifecycle.reconcile)
cancel = _with_handler(lifecycle.cancel)
retry = _with_handler(lifecycle.retry)
logs = _with_handler(lifecycle.logs)
wait = _with_handler(lifecycle.wait)
watch = _with_handler(lifecycle.watch)


def collect(session: Session, task_id: str) -> Dict[str, Any]:
    """Fetch a finished job's outputs and record its results."""
    return lifecycle.collect(records_for(session, task_id), task_id, StoreTaskHandler(session))


def show_task(session: Session, task_id: str, *, refresh: bool = True) -> Dict[str, Any]:
    """A task's overview (reconciled first unless ``refresh`` is False), with its artifacts."""
    records = records_for(session, task_id)
    row = reconcile(session, task_id) if refresh else records.task_overview(task_id)
    overview = dict(records.task_overview(task_id) if records.is_parent_task(task_id) else row)
    overview["artifacts"] = records.artifacts(task_id)
    overview["store"] = str(records.path)
    return overview


def list_tasks(session: Session, *, label: Optional[str] = None, state: Optional[str] = None,
               task_name: Optional[str] = None, limit: int = 50, refresh: bool = True) -> List[Dict[str, Any]]:
    """Your root tasks, newest first (the owner's list includes create tasks)."""
    handler = StoreTaskHandler(session)
    rows = lifecycle.list_tasks(session.records("results"), label=label, state=state, task_name=task_name,
                                limit=limit, refresh=refresh, handler=handler)
    if session.is_owner and session.inputs_store.is_file():
        rows += lifecycle.list_tasks(session.records("inputs"), label=label, state=state, task_name=task_name,
                                     limit=limit, refresh=refresh, handler=handler)
    return sorted(rows, key=lambda row: str(row["id"]), reverse=True)[:limit]


__all__ = [
    "TASKS", "TaskOutcome", "StoreTaskHandler", "load_task", "plan_task", "run_task", "run_loaded",
    "submit_task", "submit_loaded", "records_for", "reconcile", "collect", "cancel", "retry", "logs", "wait",
    "watch", "show_task", "list_tasks",
]
