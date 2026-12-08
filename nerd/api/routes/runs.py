"""Running steps and tasks (§4, owned by B3c).

* ``POST /experiments/{e}/run``: mirrors ``nerd run STEP`` (``dry_run`` returns the selection)
* ``GET /experiments/{e}/tasks``, ``GET /tasks/{id}``, ``GET /tasks/{id}/logs``
* ``GET /experiments/{e}/events``: Server-Sent Events
* ``GET /results/{id}/log``: the raw run log (S6)

A run does not block the request: :func:`nerd.services.launch.start`
starts it in a thread of the server and the route answers with the task's
ID once the task is recorded. The event stream polls the store files
read-only (:class:`nerd.services.live.Tracker`). Logs are plain text.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Literal, Optional, Union

from fastapi import APIRouter, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from nerd.api import deps

router = APIRouter(tags=["runs"])

TEXT = {200: {"content": {"text/plain": {"schema": {"type": "string"}}}, "description": "The log, as text."}}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

Step = Literal["mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit"]


class RunBody(BaseModel):
    """What to run, as ``nerd run STEP`` takes it."""

    model_config = ConfigDict(populate_by_name=True)

    step: Step
    subjects: List[str] = Field(default_factory=list, description="grp_ IDs (or labels), smp_ IDs, nmr_ IDs.")
    set_: Dict[str, Any] = Field(default_factory=dict, alias="set",
                                 description="Dotted key -> value, as --set KEY=VALUE (run.KEY for the run block).")
    uses: Dict[str, str] = Field(default_factory=dict, description="Subject -> the res_ ID it uses.")
    exclude: List[str] = Field(default_factory=list, description="Samples to leave out of the groups.")
    outliers: List[str] = Field(default_factory=list, description="timecourse: [GROUP:]SAMPLE:SITE_BASE:VALTYPE.")
    executor: Optional[str] = Field(None, description="Executor name; default: the experiment's.")
    force: bool = False
    dry_run: bool = False
    missing: bool = Field(False, description="Every subject without a result of this step (--missing).")


class RunStarted(BaseModel):
    task_id: str
    step: str
    executor: str
    remote: bool = Field(description="True: submitted to a cluster and followed until it ends.")
    state: str = Field(description="The task's state when the answer was sent (starting: not recorded yet).")
    command: str = Field(description="The nerd run command that does the same.")


class Unit(BaseModel):
    subject_kind: str
    subject_id: str
    label: str
    existing_result: Optional[str] = None
    existing_status: Optional[str] = None
    detail: Any = None
    notes: List[str] = Field(default_factory=list)


class Skipped(BaseModel):
    label: str
    reason: str


class DryRun(BaseModel):
    step: str
    dry_run: Literal[True]
    executor: str
    remote: bool
    label: str
    selection: List[str] = Field(description="The subject IDs it would run on.")
    units: List[Unit]
    makes: int = Field(description="How many new results it would make (no identical result yet, or force).")
    skipped: List[Skipped]
    notes: List[str]
    commands: List[str] = Field(description="mut_count: the ShapeMapper commands.")
    command: str = Field(description="The nerd run command that does the same.")
    config: Dict[str, Any]
    sources: Dict[str, str]


class Task(BaseModel):
    id: str
    experiment: Optional[str] = None
    step: str
    owner: Optional[str] = None
    executor: str
    state: str = Field(description="nerd's task state: pending, submitted, running, awaiting_collection, ..., "
                                   "completed, completed_with_warnings, partial_success, failed, failed_qc, "
                                   "cancelled.")
    scope: str
    subjects: List[str]
    result_count: int
    results: List[str]
    progress: float = Field(ge=0.0, le=1.0)
    message: str
    label: str
    created_at: Optional[str] = None
    ended_at: Optional[str] = None
    units: Optional[int] = Field(None, description="A batch's number of work units (one job per group).")
    stages: Optional[List[TaskStage]] = Field(
        None, description="Where each sample of a submitted mut_count job is, read from its logs while it runs.")


class TaskStage(BaseModel):
    label: str
    subject: str = ""
    stage: str = Field(description="queued, waiting, started, aligning, counting, counted, fetching, done, failed or not_run.")
    since: Optional[str] = Field(None, description="When the sample reached this stage (UTC).")
    message: Optional[str] = Field(None, description="Why the sample's result failed, when it did.")


Task.model_rebuild()


class TaskList(BaseModel):
    experiment: str
    tasks: List[Task]


class UnitTask(BaseModel):
    id: str
    label: Optional[str] = None
    state: str
    message: str


class Transition(BaseModel):
    at: Optional[str] = None
    entity: str
    state: str
    message: str


class TaskDetail(Task):
    unit_tasks: List[UnitTask]
    transitions: List[Transition]
    artifacts: Dict[str, str]
    run_dir: Optional[str] = None
    output_dir: str
    refreshed: bool = Field(description="True when the executor was asked first (refresh=true, your task).")


class ResultSummary(BaseModel):
    id: str
    step: str
    subject: Dict[str, str]
    owner: str
    version: int
    task: Optional[str] = None
    status: str
    qc: Dict[str, Any]
    pick: Optional[str] = None
    message: str = ""
    created_at: Optional[str] = None


class StreamMessage(BaseModel):
    """One message of the event stream (the ``data`` of an SSE message, as JSON)."""

    type: Literal["ready", "task", "result", "event", "staged", "tree"]
    task: Optional[Task] = None
    result: Optional[ResultSummary] = None
    event: Optional[Dict[str, Any]] = Field(None, description="A history event (B3b).")
    experiment: Optional[str] = Field(None, description="ready: the experiment followed.")
    at: Optional[str] = Field(None, description="ready: the server's clock.")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/experiments/{e}/run", response_model=Union[RunStarted, DryRun])
def run_step(e: str, body: RunBody) -> Dict[str, Any]:
    """Run a step as ``nerd run STEP`` does. With ``dry_run``: what it would select and do, nothing written.
    Without: ``{task_id}`` at once, while the run goes on in the server."""
    from nerd.services import launch

    root = deps.experiment_root(e)
    request = launch.RunRequest(
        body.step, subjects=body.subjects, set=body.set_, uses=body.uses, exclude=body.exclude,
        outliers=body.outliers, executor=body.executor, force=body.force, dry_run=body.dry_run,
        missing=body.missing)
    person = deps.current_person()
    if body.dry_run:
        return launch.dry_run(request, root, person=person)
    return launch.start(request, root, person=person)


@router.get("/experiments/{e}/tasks", response_model=TaskList)
def get_tasks(e: str, owner: Optional[str] = Query(None, description="A NetID or ppl_ ID."),
              state: Optional[str] = None, step: Optional[Step] = None,
              limit: int = Query(100, ge=1, le=1000)) -> Dict[str, Any]:
    """Everyone's step tasks in the experiment, newest first."""
    from nerd.services import launch, live

    root = deps.experiment_root(e)
    try:
        launch.resume(root, deps.current_person())  # keep following your submitted jobs
    except Exception:
        pass
    return {"experiment": e, "tasks": live.list_tasks(root, e, owner=owner, state=state, step=step, limit=limit)}


@router.get("/tasks/{task_id}", response_model=TaskDetail)
def get_task(task_id: str, refresh: bool = Query(
        False, description="Ask the executor first and record what it says (your own tasks only).")
             ) -> Dict[str, Any]:
    """One task, with its work units, state changes and artifacts."""
    from nerd.services import live

    return live.show_task(task_id, refresh=refresh, person=deps.current_person())


@router.post("/tasks/{task_id}/cancel", response_model=Task)
def post_task_cancel(task_id: str) -> Dict[str, Any]:
    """Stop your own submitted task: its job is cancelled; a mut_count job keeps the samples it finished."""
    from nerd.services import live

    return live.cancel_task(task_id, person=deps.current_person())


@router.get("/tasks/{task_id}/logs", response_class=PlainTextResponse, responses=TEXT)
def get_task_logs(task_id: str, tail: int = Query(200, ge=0, description="Lines per log; 0 for all.")) -> str:
    """The task's logs as text: each job's command log, then nerd's own messages for a run started here."""
    from nerd.services import live

    return live.task_logs(task_id, tail=tail)


@router.get("/results/{result_id}/log", response_class=PlainTextResponse, responses=TEXT)
def get_result_log(result_id: str) -> str:
    """The raw run log of a result, as text (S6): ShapeMapper's log for mut_count, else its task's logs."""
    from nerd.services import live

    text, _ = live.result_log(result_id)
    return text


@router.get("/experiments/{e}/events", response_class=StreamingResponse, responses={200: {
    "model": StreamMessage, "description": "Server-Sent Events; each message's data is a StreamMessage.",
    "content": {"text/event-stream": {"schema": {"type": "string"}}}}})
async def get_events(
        e: str,
        poll: float = Query(1.0, ge=0.02, le=60.0, description="Seconds between looks at the store files."),
        heartbeat: float = Query(15.0, ge=0.1, le=300.0, description="Seconds between keep-alive comments."),
        max_messages: Optional[int] = Query(None, ge=1, description="End after this many messages (tests)."),
        max_seconds: Optional[float] = Query(None, gt=0, description="End after this long (tests)."),
) -> StreamingResponse:
    """Live updates (SSE): task changes, new results and progress (``tree``), read from the store files.

    The first message is ``{type: ready}``. The stream only reads files;
    a file Dropbox is replacing is read again at the next poll."""
    from nerd.services import live
    from nerd.store.schema import utc_now

    root = await run_in_threadpool(deps.experiment_root, e)
    tracker = live.Tracker(root, e)

    async def stream():
        started = time.monotonic()
        await run_in_threadpool(tracker.poll)  # what is there now: the baseline, not news
        yield "retry: 3000\n\n"
        yield live.sse({"type": "ready", "experiment": e, "at": utc_now()}, event_id=0)
        sent, quiet_since = 0, time.monotonic()
        while max_seconds is None or time.monotonic() - started < max_seconds:
            await asyncio.sleep(poll)
            for message in await run_in_threadpool(tracker.poll):
                sent += 1
                yield live.sse(message, event_id=sent)
                quiet_since = time.monotonic()
                if max_messages is not None and sent >= max_messages:
                    return
            if time.monotonic() - quiet_since >= heartbeat:
                yield ": keep-alive\n\n"
                quiet_since = time.monotonic()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
