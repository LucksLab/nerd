"""Results and the review loop (§4, owned by B3b).

* ``GET /experiments/{e}/tree`` (S7)
* ``GET /experiments/{e}/results``, ``GET /results/{id}``
* ``POST /results/{id}/accept``, ``/unaccept``, ``/reject`` (S1)
* ``GET /results/{id}/residuals`` (S4), ``GET /results/{id}/kdeg-context`` (S5, D5)
* ``GET|POST /experiments/{e}/staged``, ``DELETE /staged/{id}`` (S3)
* ``POST /experiments/{e}/groups/{g}/refit`` (S3)
* ``GET /experiments/{e}/history`` (S8)
* ``GET /experiments/{e}/accepted``

Each route is a thin call into :mod:`nerd.services.review` (and
:mod:`nerd.services.progress`); the person is the one running the server.
A result path has no experiment in it, so the result is looked up in the
results files of the experiments the person has opened. The services'
:class:`~nerd.services.review.ReviewNotFound` is a
:class:`~nerd.errors.NotFoundError` (404) and
:class:`~nerd.services.review.StaleResult` a
:class:`~nerd.errors.ConflictError` (409).

Importing this module adds the review watchers to the event stream
(:func:`nerd.services.live.add_watcher`): ``{type: "event", event}`` for
each new history event and ``{type: "staged"}`` when someone's staged drops
change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from fastapi import APIRouter, Body, Query
from pydantic import BaseModel, ConfigDict, Field

from nerd.api import deps

router = APIRouter(tags=["review"])


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Model(BaseModel):
    """Response models allow extra keys, so a service may add a field before the model names it."""

    model_config = ConfigDict(extra="allow")


class Person(Model):
    id: str
    netid: str
    name: Optional[str] = None


class Subject(Model):
    kind: str
    id: str
    label: Optional[str] = None


class Use(Model):
    kind: str
    id: str
    role: str = ""


class QCCheckOut(Model):
    name: str
    item: Optional[str] = None
    value: Any = None
    warn: Optional[float] = None
    fail: Optional[float] = None
    level: Optional[str] = Field(None, description="ok, warn, fail, or none (no threshold).")
    message: Optional[str] = None


class QCOut(Model):
    status: str
    warn: bool = False
    fail: bool = False
    checks: List[QCCheckOut] = []


class ResultRow(Model):
    """A result as in results.json, without payload, plus its verdict state."""

    id: str
    step: str
    subject: Subject
    owner: str
    person: Person
    version: int
    latest_version: Optional[int] = None
    task: Optional[str] = None
    settings: Dict[str, Any] = {}
    uses: List[Use] = []
    qc: QCOut
    status: str
    message: Optional[str] = None
    pick: Optional[Literal["picked", "rejected"]] = None
    picked_at: Optional[str] = None
    saved_to_lab: bool = False
    created_at: str
    accepted: bool = Field(description="The current version of its lineage, picked (or a mut_count that passed QC).")
    accepted_via: Optional[Literal["pick", "qc"]] = None
    is_latest: bool = Field(description="The current version of its lineage: the highest usable, not rejected.")
    fresh: bool = Field(description="The current version, waiting for a verdict.")
    current_version: Optional[int] = None
    source: Optional[str] = None
    metrics: Optional[Dict[str, Optional[float]]] = Field(
        None, description="A mut count's metrics by name (median_depth, median_mutation_rate, aligned_pct, …).")


class ResultList(Model):
    experiment: str
    results: List[ResultRow]


class Moved(Model):
    site: int
    valtype: Optional[str] = None
    kobs_before_per_s: float
    kobs_after_per_s: float
    fold: float


class Changes(Model):
    """What a refit changed, against the version it started from (``refit_of``)."""

    refit_of: str
    dropped: List[Dict[str, Any]] = []
    kdeg_seed: Optional[str] = None
    median_r2_before: Optional[float] = None
    median_r2_after: Optional[float] = None
    n_sites_moved: int = Field(description="Sites whose k_obs moved more than 1.5x.")
    moved: List[Moved] = []


class ResultFull(ResultRow):
    payload: Dict[str, Any] = Field(description="By step: see the module docstring of nerd.services.payloads.")
    changes: Optional[Changes] = None


class VerdictOut(ResultRow):
    changed: bool = Field(description="False when the result already had this verdict.")


class StepProgress(Model):
    state: str = Field(description="none, ran, accepted, running, excluded, na, or partial for several subjects.")
    n_accepted: int = 0
    n_ran: int = 0
    n_total: int = 0
    running: int = 0
    n_excluded: int = 0
    n_failed: int = 0
    fresh: int = 0
    n_staged: int = 0
    result_id: Optional[str] = None
    version: Optional[int] = None
    owner: Optional[str] = None
    accepted_via: Optional[str] = None
    symbol: Optional[str] = None
    round: Optional[str] = None
    note: Optional[str] = None
    series: Optional[List[str]] = Field(None, description="tempgrad only: the IDs (keys) of the series it covers.")


class TreeSequencingSample(Model):
    id: str
    name: Optional[str] = None
    kind: str
    progress: Dict[str, StepProgress]


class TreeReaction(Model):
    id: str
    name: Optional[str] = None
    time_s: Optional[float] = None
    treated: bool = True
    temperature_c: Optional[float] = None
    replicate: Optional[int] = None
    progress: Dict[str, StepProgress]
    sequencing_samples: List[TreeSequencingSample]


class TreeGroup(Model):
    id: str
    label: str
    varies: Optional[str] = None
    temperature_c: Optional[float] = None
    progress: Dict[str, StepProgress]
    reactions: List[TreeReaction]


class TreeNmr(Model):
    id: str
    label: str
    reaction_type: Optional[str] = None
    temperature_c: Optional[float] = None
    progress: Dict[str, StepProgress]


class TreeSeries(Model):
    id: str = Field(description="The series key (results.subject_id).")
    label: str = Field(description="construct · buffer · probe · T range; NMR: type · substrate · probe · T range.")
    source: Literal["timecourse", "endpoint", "nmr"]
    group_ids: List[str] = Field(description="Reaction groups whose results the series used.")
    nmr_reaction_ids: List[str] = Field(description="NMR reactions whose results the series used.")
    temperatures_c: List[float]
    progress: Dict[str, StepProgress] = Field(description="{tempgrad: ...}, as `nerd status` counts it.")


class TreeOut(Model):
    experiment: str
    kind: Literal["probing", "nmr"]
    owner: Optional[str] = None
    group_steps: List[str]
    nmr_steps: List[str]
    groups: List[TreeGroup]
    nmr_reactions: List[TreeNmr]
    series: List[TreeSeries] = Field(default_factory=list, description="tempgrad series with a result you see.")
    states: List[str]
    legend: Dict[str, str]


class Threshold(Model):
    warn: Optional[float] = None
    fail: Optional[float] = None
    source: Optional[str] = Field(None, description="experiment, lab or default (nerd's packaged number).")
    origin: Optional[str] = None
    comparator: Optional[str] = None
    placeholder: bool = False


class ResidualSample(Model):
    sample_id: str
    sample_name: Optional[str] = None
    time_s: float
    treated: int
    excluded: bool


class ResidualSite(Model):
    site: int
    base: Optional[str] = None
    round: Optional[str] = None


class Suggested(Model):
    sample_id: str
    sample_name: Optional[str] = None
    site: int
    base: Optional[str] = None
    valtype: str
    resid_sd: float


class ResidualsOut(Model):
    result_id: str
    group_id: str
    valtype: str
    valtypes: List[str]
    times: List[float]
    samples: List[ResidualSample]
    sites: List[ResidualSite]
    cells: List[List[Optional[float]]] = Field(description="Residual in SDs, per sample (row) and site (column).")
    observed: List[List[Optional[float]]]
    fitted: List[List[Optional[float]]]
    residual_sd: Optional[float] = None
    left_out: List[Dict[str, Any]] = []
    threshold: Threshold
    suggested: List[Suggested]


class ReviewCheck(Model):
    name: str
    value: Optional[float] = None
    warn: Optional[float] = None
    fail: Optional[float] = None
    level: str
    source: Optional[str] = None
    comparator: Optional[str] = None
    placeholder: bool = False


class KdegReference(Model):
    result_id: str
    step: Optional[str] = None
    kdeg_per_s: Optional[float] = None
    ratio: Optional[float] = None
    nmr: bool = False


class KdegSummary(Model):
    round: Optional[str] = None
    value_per_s: float
    se_per_s: Optional[float] = None
    half_life_s: Optional[float] = None
    ci95: Optional[List[float]] = None
    ci95_rel: Optional[float] = None
    n_sites: Optional[int] = None
    n_sites_total: Optional[int] = None
    chi2_red: Optional[float] = None
    nmr_ratio: Optional[float] = None
    reference: Optional[KdegReference] = None
    checks: List[ReviewCheck] = []
    flags: List[str] = []


class FreeKdeg(Model):
    site: int
    valtype: Optional[str] = None
    kdeg_per_s: float
    r2: Optional[float] = None


class GroupKdeg(Model):
    group_id: str
    label: Optional[str] = None
    temperature_c: Optional[float] = None
    kdeg_per_s: float
    se: Optional[float] = None
    result_id: str
    this_group: bool = False


class NmrPoint(Model):
    temperature_c: Optional[float] = None
    k_per_s: float
    se: Optional[float] = None
    result_id: str


class NmrFit(Model):
    result_id: str
    target_label: Optional[str] = None
    ea_kcal_per_mol: Optional[float] = None
    ln_a: Optional[float] = None


class Match(Model):
    same_probe: bool
    same_buffer: bool
    probe_concentration_diff_m: Optional[float] = None
    temperature_diff_c: Optional[float] = None


class Candidate(Model):
    kind: Literal["timecourse", "nmr", "nmr_arrhenius", "saved"]
    seed: str = Field(description="The kdeg_seed value that chooses this candidate on a refit.")
    result_id: str
    label: str
    kdeg_per_s: float
    se_per_s: Optional[float] = None
    temperature_c: Optional[float] = None
    probe_id: Optional[str] = None
    buffer_id: Optional[str] = None
    probe_concentration_m: Optional[float] = None
    match: Match
    ratio: Optional[float] = Field(None, description="This result's k_deg over the candidate's.")
    chosen: bool = False


class KdegContextOut(Model):
    result_id: str
    group_id: str
    temperature_c: Optional[float] = None
    kdeg: Optional[KdegSummary] = None
    free_round_kdeg: List[FreeKdeg]
    groups: List[GroupKdeg]
    nmr: List[NmrPoint]
    nmr_fit: Optional[NmrFit] = None
    candidates: List[Candidate]
    chosen: Optional[str] = Field(None, description="The result the current version was seeded from, if any.")


class StagedRow(Model):
    id: str
    owner: str
    person: Person
    group_id: str
    group_label: Optional[str] = None
    kind: Literal["sample", "point"]
    sample_id: str
    sample_name: Optional[str] = None
    site: Optional[int] = None
    valtype: Optional[str] = None
    reason: Optional[str] = None
    created_at: str
    created: Optional[bool] = None
    task_id: Optional[str] = Field(None, description="The refit using this drop; null while it waits for one.")
    task_state: Optional[str] = Field(None, description="That refit's task state (starting until it is recorded).")


class StagedList(Model):
    experiment: str
    staged: List[StagedRow]


class StageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    group_id: Optional[str] = Field(None, description="Leave out to stage a sample in every time group holding it.")
    kind: Literal["sample", "point"]
    sample_id: str
    site: Optional[int] = None
    valtype: Optional[str] = None
    reason: Optional[str] = None


class StageOut(Model):
    staged: List[StagedRow]


class Unstaged(Model):
    id: str
    group_id: str
    kind: str
    sample_id: str
    site: Optional[int] = None
    valtype: Optional[str] = None
    reason: Optional[str] = None


class RefitIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    result_id: Optional[str] = Field(None, description="The version to start from (default: your current one).")
    kdeg_seed: Optional[str] = Field(None, description="A kdeg-context candidate's seed, chosen by the person.")


class RefitOut(Model):
    task_id: str
    state: Optional[str] = Field(None, description="The task's state when the answer was sent.")
    step: str = "timecourse"
    executor: Optional[str] = None
    remote: Optional[bool] = None
    command: Optional[str] = Field(None, description="The nerd run line for the subjects and drops; the base "
                                                     "version's settings travel with the request.")
    group_id: str
    group_label: Optional[str] = None
    refit_of: str = Field(description="The version the refit starts from.")
    staged: List[str] = Field(description="The staged drops it uses; deleted when its result is usable.")
    kdeg_seed: Optional[str] = None
    person: str


class Event(Model):
    id: str
    owner: Optional[str] = None
    person: Person
    at: str
    kind: str = Field(description="accept, unaccept, reject, stage_drop, unstage_drop, refit, save, or run.")
    subject_kind: Optional[str] = None
    subject_id: Optional[str] = None
    subject_label: Optional[str] = None
    result_id: Optional[str] = None
    detail: Dict[str, Any] = {}
    derived: bool = Field(description="True for a run entry, derived from the task rows at read time.")


class HistoryOut(Model):
    experiment: str
    events: List[Event]
    next_before: Optional[str] = Field(None, description="Pass as before= for the next (older) page.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _add_watchers() -> None:
    from nerd.services import live, review

    live.add_watcher(review.watch_events)
    live.add_watcher(review.watch_staged)


_add_watchers()


def _result_home(result_id: str) -> Tuple[str, Path]:
    from nerd.services.review import find_result

    found = find_result(deps.known_experiments(), result_id)
    if found is None:
        raise deps.NotFoundError("No open experiment has a result %s." % result_id,
                                 hint="Open its experiment first, or check the ID.")
    return found


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/experiments/{e}/tree", response_model=TreeOut)
def get_tree(e: str, owner: Optional[str] = Query(None, description="Count only this person's results.")):
    from nerd.services.progress import tree

    root = deps.experiment_root(e)
    return dict(tree(root, owner=owner), experiment=e)


@router.get("/experiments/{e}/results", response_model=ResultList)
def get_results(e: str, step: Optional[str] = None, subject: Optional[str] = None, owner: Optional[str] = None,
                latest: bool = Query(True, description="Only each lineage's current version.")):
    from nerd.services import review

    root = deps.experiment_root(e)
    return {"experiment": e, "results": review.list_results(root, step=step, subject=subject, owner=owner,
                                                            latest=latest)}


@router.get("/results/{result_id}", response_model=ResultFull)
def get_result(result_id: str):
    from nerd.services import review

    _, root = _result_home(result_id)
    return review.get_result(root, result_id)


def _verdict(result_id: str, action: str) -> Dict[str, Any]:
    from nerd.services import review

    _, root = _result_home(result_id)
    return getattr(review, action)(result_id, project=root, person=deps.current_person())


@router.post("/results/{result_id}/accept", response_model=VerdictOut)
def post_accept(result_id: str):
    return _verdict(result_id, "accept")


@router.post("/results/{result_id}/unaccept", response_model=VerdictOut)
def post_unaccept(result_id: str):
    return _verdict(result_id, "unaccept")


@router.post("/results/{result_id}/reject", response_model=VerdictOut)
def post_reject(result_id: str):
    return _verdict(result_id, "reject")


@router.get("/results/{result_id}/residuals", response_model=ResidualsOut)
def get_residuals(result_id: str, valtype: Optional[str] = None):
    from nerd.services import review

    _, root = _result_home(result_id)
    return review.residuals(root, result_id, valtype=valtype)


@router.get("/results/{result_id}/kdeg-context", response_model=KdegContextOut)
def get_kdeg_context(result_id: str):
    from nerd.services import review

    _, root = _result_home(result_id)
    return review.kdeg_context(root, result_id)


@router.get("/experiments/{e}/staged", response_model=StagedList)
def get_staged(e: str, group: Optional[str] = Query(None, description="A group label or grp_ ID.")):
    from nerd.services import review

    root = deps.experiment_root(e)
    return {"experiment": e, "staged": review.list_staged(root, person=deps.current_person(), group=group)}


@router.post("/experiments/{e}/staged", response_model=StageOut)
def post_staged(e: str, body: StageIn):
    from nerd.services import review

    root = deps.experiment_root(e)
    return {"staged": review.stage(root, person=deps.current_person(), kind=body.kind, sample_id=body.sample_id,
                                   group_id=body.group_id, site=body.site, valtype=body.valtype,
                                   reason=body.reason)}


@router.delete("/staged/{staged_id}", response_model=Unstaged)
def delete_staged(staged_id: str):
    from nerd.services import review

    found = review.find_staged(deps.known_experiments(), staged_id)
    if found is None:
        raise deps.NotFoundError("No open experiment has a staged drop %s." % staged_id,
                                 hint="GET /experiments/{e}/staged lists yours.")
    return review.unstage(staged_id, project=found[1], person=deps.current_person())


@router.post("/experiments/{e}/groups/{g}/refit", response_model=RefitOut)
def post_refit(e: str, g: str, body: Optional[RefitIn] = Body(None)):
    from nerd.services import review

    root = deps.experiment_root(e)
    body = body or RefitIn()
    return review.refit(root, g, person=deps.current_person(), result_id=body.result_id,
                        kdeg_seed=body.kdeg_seed)


@router.get("/experiments/{e}/history", response_model=HistoryOut)
def get_history(e: str, before: Optional[str] = None, limit: int = Query(50, ge=1, le=500)):
    from nerd.services import review

    root = deps.experiment_root(e)
    return dict(review.history(root, before=before, limit=limit), experiment=e)


@router.get("/experiments/{e}/accepted", response_model=ResultList)
def get_accepted(e: str, step: Optional[str] = None):
    from nerd.services import review

    root = deps.experiment_root(e)
    return {"experiment": e, "results": review.accepted_results(root, step=step)}
