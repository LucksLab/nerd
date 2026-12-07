"""Creating samples (§4 "Create", S10, owned by B3a): the sample draft, tokens and ladders.

Each route is a thin call into :mod:`nerd.services.draft`, which the old web
UI (``nerd webui create``) and the terminal wizard share.

* ``GET /experiments/{e}/draft``: the draft, with its ``revision``.
* Every change to a draft names the ``revision`` it was based on and returns
  ``{result, draft}`` (the draft at its next revision). A stale revision is
  409; anyone but the experiment owner gets 403. ``PUT .../draft`` replaces
  parts of it (label, patterns, rows, staged entities, group labels).
* ``POST .../draft/list``: list the FASTQ folder (here or on the cluster),
  or take a listing or plain names.
* ``POST .../draft/patterns/preview`` and ``/suggest`` read only;
  ``/apply`` reads the names into their columns.
* ``POST .../draft/stage`` and ``/unstage``: a new construct, buffer or
  sequencing run, imported with the samples; ``/nt-rows`` (read only) seeds
  a new construct's numbering; ``GET /entity-fields``: what each form asks.
  ``/stage-files`` stages entry files (.construct, .buffer, .seqrun).
* ``GET .../draft/known/{construct|buffer}`` (and ``.../draft/constructs``):
  every construct or buffer samples may be assigned (staged, this
  experiment's, the lab's, your other experiments'); ``POST .../draft/assign``
  points the samples naming a value at one.
* ``POST .../draft/fill``, ``/groups/find``, ``/groups/{label}/ladder``.
* ``POST .../draft/check`` (read only), ``/import`` (all or nothing) and
  ``/write-config``.
* ``GET /tokens``, ``POST|DELETE /tokens/{name}``: your name tokens.
* ``GET|POST /ladders``: saved time ladders (the lab's when you have one).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from nerd.api import deps
from nerd.services import draft as draft_service

router = APIRouter(tags=["create"])

Names = Union[str, List[str]]


# ---------------------------------------------------------------------------
# The draft
# ---------------------------------------------------------------------------

class DraftRow(BaseModel):
    """One sample row: its cells (sheet columns), where each came from, and how its name read."""

    uid: int
    values: Dict[str, Any]
    origins: Dict[str, str] = Field(description="Per column: '', fastq, pattern, group, batch or manual.")
    context: Dict[str, Any] = Field(default_factory=dict, description="Tokens read that fill no column.")
    unmatched: bool = Field(False, description="No pattern read this row's name.")
    pattern: Optional[str] = Field(None, description="The pattern that read the name.")
    pattern_index: Optional[int] = Field(None, description="Its position in the draft's patterns.")


class LadderPoints(BaseModel):
    name: str
    points_s: List[float]


class DraftGroup(BaseModel):
    """A reaction group found in the draft (the fields of inputs.json's reaction_groups, with rows for sample_ids)."""

    key_id: str
    label: str
    varies: str
    fixed: Dict[str, Any]
    rows: List[int] = Field(description="The uids of the group's rows.")
    n_rows: int
    timepoints: List[int]
    ladder: Optional[LadderPoints] = None
    needs_ladder: bool
    ladder_too_short: bool


class DraftCounts(BaseModel):
    rows: int
    unmatched: int
    read: int


class Draft(BaseModel):
    experiment: Optional[str] = Field(None, description="The exp_ ID.")
    experiment_name: Optional[str] = None
    owner: Optional[str] = Field(None, description="The owner's NetID.")
    can_edit: bool = Field(description="Whether you (the owner) may change the draft.")
    revision: int
    updated_at: Optional[str] = None
    updated_by: Optional[str] = None
    label: str
    source: str = Field(description="local, or the executor whose folder was listed.")
    fq_source: str
    fq_dir: str
    patterns: List[str]
    label_template: str
    columns: List[str]
    rows: List[DraftRow]
    counts: DraftCounts
    staged: Dict[str, List[Dict[str, Any]]]
    resolution: Dict[str, Dict[str, str]]
    groups: List[DraftGroup]
    last_import: Optional[Dict[str, Any]] = None


class Changed(BaseModel):
    changed: List[str]


class DraftChanged(BaseModel):
    result: Changed
    draft: Draft


class RowEdit(BaseModel):
    uid: Optional[int] = Field(None, description="Leave out for a new row.")
    values: Dict[str, Any] = Field(default_factory=dict)


class GroupLabel(BaseModel):
    key_id: str
    label: str


class DraftPut(BaseModel):
    revision: int
    label: Optional[str] = None
    patterns: Optional[List[str]] = None
    label_template: Optional[str] = None
    rows: Optional[List[RowEdit]] = Field(None, description="The rows, in order; rows left out are deleted.")
    staged: Optional[Dict[str, List[Dict[str, Any]]]] = None
    groups: Optional[List[GroupLabel]] = None


def _person() -> str:
    return deps.current_person()


@router.get("/experiments/{e}/draft", response_model=Draft)
def get_draft(e: str) -> Dict[str, Any]:
    return draft_service.get(deps.experiment_root(e), person=_person())


@router.put("/experiments/{e}/draft", response_model=DraftChanged)
def put_draft(e: str, body: DraftPut) -> Dict[str, Any]:
    changes = body.model_dump(exclude_unset=True, exclude={"revision"})
    return draft_service.update(deps.experiment_root(e), revision=body.revision, person=_person(), **changes)


# ---------------------------------------------------------------------------
# Step 1: source
# ---------------------------------------------------------------------------

class ListBody(BaseModel):
    revision: int
    source: Optional[str] = Field(None, description="local, or an ssh_slurm executor of the experiment (quest).")
    dir: Optional[str] = Field(None, description="The FASTQ folder (relative to the experiment, or on the cluster).")
    listing: Optional[Names] = Field(None, description="Pasted `ls` output, or file names.")
    names: Optional[Names] = Field(None, description="Plain sample names, when there are no FASTQ files.")
    replace: bool = True


class Listed(BaseModel):
    files: int = Field(description="FASTQ files seen.")
    pairs: int = Field(description="Rows made from R1/R2 pairs.")
    unpaired: List[str]
    added: int
    rows: int
    source: str
    fq_source: str
    fq_dir: str


class ListChanged(BaseModel):
    result: Listed
    draft: Draft


@router.post("/experiments/{e}/draft/list", response_model=ListChanged)
def list_fastqs(e: str, body: ListBody) -> Dict[str, Any]:
    return draft_service.list_fastqs(
        deps.experiment_root(e), revision=body.revision, person=_person(), source=body.source, dir=body.dir,
        listing=body.listing, names=body.names, replace=body.replace)


# ---------------------------------------------------------------------------
# Step 2: names
# ---------------------------------------------------------------------------

class PreviewBody(BaseModel):
    patterns: Optional[List[str]] = Field(None, description="Tried in order (default: the draft's).")
    limit: Optional[int] = Field(None, description="Return only the first rows.")


class PatternInfo(BaseModel):
    pattern: str
    matched: int
    warnings: List[str]
    error: Optional[str] = None


class PreviewRow(BaseModel):
    uid: int
    sample_name: str
    pattern: Optional[int] = Field(description="The index of the pattern that read the name, or null.")
    values: Dict[str, Any]
    raw: Dict[str, Any]
    trailing: str


class NameRef(BaseModel):
    uid: int
    sample_name: str


class Preview(BaseModel):
    revision: int
    patterns: List[PatternInfo]
    rows: List[PreviewRow]
    unmatched: List[NameRef]
    matched: int
    total: int


@router.post("/experiments/{e}/draft/patterns/preview", response_model=Preview)
def preview_patterns(e: str, body: PreviewBody) -> Dict[str, Any]:
    return draft_service.preview_patterns(deps.experiment_root(e), body.patterns, limit=body.limit)


class SuggestBody(BaseModel):
    name: Optional[str] = Field(None, description="Default: the first name no pattern reads.")
    patterns: Optional[List[str]] = Field(None, description="Default: the draft's.")


class Suggestion(BaseModel):
    revision: int
    name: Optional[str]
    pattern: Optional[str] = Field(description="null when nerd has nothing to suggest.")
    based_on: Optional[str] = Field(None, description="The pattern it edits; null for a guess from the name.")
    values: Dict[str, Any]
    raw: Dict[str, Any]
    reads: int = Field(description="How many unread names it reads.")
    unread: int
    message: Optional[str] = None


@router.post("/experiments/{e}/draft/patterns/suggest", response_model=Suggestion)
def suggest_pattern(e: str, body: SuggestBody) -> Dict[str, Any]:
    return draft_service.suggest_pattern(deps.experiment_root(e), name=body.name, patterns=body.patterns)


class ApplyBody(BaseModel):
    revision: int
    patterns: List[str]
    rows: Optional[List[int]] = Field(None, description="Only these rows (uids).")
    force: bool = Field(False, description="Also overwrite cells filled in bulk, from a group or by hand.")


class PatternCount(BaseModel):
    pattern: str
    matched: int
    warnings: List[str]


class Applied(BaseModel):
    patterns: List[PatternCount]
    matched: int
    unmatched: int
    unmatched_rows: List[NameRef]
    trailing: Dict[str, int]
    columns_written: List[str]
    protected_cells: int
    warnings: List[str]


class ApplyChanged(BaseModel):
    result: Applied
    draft: Draft


@router.post("/experiments/{e}/draft/patterns/apply", response_model=ApplyChanged)
def apply_patterns(e: str, body: ApplyBody) -> Dict[str, Any]:
    return draft_service.apply_patterns(deps.experiment_root(e), body.patterns, force=body.force, rows=body.rows,
                                        revision=body.revision, person=_person())


# ---------------------------------------------------------------------------
# Name tokens (yours, in the user config, beside nerd's built-in ones)
# ---------------------------------------------------------------------------

class Token(BaseModel):
    token: str
    name: str
    column: Optional[str] = None
    normalize: Optional[str] = None
    scale: Optional[float] = None
    values: Dict[str, str] = Field(default_factory=dict)
    match: Optional[str] = None
    description: str = ""
    source: str = Field(description="builtin or user.")
    replaces_builtin: Optional[bool] = None


class Tokens(BaseModel):
    tokens: List[Token]


class TokenBody(BaseModel):
    column: Optional[str] = None
    normalize: Optional[str] = Field(None, description="int, float or str.")
    values: Dict[str, str] = Field(default_factory=dict, description="Words read -> the value written.")
    scale: Optional[float] = None
    match: Optional[str] = Field(None, description="A regular expression.")
    description: str = ""


class TokenDeleted(BaseModel):
    deleted: str
    builtin_restored: bool


@router.get("/tokens", response_model=Tokens)
def list_tokens() -> Dict[str, Any]:
    return draft_service.list_tokens()


@router.post("/tokens/{name}", response_model=Token)
def save_token(name: str, body: TokenBody) -> Dict[str, Any]:
    return draft_service.save_token(name, column=body.column, normalize=body.normalize, values=body.values,
                                    scale=body.scale, match=body.match, description=body.description)


@router.delete("/tokens/{name}", response_model=TokenDeleted)
def delete_token(name: str) -> Dict[str, Any]:
    return draft_service.delete_token(name)


# ---------------------------------------------------------------------------
# Step 3: details
# ---------------------------------------------------------------------------

class FillBody(BaseModel):
    revision: int
    column: str
    value: Any = ""
    rows: Optional[List[int]] = Field(None, description="Only these rows (uids); default every row.")


class Filled(BaseModel):
    column: str
    written: int


class FillChanged(BaseModel):
    result: Filled
    draft: Draft


class StageBody(BaseModel):
    revision: int
    entity_type: str = Field(description="construct, buffer or sequencing_run.")
    record: Dict[str, Any] = Field(description="The form's fields (GET /entity-fields).")
    nt_rows: Optional[List[Dict[str, Any]]] = Field(
        None, description="A construct's numbering: site, base, base_region (0 5' primer, 1 target, 2 3' primer).")


class UnstageBody(BaseModel):
    revision: int
    entity_type: str
    value: str = Field(description="The name samples use (disp_name, or run_name).")


class NtRowsBody(BaseModel):
    sequence: str
    copy_from: Optional[str] = Field(None, description="Copy numbering and primer-site labels from this construct.")


class NtRows(BaseModel):
    nt_rows: List[Dict[str, Any]]
    source: str = Field(description="case (from the sequence's case), staged, experiment or lab.")


class EntityFields(BaseModel):
    fields: Dict[str, List[Dict[str, Any]]]
    lookup: Dict[str, str] = Field(description="Per entity type, the field the sheet's column holds.")
    columns: Dict[str, str] = Field(description="Per entity type, its sheet column.")


@router.post("/experiments/{e}/draft/stage", response_model=DraftChanged)
def stage(e: str, body: StageBody) -> Dict[str, Any]:
    """Add a new construct, buffer or sequencing run to the draft; the import creates it with the samples."""
    out = draft_service.stage(deps.experiment_root(e), entity_type=body.entity_type, record=body.record,
                              nt_rows=body.nt_rows, revision=body.revision, person=_person())
    return {"result": {"changed": ["staged"]}, "draft": out["draft"]}


@router.post("/experiments/{e}/draft/unstage", response_model=DraftChanged)
def unstage(e: str, body: UnstageBody) -> Dict[str, Any]:
    out = draft_service.unstage(deps.experiment_root(e), entity_type=body.entity_type, value=body.value,
                                revision=body.revision, person=_person())
    return {"result": {"changed": ["staged"]}, "draft": out["draft"]}


@router.post("/experiments/{e}/draft/nt-rows", response_model=NtRows)
def nt_rows(e: str, body: NtRowsBody) -> Dict[str, Any]:
    """A new construct's numbering: from the sequence's case, or copied from another construct (reads only)."""
    return draft_service.nt_rows(deps.experiment_root(e), sequence=body.sequence, copy_from=body.copy_from)


class StageFilesBody(BaseModel):
    revision: int
    paths: List[str] = Field(description="Entry files (.construct, .buffer, .seqrun) or folders of them.")


class StagedFile(BaseModel):
    model_config = ConfigDict(extra="allow")
    file: str
    type: str
    value: Optional[str] = None
    registry: Optional[str] = None


class FileError(BaseModel):
    file: str
    error: str
    hint: Optional[str] = None


class StagedFiles(BaseModel):
    staged: List[StagedFile]
    errors: List[FileError]


class StageFilesChanged(BaseModel):
    result: StagedFiles
    draft: Draft


class KnownConstruct(BaseModel):
    model_config = ConfigDict(extra="allow")
    key: str = Field(description="What /assign takes.")
    id: Optional[str] = None
    disp_name: Optional[str] = None
    name: Optional[str] = None
    family: Optional[str] = None
    version: Optional[str] = None
    sequence: str
    length: int
    sites: Optional[str] = None
    regions: Optional[str] = None
    sources: List[Dict[str, Any]] = Field(description="kind: staged, experiment, lab or other (with experiment, path).")
    ref: str = Field(description="The value samples will name it by.")
    copy_: bool = Field(alias="copy", description="Only another experiment has it: assigning stages a copy.")


class KnownConstructs(BaseModel):
    constructs: List[KnownConstruct]


class KnownEntry(BaseModel):
    """A construct (family, version, sequence, length, sites, regions) or a buffer (ph, composition)."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)
    key: str = Field(description="What /assign takes.")
    type: str
    id: Optional[str] = None
    disp_name: Optional[str] = None
    name: Optional[str] = None
    sources: List[Dict[str, Any]] = Field(description="kind: staged, experiment, lab or other (with experiment, path).")
    ref: str = Field(description="The value samples will name it by.")
    copy_: bool = Field(alias="copy", description="Only another experiment has it: assigning stages a copy.")


class KnownEntries(BaseModel):
    entries: List[KnownEntry]


class AssignBody(BaseModel):
    revision: int
    entity_type: str = Field("construct", description="construct or buffer.")
    value: str = Field(description="The value samples name now.")
    key: str = Field(description="A key from GET .../draft/known/{entity_type}.")


class Assigned(BaseModel):
    model_config = ConfigDict(extra="allow")
    value: str
    ref: str
    rows: int
    staged: bool


class AssignChanged(BaseModel):
    result: Assigned
    draft: Draft


@router.post("/experiments/{e}/draft/stage-files", response_model=StageFilesChanged)
def stage_files(e: str, body: StageFilesBody) -> Dict[str, Any]:
    """Stage the entries of .construct, .buffer and .seqrun files; a file that fails is reported, not staged."""
    return draft_service.stage_files(deps.experiment_root(e), paths=body.paths, revision=body.revision,
                                     person=_person())


@router.get("/experiments/{e}/draft/constructs", response_model=KnownConstructs, response_model_by_alias=True)
def known_constructs(e: str) -> Dict[str, Any]:
    """Every construct samples may be assigned: staged, this experiment's, the lab's, your other experiments'."""
    return draft_service.known_constructs(deps.experiment_root(e))


@router.get("/experiments/{e}/draft/known/{entity_type}", response_model=KnownEntries, response_model_by_alias=True)
def known_entries(e: str, entity_type: str) -> Dict[str, Any]:
    """Every construct or buffer samples may be assigned: staged, this experiment's, the lab's, your other
    experiments'."""
    return draft_service.known_entries(deps.experiment_root(e), entity_type=entity_type)


@router.post("/experiments/{e}/draft/assign", response_model=AssignChanged)
def assign(e: str, body: AssignBody) -> Dict[str, Any]:
    """Point the samples naming ``value`` at a known construct (staging a copy of another experiment's)."""
    return draft_service.assign(deps.experiment_root(e), entity_type=body.entity_type, value=body.value,
                                key=body.key, revision=body.revision, person=_person())


@router.get("/entity-fields", response_model=EntityFields)
def entity_fields() -> Dict[str, Any]:
    return draft_service.entity_fields()


@router.post("/experiments/{e}/draft/fill", response_model=FillChanged)
def fill(e: str, body: FillBody) -> Dict[str, Any]:
    return draft_service.fill(deps.experiment_root(e), column=body.column, value=body.value, rows=body.rows,
                              revision=body.revision, person=_person())


# ---------------------------------------------------------------------------
# Step 4: groups
# ---------------------------------------------------------------------------

class FindBody(BaseModel):
    revision: int
    label_template: Optional[str] = Field(None, description="Default {temperature}_{n}.")
    relabel: bool = Field(False, description="Label every group afresh.")


class OutOfRange(BaseModel):
    uid: int
    tp: int
    ladder: str
    length: int


class GroupsApplied(BaseModel):
    labels_written: int
    times_written: int
    groups_without_ladder: List[str]
    rows_without_timepoint: int
    timepoints_out_of_range: List[OutOfRange]
    out_of_range_count: int


class Found(GroupsApplied):
    groups: int


class FindChanged(BaseModel):
    result: Found
    draft: Draft


@router.post("/experiments/{e}/draft/groups/find", response_model=FindChanged)
def find_groups(e: str, body: FindBody) -> Dict[str, Any]:
    return draft_service.find_groups(deps.experiment_root(e), label_template=body.label_template,
                                     relabel=body.relabel, revision=body.revision, person=_person())


class LadderBody(BaseModel):
    revision: int
    ladder: Optional[str] = Field(None, description="A saved ladder's name.")
    points_s: Optional[List[float]] = Field(None, description="The times, in seconds.")
    text: Optional[str] = Field(None, description="Pasted times (5min, 1h, ... or seconds).")
    name: Optional[str] = Field(None, description="A name for given times (default: the group's label).")


class LadderSet(GroupsApplied):
    ladder: Optional[LadderPoints] = Field(description="null when the ladder was cleared.")


class LadderChanged(BaseModel):
    result: LadderSet
    draft: Draft


@router.post("/experiments/{e}/draft/groups/{label}/ladder", response_model=LadderChanged)
def set_ladder(e: str, label: str, body: LadderBody) -> Dict[str, Any]:
    """Give a group its reaction times; with none of ladder, points_s and text, clear them."""
    return draft_service.set_ladder(deps.experiment_root(e), label, revision=body.revision, person=_person(),
                                    ladder=body.ladder, points=body.points_s, text=body.text, name=body.name)


# ---------------------------------------------------------------------------
# Saved time ladders (the lab registry when you have a lab, else your user config)
# ---------------------------------------------------------------------------

class SavedLadder(BaseModel):
    name: str
    points_s: List[float]
    source: str = Field(description="lab or user.")
    path: Optional[str] = None
    added_by: Optional[str] = None
    added_at: Optional[str] = None


class Ladders(BaseModel):
    ladders: List[SavedLadder]
    saves_to: str = Field(description="Where a new ladder goes: lab or user.")
    lab: Optional[str] = None
    warning: Optional[str] = None


class SaveLadderBody(BaseModel):
    name: str
    points_s: Optional[List[float]] = None
    text: Optional[str] = None


class LadderSaved(BaseModel):
    ladder: SavedLadder
    saved_to: str = Field(description="lab or user.")
    status: str = Field(description="added, unchanged or replaced.")


@router.get("/ladders", response_model=Ladders)
def list_ladders() -> Dict[str, Any]:
    return draft_service.list_ladders()


@router.post("/ladders", response_model=LadderSaved)
def save_ladder(body: SaveLadderBody) -> Dict[str, Any]:
    return draft_service.save_ladder(body.name, points=body.points_s, text=body.text, person=_person())


# ---------------------------------------------------------------------------
# Step 5: check, import, write the config files
# ---------------------------------------------------------------------------

class CheckStep(BaseModel):
    step: str = Field(description="source, names, details or groups.")
    ok: bool
    message: str


class SheetIssue(BaseModel):
    model_config = ConfigDict(extra="allow")

    severity: str
    code: str
    message: str
    step: str
    row_uid: Optional[int] = None
    column: Optional[str] = None
    value: Optional[str] = None


class Checklist(BaseModel):
    revision: int
    ok: bool
    checks: List[CheckStep]
    errors: List[SheetIssue]
    warnings: List[SheetIssue]
    summary: Dict[str, Any]


@router.post("/experiments/{e}/draft/check", response_model=Checklist)
def check(e: str) -> Dict[str, Any]:
    return draft_service.check(deps.experiment_root(e))


class ImportBody(BaseModel):
    revision: int
    dry_run: bool = Field(False, description="Plan the import and write nothing.")


class ImportIssue(BaseModel):
    model_config = ConfigDict(extra="allow")

    source: str = Field(description="draft (the sheet) or import (the create task).")
    severity: Optional[str] = None
    code: Optional[str] = None
    rows: List[Any] = Field(default_factory=list)
    column: Optional[str] = None
    section: Optional[str] = None
    line: str
    hint: Optional[str] = None


class Imported(BaseModel):
    ok: bool
    status: str = Field(description="completed, completed_with_warnings, cached, invalid, failed or dry_run.")
    task_id: Optional[str] = None
    counts: Dict[str, int] = Field(description="Rows added, by table.")
    errors: List[ImportIssue]
    warnings: List[ImportIssue]
    draft: Draft


@router.post("/experiments/{e}/draft/import", response_model=Imported)
def import_samples(e: str, body: ImportBody) -> Dict[str, Any]:
    """Import the draft, all or nothing: the counts, or the errors (and nothing written)."""
    return draft_service.import_samples(deps.experiment_root(e), revision=body.revision, person=_person(),
                                        dry_run=body.dry_run)


class WriteConfigBody(BaseModel):
    revision: int
    csv: bool = Field(False, description="Write the constructs, buffers and runs as CSV sheets, not YAML.")
    ignore_errors: bool = Field(False, description="Write even while the sheet has errors.")


class Written(BaseModel):
    revision: int
    paths: List[str]
    configs: List[str] = Field(description="The configs to import, in order.")
    commands: List[str]
    mode: str
    sample_count: int
    entity_counts: Dict[str, int]


@router.post("/experiments/{e}/draft/write-config", response_model=Written)
def write_config(e: str, body: WriteConfigBody) -> Dict[str, Any]:
    return draft_service.write_config(deps.experiment_root(e), csv=body.csv, ignore_errors=body.ignore_errors,
                                      revision=body.revision, person=_person())
