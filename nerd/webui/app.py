"""FastAPI layer for the nerd create, edit, view and analyze workspaces.

Deliberately thin: every endpoint translates HTTP to a call into
nerd.services.draft (the create workspace's sample draft, which the web API
and the terminal wizard share) or nerd.read (the browse and analyze
workspaces) and back.

Every mutating endpoint returns the *whole* new state (rows, entity
resolution, validation summary) so the frontend never has to stitch
together partial updates or re-query to find out what changed.

Only the create workspace writes, and only through the create task: the
edit workspace browses the experiment's inputs read-only, because correcting
inputs in place is not designed for the 0.3 stores yet.

Launch inside an experiment with ``nerd webui create``, ``edit``, ``view`` or
``analyze``; each command also accepts ``--experiment``.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from nerd.errors import ConflictError, NerdUserError, NotFoundError, NotOwnerError
from nerd.services import draft as draft_service
from nerd.sheetbuilder import export as export_mod
from nerd.sheetbuilder import fillers
from nerd.sheetbuilder.catalog import ENTITY_FIELDS, LOOKUP_FIELDS
from nerd.sheetbuilder.groups import (
    GROUP_KEY_COLUMNS, ReactionGroup, parse_ladder_text,
)
from nerd.sheetbuilder.model import ENTITY_COLUMNS, SAMPLE_COLUMNS, MANUAL
from nerd.sheetbuilder.session import Session
from nerd.fastq_sources import LOCAL, SRA, remote_profiles
from nerd.read import open_project_reader
from nerd.webui import analysis
from nerd.webui.structure import StructurePredictionError, predict_mfe_structure

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="nerd web UI")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

session = Session()
#: String IDs handed to the page as small integers (see nerd.webui.analysis).
handles = analysis.Handles()
_server: Optional[Any] = None
WEBUI_MODES = {"create", "edit", "view", "analyze"}
_mode = "create"


# ---------------------------------------------------------------- helpers

def _require_session() -> Session:
    if not session.connected:
        raise HTTPException(400, "Connect to an experiment folder first.")
    return session


def _http(exc: NerdUserError) -> HTTPException:
    """A service's user error as this page shows it: the message (and hint) in ``detail``."""
    from nerd.store.errors import LeaseError

    if isinstance(exc, NotOwnerError):
        status = 403
    elif isinstance(exc, NotFoundError):
        status = 404
    elif isinstance(exc, (ConflictError, LeaseError)):
        status = 409
    else:
        status = 400
    detail = str(exc)
    if exc.hint:
        detail += " " + exc.hint
    return HTTPException(status, detail)


@contextmanager
def _service() -> Iterator[None]:
    """Run a draft service call; its user errors become HTTP errors."""
    try:
        yield
    except NerdUserError as exc:
        raise _http(exc) from exc


def set_server(server: Optional[Any]) -> None:
    """Register the running uvicorn server so the local UI can stop it."""
    global _server
    _server = server


def set_mode(mode: str) -> None:
    """Select the workspace exposed by this server process."""
    global _mode
    if mode not in WEBUI_MODES:
        raise ValueError("Unknown Web UI mode %r." % mode)
    _mode = mode


def _require_mode(expected: str) -> None:
    if _mode != expected:
        raise HTTPException(403, "This operation is only available in Web UI %s mode." % expected)


def _request_server_shutdown() -> None:
    if _server is not None:
        _server.should_exit = True


def _state(save: bool = True) -> Dict[str, Any]:
    """The single payload every mutation returns."""
    if save and session.connected:
        try:
            session.save_draft()
        except NerdUserError as exc:
            # Not the owner, or the draft changed elsewhere (the terminal
            # wizard, another window): drop this change and show the file's.
            session.open(session.project_config)
            raise _http(exc) from exc

    resolution: Dict[str, Dict[str, str]] = {}
    for column, entity_type in ENTITY_COLUMNS.items():
        values = session.sheet.distinct(column)
        if values:
            resolution[column] = session.catalog.resolve_many(entity_type, values)

    report = session.validation()

    return {
        "mode": _mode,
        "connected": session.connected,
        "experiment_dir": str(session.project_dir) if session.project_dir else None,
        "experiment_name": session.project_config.name if session.project_config else None,
        "experiment_file": str(session.project_config.source_path) if session.project_config else None,
        "inputs_store": str(session.inputs_store) if session.inputs_store else None,
        "output_dir": str(session.output_dir) if session.output_dir else None,
        "label": session.label,
        "revision": session.revision,
        "pattern": session.pattern,
        "patterns": list(session.patterns),
        "fq_dir": session.fq_dir,
        "fq_source": session.fq_source,
        "fq_source_choices": [
            {"value": LOCAL, "label": "Local — this computer"},
            *remote_profiles(session.project_config.executors if session.project_config else {}),
            {"value": SRA, "label": "SRA — coming soon", "disabled": True},
        ],
        "columns": SAMPLE_COLUMNS,
        "entity_columns": ENTITY_COLUMNS,
        "rows": [row.to_dict() for row in session.sheet.rows],
        "resolution": resolution,
        "validation": report,
        "staged": session.catalog.staged,
        "db_entity_counts": {k: len(v) for k, v in session.catalog.db.items()},
        "groups": session.groups.summary(session.sheet) if session.sheet.rows else [],
        "ladders": [l.to_dict() for l in session.groups.ladders.values()],
        "group_key_columns": list(GROUP_KEY_COLUMNS),
        "label_template": session.groups.label_template,
    }


@app.middleware("http")
async def enforce_workspace_mode(request: Request, call_next):
    """Only the create workspace writes; edit, view and analyze are read-only."""
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        always_allowed = {"/api/session/connect", "/api/shutdown"}
        path = request.url.path
        if path not in always_allowed and _mode != "create":
            detail = "Web UI %s mode is read-only." % _mode
            if _mode == "edit":
                detail += " Editing inputs returns in a later release; fix the sheet and import it again."
            return JSONResponse({"detail": detail}, status_code=403)
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        # The WebUI is a local development-style app. Never let a browser keep
        # an old HTML/JS bundle across server restarts and source updates.
        response.headers["Cache-Control"] = "no-store"
    return response


# ---------------------------------------------------------------- pages

@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


# ---------------------------------------------------------------- session

class ConnectRequest(BaseModel):
    experiment_dir: str
    label: str = "sample_import"


@app.post("/api/session/connect")
def connect(req: ConnectRequest) -> Dict[str, Any]:
    try:
        info = session.connect(req.experiment_dir, req.label, read_only=_mode != "create")
    except Exception as exc:
        raise HTTPException(400, "Could not open the experiment: %s" % exc)
    return {**info, "state": _state(save=False)}


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    return _state(save=False)


# ---------------------------------------------------------------- analysis

@contextmanager
def _reader() -> Iterator[Any]:
    """An experiment reader for one request: it sees results written since the last one."""
    active = _require_session()
    try:
        conn = open_project_reader(active.project_dir)
    except Exception as exc:
        raise HTTPException(400, "Could not read the experiment: %s" % exc) from exc
    try:
        yield conn
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        conn.close()


@app.get("/api/analyze/catalog")
def get_analysis_catalog() -> Dict[str, Any]:
    with _reader() as conn:
        return analysis.analysis_catalog(conn, handles)


@app.get("/api/analyze/structures/{construct_id}/mfe")
def get_mfe_structure(construct_id: int) -> Dict[str, Any]:
    with _reader() as conn:
        row = analysis.construct_of(conn, handles.ident("construct", construct_id))
    if row is None:
        raise HTTPException(404, "Construct not found.")
    try:
        prediction = predict_mfe_structure(row["sequence"] or "")
    except StructurePredictionError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"construct_id": construct_id, "disp_name": row["disp_name"], **prediction}


@app.get("/api/analyze/modification-rates")
def get_modification_rates(
    run_id: List[int] = Query(...),
    valtype: str = Query(...),
) -> Dict[str, Any]:
    with _reader() as conn:
        return analysis.modification_rates(conn, handles, run_id, valtype)


@app.get("/api/analyze/kinetic-rates")
def get_kinetic_rates(
    rg_id: List[int] = Query(...),
    valtype: str = Query(...),
) -> Dict[str, Any]:
    with _reader() as conn:
        return analysis.kinetic_rates(conn, handles, rg_id, valtype)


@app.get("/api/analyze/timecourse-options")
def get_timecourse_options(rg_id: int = Query(...)) -> Dict[str, Any]:
    with _reader() as conn:
        return analysis.timecourse_options(conn, handles, rg_id)


@app.get("/api/analyze/timecourse")
def get_timecourse_data(
    rg_id: int = Query(...),
    nt_id: List[int] = Query(...),
    valtype: str = Query(...),
    include_fits: bool = Query(True),
) -> Dict[str, Any]:
    with _reader() as conn:
        return analysis.timecourse_data(conn, handles, rg_id, nt_id, valtype, include_fits=include_fits)


# ---------------------------------------------------------------- tokens

@app.get("/api/tokens")
def list_tokens() -> Dict[str, Any]:
    """nerd's built-in tokens and yours (the user config's [tokens])."""
    with _service():
        tokens = draft_service.list_tokens()["tokens"]
    return {
        item["name"]: {
            "name": item["name"], "maps_to": item["column"],
            "normalize": item["normalize"], "description": item["description"],
            "value_map": item["values"], "match": item["match"], "source": item["source"],
        }
        for item in tokens
    }


class TokenUpsert(BaseModel):
    name: str
    match: Optional[str] = None
    maps_to: Optional[str] = None
    normalize: Optional[str] = None
    value_map: Dict[str, str] = {}
    description: str = ""


@app.post("/api/tokens")
def upsert_token(req: TokenUpsert) -> Dict[str, Any]:
    """Save one of your tokens (in your user config; nerd's own tokens are never rewritten)."""
    with _service():
        draft_service.save_token(req.name, column=req.maps_to, normalize=req.normalize,
                                 values=req.value_map, match=req.match, description=req.description)
    return {"ok": True}


@app.delete("/api/tokens/{name}")
def delete_token(name: str) -> Dict[str, Any]:
    with _service():
        draft_service.delete_token(name)
    return {"ok": True}


# ---------------------------------------------------------------- ingest

class FastqIngest(BaseModel):
    fq_dir: str
    fq_source: str = LOCAL
    listing: Optional[str] = None   # pasted `ls` output
    scan_local: bool = False        # or scan fq_dir on this machine
    scan_source: bool = False       # list through the selected local/remote source
    replace: bool = True


@app.post("/api/ingest/fastq")
def ingest_fastq(req: FastqIngest) -> Dict[str, Any]:
    """List the FASTQ folder (here, or on a cluster over SSH), or read a pasted listing."""
    _require_session()
    source = LOCAL if req.scan_local else req.fq_source
    listing = None if (req.scan_local or req.scan_source) else (req.listing or "")
    with _service():
        listed = session.list_fastqs(source=source, dir=req.fq_dir, listing=listing, replace=req.replace)
    result = dict(listed, total_files=listed["files"])
    return {"result": result, "state": _state()}


class NamesIngest(BaseModel):
    names: str
    replace: bool = True


@app.post("/api/ingest/names")
def ingest_names(req: NamesIngest) -> Dict[str, Any]:
    """Fallback path: plain sample names, no fastq files to pair."""
    _require_session()
    with _service():
        listed = session.list_fastqs(names=req.names or "", replace=req.replace)
    return {"result": {"added": listed["added"]}, "state": _state()}


# ---------------------------------------------------------------- fills

class PatternPreview(BaseModel):
    pattern: str
    limit: int = 6


@app.post("/api/pattern/preview")
def preview_pattern(req: PatternPreview) -> Dict[str, Any]:
    _require_session()
    with _service():
        preview = session.preview_patterns([req.pattern], limit=max(1, req.limit))
    info = preview["patterns"][0]
    if info["error"]:
        raise HTTPException(400, info["error"])
    rows = [{"sample_name": item["sample_name"], "matched": item["pattern"] is not None,
             "values": item["values"], "raw": item["raw"], "trailing": item["trailing"]}
            for item in preview["rows"]]
    return {"rows": rows, "warnings": info["warnings"], "matched": preview["matched"],
            "total": preview["total"]}


class PatternApply(BaseModel):
    pattern: str
    uids: Optional[List[int]] = None
    force: bool = False


@app.post("/api/fill/pattern")
def fill_pattern(req: PatternApply) -> Dict[str, Any]:
    _require_session()
    with _service():
        result = session.apply_patterns([req.pattern], force=req.force, rows=req.uids)
    return {"result": result, "state": _state()}


class BatchApply(BaseModel):
    column: str
    value: Any = ""
    uids: Optional[List[int]] = None


@app.post("/api/fill/batch")
def fill_batch(req: BatchApply) -> Dict[str, Any]:
    _require_session()
    with _service():
        result = session.fill(req.column, req.value, rows=req.uids)
    return {"result": result, "state": _state()}


# ---------------------------------------------------------------- rows

class CellEdit(BaseModel):
    uid: int
    column: str
    value: Any = ""


@app.post("/api/rows/cell")
def edit_cell(req: CellEdit) -> Dict[str, Any]:
    _require_session()
    row = session.sheet.by_uid(req.uid)
    if row is None:
        raise HTTPException(404, "No row %s." % req.uid)
    if req.column not in SAMPLE_COLUMNS:
        raise HTTPException(400, "Unknown column %r." % req.column)
    row.set(req.column, req.value, MANUAL, force=True)
    return {"state": _state()}


class CellEdits(BaseModel):
    edits: List[CellEdit]


@app.post("/api/rows/cells")
def edit_cells(req: CellEdits) -> Dict[str, Any]:
    """Apply a clipboard-sized group of create-table edits in one render."""
    _require_session()
    resolved = []
    for edit in req.edits:
        row = session.sheet.by_uid(edit.uid)
        if row is None:
            raise HTTPException(404, "No row %s." % edit.uid)
        if edit.column not in SAMPLE_COLUMNS:
            raise HTTPException(400, "Unknown column %r." % edit.column)
        resolved.append((row, edit))
    for row, edit in resolved:
        row.set(edit.column, edit.value, MANUAL, force=True)
    return {"edited": len(resolved), "state": _state()}


class AutofillDown(BaseModel):
    columns: List[str]
    source_uids: List[int]


@app.post("/api/rows/autofill-down")
def autofill_rows_down(req: AutofillDown) -> Dict[str, Any]:
    _require_session()
    try:
        result = fillers.autofill_down(session.sheet, req.columns, req.source_uids)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"result": result, "state": _state()}


class RowAdd(BaseModel):
    count: int = 1


@app.post("/api/rows/add")
def add_rows(req: RowAdd) -> Dict[str, Any]:
    _require_session()
    for _ in range(max(1, req.count)):
        session.sheet.add_row()
    return {"state": _state()}


class RowDelete(BaseModel):
    uids: List[int]


@app.post("/api/rows/delete")
def delete_rows(req: RowDelete) -> Dict[str, Any]:
    _require_session()
    removed = session.sheet.delete(req.uids)
    return {"result": {"removed": removed}, "state": _state()}


# ---------------------------------------------------------------- entities

@app.get("/api/entities/schema")
def entity_schema() -> Dict[str, Any]:
    return {"fields": ENTITY_FIELDS, "lookup_fields": LOOKUP_FIELDS}


@app.get("/api/entities")
def list_entities() -> Dict[str, Any]:
    return {"db": session.catalog.db, "staged": session.catalog.staged}


@app.get("/api/database/entities")
def database_entities() -> Dict[str, Any]:
    """The experiment's inputs, for the read-only view and edit workspaces."""
    with _reader() as conn:
        return {"mode": _mode, **analysis.browse_entities(conn)}


class EntityCreate(BaseModel):
    entity_type: str
    record: Dict[str, Any]
    nt_rows: Optional[List[Dict[str, Any]]] = None


@app.post("/api/entities")
def create_entity(req: EntityCreate) -> Dict[str, Any]:
    _require_session()
    with _service():
        session.stage(req.entity_type, req.record, nt_rows=req.nt_rows)
    return {"state": _state()}


class EntityDelete(BaseModel):
    entity_type: str
    value: str


@app.post("/api/entities/delete")
def delete_entity(req: EntityDelete) -> Dict[str, Any]:
    _require_session()
    if not session.catalog.unstage(req.entity_type, req.value):
        raise HTTPException(404, "No staged %s named %r." % (req.entity_type, req.value))
    return {"state": _state()}


def _stored_nt_rows(construct_id: Any) -> List[Dict[str, Any]]:
    with _reader() as conn:
        return [dict(row) for row in conn.execute(
            "SELECT site, base, base_region FROM nucleotides WHERE construct_id = ? ORDER BY site",
            (str(construct_id),))]


@app.get("/api/constructs/nt_rows")
def nt_rows(
    construct_id: Optional[str] = None,
    disp_name: Optional[str] = None,
    sequence: Optional[str] = None,
) -> Dict[str, Any]:
    """Seed the numbering grid: default 1-based, or copy an existing construct's."""
    if sequence and not disp_name and construct_id is None:
        try:
            rows = export_mod.default_nt_rows(sequence)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"nt_rows": rows, "source": "case-detected"}
    if construct_id is not None:
        rows = _stored_nt_rows(construct_id)
        if rows:
            template_rows = rows
            if sequence:
                try:
                    template_rows = export_mod.copy_nt_row_annotations(sequence, template_rows)
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
            return {"nt_rows": template_rows, "source": "database"}
        raise HTTPException(404, "No numbering found for construct id %s." % construct_id)
    if not disp_name:
        raise HTTPException(400, "Pass construct_id=, sequence=, or disp_name=.")

    staged = next(
        (c for c in session.catalog.staged.get("construct", [])
         if str(c.get("disp_name", "")).lower() == disp_name.lower()), None
    )
    if staged and staged.get("nt_rows"):
        template_rows = staged["nt_rows"]
        if sequence:
            try:
                template_rows = export_mod.copy_nt_row_annotations(sequence, template_rows)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        return {"nt_rows": template_rows, "source": "staged"}

    resolved = session.catalog.resolve("construct", disp_name)
    if resolved.status == "db" and resolved.entity_id:
        rows = _stored_nt_rows(resolved.entity_id)
        if rows:
            template_rows = rows
            if sequence:
                try:
                    template_rows = export_mod.copy_nt_row_annotations(sequence, template_rows)
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
            return {"nt_rows": template_rows, "source": "database"}
    raise HTTPException(404, "No numbering found for %r." % disp_name)


# ---------------------------------------------------------------- generate

class GenerateRequest(BaseModel):
    mode: str = export_mod.HYBRID
    ignore_errors: bool = False


@app.post("/api/generate")
def generate(req: GenerateRequest) -> Dict[str, Any]:
    """Write the YAML and CSV files `nerd create samples` imports (refused while the sheet has errors)."""
    active = _require_session()
    with _service():
        written = active.write_config(csv=req.mode == export_mod.CSV_ONLY, ignore_errors=req.ignore_errors)
    result = dict(active.last_export or {}, paths=written["paths"])
    return {"result": result, "validation": active.validation(), "state": _state(save=False)}


def _import_outcome(result: Dict[str, Any]) -> Dict[str, Any]:
    """The import's result (nerd.services.draft.import_samples) as the page lists it."""
    issues = [{"severity": item.get("severity"), "line": item.get("line"), "hint": item.get("hint")}
              for item in list(result["errors"]) + list(result["warnings"])]
    error = None
    if not result["ok"] and result["status"] == "invalid":
        error = "Nothing was imported: fix these and import again."
    return {"config": "the sample draft", "status": result["status"], "task_id": result["task_id"],
            "counts": result["counts"], "issues": issues, "error": error}


@app.post("/api/import")
def import_generated() -> Dict[str, Any]:
    """Import the sample draft, as `nerd create samples` would: all or nothing.

    Constructs, buffers and sequencing runs staged here are imported with the
    samples in one create task, so a problem anywhere imports nothing.
    """
    _require_mode("create")
    active = _require_session()
    with _service():
        result = active.import_samples()
    outcome = _import_outcome(result)
    return {"ok": result["ok"], "outcomes": [outcome], "state": _state(save=result["ok"])}


@app.post("/api/shutdown")
def shutdown_server(background_tasks: BackgroundTasks) -> Dict[str, bool]:
    """Return the response, then stop the local helper and restore the CLI prompt."""
    if _server is None:
        raise HTTPException(503, "The sample-input server cannot be stopped from this session.")
    background_tasks.add_task(_request_server_shutdown)
    return {"ok": True}


# ---------------------------------------------------------------- reaction groups

class GroupDerive(BaseModel):
    label_template: Optional[str] = None
    relabel_all: bool = False


@app.post("/api/groups/derive")
def derive_groups(req: GroupDerive) -> Dict[str, Any]:
    """(Re)build the group list from the sheet's buffer/replicate/temperature/
    construct columns, then write labels and any ladder-derived times."""
    active = _require_session()
    with _service():
        result = active.find_groups(label_template=req.label_template, relabel=req.relabel_all)
    return {"result": result, "state": _state()}


class GroupUpdate(BaseModel):
    key_id: str
    label: Optional[str] = None
    ladder_id: Optional[str] = None
    clear_ladder: bool = False


@app.post("/api/groups/update")
def update_group(req: GroupUpdate) -> Dict[str, Any]:
    active = _require_session()
    group = next((g for g in active.groups.groups if g.key_id == req.key_id), None)
    if group is None:
        raise HTTPException(404, "No group %r." % req.key_id)
    if req.label is not None:
        group.label = req.label.strip()
    if req.clear_ladder:
        group.ladder_id = None
    elif req.ladder_id is not None:
        if req.ladder_id not in active.groups.ladders:
            raise HTTPException(404, "No ladder %r." % req.ladder_id)
        group.ladder_id = req.ladder_id
    active.groups.apply(active.sheet)
    return {"state": _state()}


class GroupSplit(BaseModel):
    key_id: str
    uids: List[int]
    label: Optional[str] = None


@app.post("/api/groups/split")
def split_group(req: GroupSplit) -> Dict[str, Any]:
    """Move selected rows into their own group.

    Needed because the same buffer/replicate/temperature/construct can be run
    as more than one timecourse -- 9 such tuples exist in the demo sheet, one
    of them covering four separate groups.
    """
    active = _require_session()
    source = next((g for g in active.groups.groups if g.key_id == req.key_id), None)
    if source is None:
        raise HTTPException(404, "No group %r." % req.key_id)
    if not req.uids:
        raise HTTPException(400, "Select the rows to split out first.")

    suffix = 2
    existing = {g.key_id for g in active.groups.groups}
    while "|".join(source.key[:-1] + (source.key[-1] + " #%d" % suffix,)) in existing:
        suffix += 1
    new_key = source.key[:-1] + (source.key[-1] + " #%d" % suffix,)

    clone = ReactionGroup(key=new_key, label=(req.label or "").strip(),
                          ladder_id=source.ladder_id, pinned_uids=list(req.uids))
    active.groups.groups.append(clone)
    # Rows pinned elsewhere must not stay pinned to the source.
    source.pinned_uids = [u for u in source.pinned_uids if u not in set(req.uids)]
    active.groups._autolabel()
    active.groups.apply(active.sheet)
    return {"result": {"new_key_id": clone.key_id, "moved": len(req.uids)}, "state": _state()}


@app.post("/api/groups/merge")
def merge_group(req: GroupSplit) -> Dict[str, Any]:
    """Undo a split: drop a pinned group so its rows fall back to their key."""
    active = _require_session()
    before = len(active.groups.groups)
    active.groups.groups = [
        g for g in active.groups.groups
        if not (g.key_id == req.key_id and g.pinned_uids)
    ]
    if len(active.groups.groups) == before:
        raise HTTPException(404, "No split group %r to merge back." % req.key_id)
    active.groups.derive(active.sheet)
    active.groups.apply(active.sheet)
    return {"state": _state()}


class LadderUpsert(BaseModel):
    ladder_id: Optional[str] = None
    name: str = ""
    points: Optional[List[float]] = None
    text: Optional[str] = None       # pasted: commas/tabs/newlines, unit suffixes ok
    assign_to: Optional[List[str]] = None


@app.post("/api/ladders")
def upsert_ladder(req: LadderUpsert) -> Dict[str, Any]:
    active = _require_session()
    points = list(req.points) if req.points else parse_ladder_text(req.text or "")
    if not points:
        raise HTTPException(
            400,
            "No times found. Enter them separated by commas, tabs or newlines "
            "-- bare numbers are seconds, or add a unit like 5min or 1h.",
        )

    if req.ladder_id:
        ladder = active.groups.ladders.get(req.ladder_id)
        if ladder is None:
            raise HTTPException(404, "No ladder %r." % req.ladder_id)
        ladder.points = points
        if req.name:
            ladder.name = req.name
    else:
        ladder = active.groups.new_ladder(req.name or "ladder", points)

    for key_id in req.assign_to or []:
        group = next((g for g in active.groups.groups if g.key_id == key_id), None)
        if group is not None:
            group.ladder_id = ladder.id

    applied = active.groups.apply(active.sheet)
    return {"result": {"ladder": ladder.to_dict(), **applied}, "state": _state()}


@app.delete("/api/ladders/{ladder_id}")
def delete_ladder(ladder_id: str) -> Dict[str, Any]:
    active = _require_session()
    if not active.groups.delete_ladder(ladder_id):
        raise HTTPException(404, "No ladder %r." % ladder_id)
    return {"state": _state()}


class LadderGrid(BaseModel):
    """Bulk entry: one pasted row per group, tab/comma separated times."""
    text: str
    key_ids: List[str]


@app.post("/api/ladders/grid")
def ladder_grid(req: LadderGrid) -> Dict[str, Any]:
    active = _require_session()
    lines = [l for l in (req.text or "").splitlines() if l.strip()]
    if not lines:
        raise HTTPException(400, "Nothing to paste.")
    if len(lines) != len(req.key_ids):
        raise HTTPException(
            400,
            "Got %d line(s) for %d group(s). Paste one line of times per group, "
            "in the order shown." % (len(lines), len(req.key_ids)),
        )

    created = reused = 0
    for key_id, line in zip(req.key_ids, lines):
        points = parse_ladder_text(line)
        if not points:
            continue
        group = next((g for g in active.groups.groups if g.key_id == key_id), None)
        if group is None:
            continue
        existing = active.groups.ladder_matching(points)
        if existing is not None:
            group.ladder_id = existing.id
            reused += 1
        else:
            ladder = active.groups.new_ladder(group.label or key_id, points)
            group.ladder_id = ladder.id
            created += 1

    applied = active.groups.apply(active.sheet)
    return {"result": {"ladders_created": created, "ladders_reused": reused, **applied},
            "state": _state()}
