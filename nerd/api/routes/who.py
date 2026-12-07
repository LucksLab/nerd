"""Who and where (§4, owned by B3c).

* ``GET /me``
* ``GET /experiments``
* ``POST /experiments``: a new experiment (``nerd experiment new``)
* ``POST /folders/choose`` and ``POST /folders/find``: the native folder
  picker, and a dropped folder found by name (the browser gives no path)
* ``GET /experiments/{e}``: the header (name, title, kind, owner, role, counts)
* ``GET /experiments/{e}/inputs``
* ``GET /lab/registry``: the joined lab's registry
* ``GET /settings``: settings with their levels, for the Settings page
* ``GET /specs/{step}``
* ``POST /executors/{name}/check`` (S9)

Each route calls one function of :mod:`nerd.services.who`; the models
below are the response shapes (the fixtures' field names, plus what §4
adds).
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict, Field

from nerd.api import deps

router = APIRouter(tags=["who"])


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Person(BaseModel):
    id: str = Field(description="The person's registry ID, ppl_<netid>.")
    netid: str
    name: Optional[str] = None


class Lab(BaseModel):
    name: str
    path: str


class Me(BaseModel):
    person: Person
    lab: Optional[Lab] = Field(None, description="The joined lab, or null.")
    lab_warning: Optional[str] = Field(None, description="Why the joined lab could not be read (not synced yet?).")
    people: List[Person] = Field(default_factory=list, description="The lab registry's people.")
    setup_needed: bool = Field(description="True until `nerd setup` has set a NetID.")
    now: str = Field(description="The server's clock (ISO 8601, UTC).")
    version: Optional[str] = Field(None, description="The nerd version serving the web app.")


class Counts(BaseModel):
    samples: Optional[int] = None
    reaction_groups: Optional[int] = None
    nmr_reactions: Optional[int] = None
    sequencing_runs: Optional[int] = None
    results: Optional[int] = Field(None, description="Results made (pending and running ones not counted).")


Kind = Literal["probing", "nmr", "both"]
Role = Literal["owner", "collaborator"]


class ExperimentItem(BaseModel):
    id: Optional[str] = Field(description="The experiment's exp_ ID ({e} in paths).")
    name: str
    title: Optional[str] = Field(None, description="Experiments have no title yet: null.")
    kind: Kind
    owner: Optional[str] = Field(description="ppl_ ID of the owner.")
    role: Optional[Role] = Field(None, description="Your role: owner or collaborator.")
    path: str
    last_activity: Optional[str] = None
    counts: Counts
    running_tasks: int = 0
    picked_not_saved: int = 0
    loaded: bool = Field(description="False when the folder cannot be read here (see problem).")
    problem: Optional[str] = None
    opened_at: Optional[str] = None


class Experiments(BaseModel):
    experiments: List[ExperimentItem]


class NewExperiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(description="The folder to create (or, with existing, to add .nerd/ to); ~ is expanded.")
    name: Optional[str] = Field(None, description="The experiment's name; default the folder's name.")
    existing: bool = Field(False, description="Allow a folder that already has files (nerd experiment new --existing).")


class Folder(BaseModel):
    path: str
    exists: bool
    empty: bool = Field(description="True when the folder exists and holds nothing (but .DS_Store).")
    experiment: bool = Field(description="True when the folder is already an experiment.")


class ChosenFolder(BaseModel):
    folder: Optional[Folder] = Field(None, description="Null when the person cancelled the picker.")


class FindFolder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="A folder's name, as a drop gives it.")


class FoundFolders(BaseModel):
    folders: List[Folder] = Field(description="Folders of that name under your home folder, most recently used first.")


class ExperimentHeader(ExperimentItem):
    role: Role
    default_executor: Optional[str] = None
    executors: List[str] = Field(default_factory=list)
    output_dir: str


class SequencingRun(BaseModel):
    id: str
    name: str
    date: str
    sequencer: str
    run_manager: str
    added_by: Optional[str] = None


class ReactionGroup(BaseModel):
    id: str
    label: str
    varies: str
    fixed: Dict[str, Any] = Field(description="The conditions every member shares (construct, buffer, probe: IDs).")
    sample_ids: List[str]


class Amount(BaseModel):
    additive: str = Field(description="add_ ID.")
    concentration: float
    unit: str


class Sample(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    name: str
    reaction_group: Optional[str] = Field(None, description="The first reaction group holding the sample.")
    reaction_groups: List[str]
    construct_id: str = Field(alias="construct", description="con_ ID.")
    buffer: str
    additives: List[Amount]
    temperature_c: float
    probe: str
    probe_concentration_m: float
    reaction_time_s: float
    treated: bool
    replicate: int
    rt_protocol: str
    sequencing_run: str
    r1: str
    r2: str
    fq_dir: str
    fq_source: str
    done_by: str


class DerivedSample(BaseModel):
    id: str
    name: str
    sample: str = Field(description="smp_ ID of the sample it is made from.")
    kind: str
    tool: str


class NmrReaction(BaseModel):
    id: str
    label: str = Field(description="The kinetic data folder's name.")
    reaction_type: str
    temperature_c: float
    replicate: int
    substrate: str
    substrate_concentration_m: float
    probe: str
    probe_concentration_m: float
    probe_solvent: str
    buffer: str
    additives: List[Amount]
    nmr_machine: str
    num_scans: int
    time_per_read_min: float
    total_kinetic_reads: int
    total_kinetic_time_s: float


class Nucleotide(BaseModel):
    site: int
    base: str
    region: str


class Construct(BaseModel):
    id: str
    name: str
    disp_name: str
    family: Optional[str] = None
    version: Optional[str] = None
    sequence: str
    length_nt: int
    nucleotides: List[Nucleotide]
    added_by: Optional[str] = None


class Component(BaseModel):
    name: str
    concentration: Optional[float] = None
    unit: Optional[str] = None


class Buffer(BaseModel):
    id: str
    name: str
    disp_name: str
    pH: float
    components: List[Component]
    composition_text: str
    added_by: Optional[str] = None


class Additive(BaseModel):
    id: str
    name: str
    kind: str
    default_unit: Optional[str] = None
    added_by: Optional[str] = None


class Probe(BaseModel):
    id: str
    name: str
    disp_name: Optional[str] = None
    solvent: Optional[str] = None


class Registry(BaseModel):
    constructs: List[Construct]
    buffers: List[Buffer]
    additives: List[Additive]
    probes: List[Probe]
    people: List[Person]


class LabRegistry(Registry):
    sequencing_runs: List[SequencingRun] = Field(default_factory=list, description="The lab's sequencing runs.")


class Inputs(BaseModel):
    experiment: Optional[str]
    owner: Optional[str]
    sequencing_runs: List[SequencingRun]
    reaction_groups: List[ReactionGroup]
    samples: List[Sample]
    derived_samples: List[DerivedSample]
    nmr_reactions: List[NmrReaction]
    registry: Registry = Field(description="The registry entries the inputs reference, as in lab.json.")


class SettingRow(BaseModel):
    key: str = Field(description="The dotted key, as in `nerd defaults show` (an executor's field name).")
    value: Any = Field(None, description="The value a run gets.")
    source: str = Field(description="The level that set it: nerd, lab, experiment, user or env.")
    origin: str = Field("", description="The file that set it (empty for nerd's default).")
    overrides: str = Field("", description="The lower level's value it replaces, e.g. `lab: 4`, else empty.")


class SettingsSection(BaseModel):
    section: str = Field(description="`<step> defaults` or `executor <name>`.")
    rows: List[SettingRow]


class SettingsOut(BaseModel):
    experiment: Optional[str] = Field(None, description="The exp_ ID whose defaults count, or null.")
    lab: Optional[str] = Field(None, description="The joined lab's lab.toml, or null.")
    lab_warning: Optional[str] = None
    sections: List[SettingsSection]


class SpecProperty(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    type: str
    kind: str = Field(alias="x-kind", description="How a form asks for it: value, choice, flag, list, ...")
    description: str = ""
    default: Any = Field(None, description="What a run gets: the experiment's default, else the lab's, else nerd's.")
    nerd_default: Any = Field(None, alias="x-nerd-default")
    source: Literal["nerd", "lab", "experiment"] = Field(alias="x-source")
    origin: Optional[str] = Field(None, alias="x-origin", description="The file that set the default.")
    unit: Optional[str] = Field(None, alias="x-unit")
    enum: Optional[List[Any]] = None
    optional: bool = Field(True, alias="x-optional")


class StepSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    step: str
    title: str
    description: str
    type: Literal["object"]
    engine: Optional[str] = None
    options_key: Optional[str] = None
    experiment: Optional[str] = None
    properties: Dict[str, SpecProperty] = Field(description="One per key a form shows (dotted).")
    json_schema: Dict[str, Any] = Field(alias="schema", description="The JSON Schema `nerd describe --json` gives.")


class ExecutorCheck(BaseModel):
    ok: bool
    executor: str
    host: Optional[str] = None
    user: Optional[str] = None
    remote_base_dir: Optional[str] = None
    entries: Optional[int] = Field(None, description="How many names the remote base folder holds.")
    message: str
    hint: Optional[str] = None
    checked_at: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/me", response_model=Me)
def get_me() -> Dict[str, Any]:
    """Who runs this server (your NetID), the lab and its people."""
    from nerd.services import who

    return who.me()


@router.get("/experiments", response_model=Experiments)
def get_experiments() -> Dict[str, Any]:
    """Home: the experiments opened on this computer, latest first."""
    from nerd.services import who

    return who.experiments()


@router.post("/experiments", response_model=ExperimentItem)
def post_experiment(body: NewExperiment) -> Dict[str, Any]:
    """Create an experiment folder, as `nerd experiment new PATH --name NAME`, owned by you."""
    from nerd.services import who

    return who.new_experiment(body.path, name=body.name, existing=body.existing)


@router.post("/folders/choose", response_model=ChosenFolder)
def choose_folder() -> Dict[str, Any]:
    """Show the native folder picker on this computer (macOS) and return the folder chosen."""
    from nerd.services import folders

    return {"folder": folders.choose_folder()}


@router.post("/folders/find", response_model=FoundFolders)
def find_folder(body: FindFolder) -> Dict[str, Any]:
    """Find a dropped folder by its name (macOS Spotlight); empty elsewhere."""
    from nerd.services import folders

    return {"folders": folders.find_folder(body.name)}


@router.get("/experiments/{e}", response_model=ExperimentHeader)
def get_experiment(e: str) -> Dict[str, Any]:
    """An experiment's header: name, kind, owner, your role, counts and executors."""
    from nerd.services import who

    return who.experiment_header(deps.experiment_root(e))


@router.get("/experiments/{e}/inputs", response_model=Inputs)
def get_inputs(e: str) -> Dict[str, Any]:
    """Sequencing runs, samples, reaction groups and NMR reactions, with the registry entries they use."""
    from nerd.services import who

    return who.experiment_inputs(deps.experiment_root(e))


@router.get("/lab/registry", response_model=LabRegistry)
def get_lab_registry() -> Dict[str, Any]:
    """The joined lab's registry (with nerd's built-in probes), in the shapes of the inputs' `registry`."""
    from nerd.services import who

    return who.lab_registry()


@router.get("/settings", response_model=SettingsOut)
def get_settings(experiment: Optional[str] = Query(
        None, description="An exp_ ID: count that experiment's defaults and executors too.")) -> Dict[str, Any]:
    """Each step's defaults and each executor's fields, with the level that set them and what they override."""
    from nerd.services import who

    root = deps.experiment_root(experiment) if experiment else None
    return who.settings_levels(root)


@router.get("/specs/{step}", response_model=StepSpec, response_model_by_alias=True)
def get_spec(step: str, experiment: Optional[str] = Query(
        None, description="An exp_ ID: count that experiment's defaults too.")) -> Dict[str, Any]:
    """A step's form: its JSON Schema, and each key's default with its source (nerd, lab or experiment)."""
    from nerd.services import who

    root = deps.experiment_root(experiment) if experiment else None
    return who.step_spec(step, root=root)


@router.post("/executors/{name}/check", response_model=ExecutorCheck)
def check_executor(name: str, experiment: Optional[str] = Query(
        None, description="An exp_ ID whose executors (and their fields) apply.")) -> Dict[str, Any]:
    """A quick SSH check (S9): connect and list the remote base folder, within 10 s."""
    from nerd.services import who

    root = deps.experiment_root(experiment) if experiment else None
    return who.check_executor(name, root=root)
