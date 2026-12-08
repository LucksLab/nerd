"""Actions the pages run instead of showing a command to copy.

* ``POST /experiments/open``: ``nerd experiment open PATH``
* ``POST /experiments/{e}/import-sheet``: ``nerd create samples SHEET``
* ``POST /files/choose``: the native file picker (macOS)
* ``POST /settings/value``: one value of the Settings page
  (``nerd defaults set`` or ``nerd executor add``)
* ``POST /setup/identity``: ``nerd setup --name --netid``
* ``POST /setup/lab``: ``nerd lab join PATH``
* ``GET /setup/executor/{name}``: whether the lab defines that executor yet
* ``POST /setup/executor``: your SSH alias and NetID for an executor (and, when
  the lab does not define it yet, its shared part in lab.toml)
* ``GET /setup/ssh-aliases``: the Host aliases in ~/.ssh/config
* ``GET /setup/quest-ssh``: the aliases that reach Quest, or the Host block nerd would add
* ``POST /setup/quest-ssh``: add that Host block to ~/.ssh/config
* ``POST /setup/executor/{name}/folders``: ``mkdir -p`` the executor's folders on the cluster
* ``GET /setup/checks``: the checks ``nerd setup`` ends with
* ``POST /lab/registry``: ``nerd lab add KIND``

Each route calls one function of :mod:`nerd.services.actions`, which calls
the CLI command's own service.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict, Field

from nerd.api import deps

from nerd.api.routes.who import ExperimentItem

router = APIRouter(tags=["actions"])


class PathBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str


class SheetBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(description="A sample sheet (CSV/TSV) or a create config (YAML).")
    label: Optional[str] = Field(None, description="run.label for a sheet (default: the file's stem).")


class SheetImported(BaseModel):
    ok: bool
    status: str
    task_id: Optional[str] = None
    counts: Dict[str, int]
    errors: List[Dict[str, Any]]
    warnings: List[Dict[str, Any]]


class ChosenFile(BaseModel):
    path: Optional[str] = Field(None, description="Null when the person cancelled the picker.")


class SettingBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    section: str = Field(description="The Settings page's section: `STEP defaults` or `executor NAME`.")
    key: str
    value: str = Field(description="As `KEY=VALUE` reads it; empty removes a step default.")
    confirm_lab: bool = Field(False, description="Allow a change to the shared lab file (the CLI's --yes).")


class Saved(BaseModel):
    model_config = ConfigDict(extra="allow")
    status: str


class IdentityBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    netid: str


class ExecutorLoginBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "quest"
    ssh_host: str
    netid: Optional[str] = None
    account: Optional[str] = Field(None, description="Slurm account, written to lab.toml when the lab does not define the executor yet.")
    partition: Optional[str] = Field(None, description="Slurm partition, likewise.")
    container_sif: Optional[str] = Field(None, description="ShapeMapper image (.sif) on the cluster, likewise; empty to pull one.")
    confirm_lab: bool = Field(False, description="Allow adding the executor to the shared lab file (the CLI's --yes).")


class ExecutorSetupStatus(BaseModel):
    name: str
    defined: bool = Field(description="False until a lab (or experiment) defines the executor.")
    lab: Optional[str] = Field(None, description="The joined lab's lab.toml; null when no lab is joined.")
    account: Optional[str] = None
    partition: Optional[str] = None
    container_sif: Optional[str] = Field(None, description="The ShapeMapper image (.sif) it uses; null when nerd pulls one.")
    suggested_container_sif: Optional[str] = Field(None, description="The Lucks Lab's shared .sif on Quest, offered when the lab sets none.")
    host: Optional[str] = Field(None, description="Your SSH alias for it, from your user config.")


class Aliases(BaseModel):
    aliases: List[str]


class RegistryBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["construct", "buffer", "additive", "probe"]
    fields: Dict[str, Union[str, float, List[str]]]


class RegistryAdded(BaseModel):
    status: str
    id: str
    path: str


@router.post("/experiments/open", response_model=ExperimentItem)
def open_experiment(body: PathBody) -> Dict[str, Any]:
    """Open an experiment folder on this computer and list it first on Home."""
    from nerd.services import actions

    return actions.open_experiment(body.path)


@router.post("/experiments/{e}/import-sheet", response_model=SheetImported)
def import_sheet(e: str, body: SheetBody) -> Dict[str, Any]:
    """Import a sample sheet or create config, all or nothing (the owner only)."""
    from nerd.services import actions

    return actions.import_sheet(deps.experiment_root(e), body.path, person=deps.current_person(),
                                label=body.label)


@router.post("/files/choose", response_model=ChosenFile)
def choose_file() -> Dict[str, Any]:
    """Show the native file picker on this computer (macOS)."""
    from nerd.services import folders

    return {"path": folders.choose_file()}


@router.post("/settings/value", response_model=Saved)
def save_setting(body: SettingBody, experiment: Optional[str] = Query(
        None, description="An exp_ ID: shared values go to it; without one, to the lab.")) -> Dict[str, Any]:
    """Save one value of the Settings page."""
    from nerd.services import actions

    root = deps.experiment_root(experiment) if experiment else None
    return actions.save_setting(body.section, body.key, body.value, root=root, confirm_lab=body.confirm_lab)


@router.post("/setup/identity", response_model=Saved)
def save_identity(body: IdentityBody) -> Dict[str, Any]:
    from nerd.services import actions

    return actions.save_identity(body.name, body.netid)


@router.post("/setup/lab", response_model=Saved)
def join_lab(body: PathBody) -> Dict[str, Any]:
    from nerd.services import actions

    return actions.join_lab(body.path)


@router.get("/setup/executor/{name}", response_model=ExecutorSetupStatus)
def executor_setup_status(name: str) -> Dict[str, Any]:
    from nerd.services import actions

    return actions.executor_setup_status(name)


@router.post("/setup/executor", response_model=Saved)
def save_executor_login(body: ExecutorLoginBody) -> Dict[str, Any]:
    from nerd.services import actions

    return actions.save_executor_login(body.name, ssh_host=body.ssh_host, netid=body.netid,
                                       account=body.account, partition=body.partition,
                                       container_sif=body.container_sif,
                                       confirm_lab=body.confirm_lab)


@router.get("/setup/ssh-aliases", response_model=Aliases)
def ssh_aliases() -> Dict[str, Any]:
    from nerd.services import actions

    return {"aliases": actions.ssh_aliases()}


class QuestSsh(BaseModel):
    config: str = Field(description="The SSH config file read (~/.ssh/config).")
    login: str = Field(description="Quest's login node.")
    reaching: List[str] = Field(description="Aliases whose Host connects to Quest.")
    suggested: Optional[Dict[str, str]] = Field(None, description="{alias, block}: the Host nerd would add, when none reaches Quest.")


class QuestSshBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    netid: str
    alias: Optional[str] = None


@router.get("/setup/lab-folder")
def lab_folder() -> Dict[str, Any]:
    """The lab folder nerd finds in your Dropbox (as `nerd setup` offers it), or null."""
    from nerd.services import actions

    return {"path": actions.found_lab_folder()}


@router.get("/setup/quest-ssh", response_model=QuestSsh)
def quest_ssh(netid: Optional[str] = None) -> Dict[str, Any]:
    from nerd.services import actions

    return actions.quest_ssh(netid)


@router.post("/setup/quest-ssh", response_model=Saved)
def add_quest_ssh(body: QuestSshBody) -> Dict[str, Any]:
    """Add the Quest Host block (ControlMaster, no password) to ~/.ssh/config, as `nerd setup` offers."""
    from nerd.services import actions

    return actions.add_quest_ssh_host(body.netid, body.alias)


@router.post("/setup/executor/{name}/folders", response_model=Saved)
def make_folders(name: str) -> Dict[str, Any]:
    """Create the executor's task and container folders on the cluster (mkdir -p), as `nerd setup` offers."""
    from nerd.services import actions

    return actions.make_executor_folders(name)


@router.get("/setup/checks")
def setup_checks(executor: Optional[str] = "quest") -> Dict[str, Any]:
    """The checks `nerd setup` ends with: you, the lab, the executor (SSH, Slurm, folders, image); can take ~30 s."""
    from nerd.services import actions

    return actions.setup_checks(executor)


@router.post("/lab/registry", response_model=RegistryAdded)
def add_registry_entry(body: RegistryBody) -> Dict[str, Any]:
    """Add a construct, buffer, additive or probe to the joined lab's registry."""
    from nerd.services import actions

    return actions.add_registry_entry(body.kind, body.fields)
