"""The lab folder: ``lab.toml``, the registry, and ``saved/``.

A lab is a folder everyone in the lab syncs (a Dropbox folder)::

    <lab>/
      lab.toml                 shared settings
      registry/constructs/     one YAML file per entry, named by its ID
      registry/buffers/
      registry/additives/
      registry/probes/
      registry/people/
      saved/                   results saved to the lab (one folder per person)

``lab.toml`` holds what everyone in the lab shares::

    [lab]
    name = "Lucks Lab"

    [executors.quest]
    preset = "quest"
    account = "b1044"
    partition = "buyin"

    [defaults.mut_count.params]
    dms_mode = true

    [qc.mut_count.read_depth_median]
    warn = 1000
    fail = 100

Nothing in the folder is a shared database: every file has one writer at a
time, so syncing is safe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from nerd.settings.defaults import validate_defaults
from nerd.settings.errors import SettingsError, SettingsFileUnavailable
from nerd.settings.schema import (
    LAB_EXECUTOR_FIELDS, check_executor_table, check_keys, require_string, require_table,
)
from nerd.settings.tomlio import read_toml, write_toml

LAB_FILE = "lab.toml"
REGISTRY_DIR = "registry"
SAVED_DIR = "saved"
#: Registry type -> folder under registry/.
REGISTRY_TYPES: Dict[str, str] = {
    "construct": "constructs",
    "buffer": "buffers",
    "additive": "additives",
    "probe": "probes",
    "person": "people",
    "sequencing_run": "sequencing_runs",
}

_TOP_LEVEL = ("lab", "executors", "defaults", "qc")
_ELSEWHERE = {
    "user": "is personal; it belongs in your user config (`nerd setup`).",
    "recent_experiments": "is personal; it belongs in your user config.",
    "experiment": "belongs in an experiment's .nerd/experiment.toml.",
    "paths": "belongs in an experiment's .nerd/experiment.toml.",
}
_EXECUTOR_ELSEWHERE = {
    "netid": "is personal: set [user].netid (or [executors.NAME].netid) in your user "
             "config, and write {user} where a path needs it.",
}
_HEADER = """\
nerd lab settings, shared by everyone who joins this lab.
Written by `nerd lab init`; edit by hand. See docs/cli/lab.md."""
_FOOTER = """\
Examples (remove the leading '# ' to use one):

Shared executor settings. Personal ones (SSH alias, NetID, your own
/scratch folders) go in each person's user config; {user} becomes each
person's NetID.
[executors.quest]
preset = "quest"
account = "b1044"
partition = "buyin"
A ShapeMapper image everyone in the allocation can read, used instead of
pulling one (containers/shapemapper2/build-reference-sif.sh builds one).
container_sif = "/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif"

Analysis defaults, merged under each analysis YAML (the YAML wins).
[defaults.mut_count.params]
dms_mode = true

QC thresholds; an experiment's own [qc] replaces the lab's per check.
[qc.mut_count.read_depth_median]
warn = 1000
fail = 100"""


#: The Lucks Lab's shared ShapeMapper image on Quest (the official v2.3 release, built with
#: containers/shapemapper2/build-reference-sif.sh): what setup offers for ``container_sif``.
LUCKSLAB_SHAPEMAPPER_SIF = "/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif"

#: Where the Lucks Lab folder sits inside each member's Dropbox.
LUCKSLAB_IN_DROPBOX = Path("LucksLab") / "DataDrop" / "nerd_main"


def dropbox_roots(home: Optional[Path] = None) -> List[Path]:
    """Folders that may be the root of this computer's Dropbox, most likely first.

    Dropbox lists its accounts in ``~/.dropbox/info.json``; a team account's
    path is the member folder, so its parent (the team root, e.g.
    ``~/LucksLab Dropbox``) is a root too. The usual places follow:
    ``~/Library/CloudStorage/Dropbox*`` (macOS) and ``~/*Dropbox*``.
    """
    import json

    home = Path(home or Path.home())
    roots: List[Path] = []
    try:
        info = json.loads((home / ".dropbox" / "info.json").read_text())
    except (OSError, ValueError):
        info = {}
    for account in info.values() if isinstance(info, dict) else ():
        if isinstance(account, dict) and account.get("path"):
            roots += [Path(account["path"]), Path(account["path"]).parent]
    for pattern_root, pattern in ((home / "Library" / "CloudStorage", "Dropbox*"), (home, "*Dropbox*")):
        try:
            roots += sorted(x for x in pattern_root.glob(pattern) if x.is_dir())
        except OSError:
            continue
    unique: List[Path] = []
    for root in roots:
        if root not in unique and root != home:
            unique.append(root)
    return unique


def find_lab_folder(home: Optional[Path] = None) -> Optional[Path]:
    """The Lucks Lab folder (``<Dropbox>/LucksLab/DataDrop/nerd_main``) when this computer syncs it."""
    for root in dropbox_roots(home):
        candidate = root / LUCKSLAB_IN_DROPBOX
        if (candidate / LAB_FILE).is_file():
            return candidate
    return None


def lab_file_for(path: Path) -> Path:
    """Accept a lab folder or its lab.toml."""
    candidate = Path(path).expanduser()
    source = candidate if candidate.name == LAB_FILE else candidate / LAB_FILE
    return source.resolve()


@dataclass
class LabConfig:
    root: Path
    path: Path
    name: str
    created_by: Optional[str] = None
    created_at: Optional[str] = None
    executors: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    defaults: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    qc: Dict[str, Dict[str, Dict[str, float]]] = field(default_factory=dict)

    @property
    def registry_dir(self) -> Path:
        return self.root / REGISTRY_DIR

    @property
    def saved_dir(self) -> Path:
        return self.root / SAVED_DIR

    def layer(self) -> Dict[str, Any]:
        """This file's settings in the shared key space (for the resolver)."""
        data: Dict[str, Any] = {"lab": {key: value for key, value in (
            ("name", self.name), ("created_by", self.created_by), ("created_at", self.created_at),
        ) if value}}
        if self.executors:
            data["executors"] = {name: dict(table) for name, table in self.executors.items()}
        if self.defaults:
            data["defaults"] = {name: dict(block) for name, block in self.defaults.items()}
        if self.qc:
            data["qc"] = {wf: {check: dict(levels) for check, levels in block.items()}
                          for wf, block in self.qc.items()}
        return data


def load_lab(path: Path) -> LabConfig:
    """Read and validate a lab folder's lab.toml."""
    source = lab_file_for(path)
    # Missing is not the same as wrong: a synced lab folder may simply not
    # have arrived yet, and callers that can go on without the lab do.
    if not source.parent.is_dir():
        raise SettingsFileUnavailable(
            "Lab folder %s does not exist." % source.parent,
            hint="If it is a synced folder, wait for it to sync; otherwise check the path, "
                 "or create a lab with `nerd lab init PATH --name NAME`.")
    if not source.is_file():
        raise SettingsFileUnavailable(
            "No lab.toml in %s; it is not a nerd lab folder (or has not synced yet)."
            % source.parent,
            hint="Check the path, wait for the folder to sync, or create a lab there "
                 "with `nerd lab init PATH --name NAME`.")
    hint = "Fix %s by hand (it is shared: tell your lab)." % source
    raw = read_toml(source, "lab file")
    check_keys(raw, _TOP_LEVEL, str(source), hint=hint, elsewhere=_ELSEWHERE)
    lab = require_table(raw.get("lab"), "%s [lab]" % source, hint=hint)
    check_keys(lab, ("name", "created_by", "created_at"), "%s [lab]" % source, hint=hint)
    if "name" not in lab:
        raise SettingsError("%s [lab].name is required." % source, hint=hint)
    config = LabConfig(
        root=source.parent, path=source,
        name=require_string(lab["name"], "%s [lab].name" % source, hint=hint),
        created_by=lab.get("created_by"), created_at=lab.get("created_at"),
    )
    executors = require_table(raw.get("executors"), "%s [executors]" % source, hint=hint)
    for name, table in executors.items():
        where = "%s [executors.%s]" % (source, name)
        config.executors[str(name)] = check_executor_table(
            table, LAB_EXECUTOR_FIELDS, where, hint=hint, elsewhere=_EXECUTOR_ELSEWHERE)
        if "preset" in config.executors[str(name)]:
            from nerd.settings.presets import preset

            preset(config.executors[str(name)]["preset"], "%s.preset" % where)
    config.defaults = validate_defaults(raw.get("defaults"), "%s [defaults]" % source, source.parent)
    from nerd.qc import QCConfigError, validate_project_qc

    try:
        config.qc = validate_project_qc(raw.get("qc"), "%s [qc]" % source)
    except QCConfigError as exc:
        raise SettingsError(str(exc), hint=exc.hint) from exc
    return config


def init_lab(path: Path, *, name: str, created_by: Optional[str] = None,
             now: Optional[str] = None) -> LabConfig:
    """Create lab.toml, the registry folders and saved/ in ``path``.

    Refuses to touch a folder that already has a lab.toml.
    """
    from nerd.settings.user import utc_now

    root = Path(path).expanduser().resolve()
    name = require_string(name, "--name", hint="Name the lab, e.g. --name 'Lucks Lab'.").strip()
    if root.exists() and not root.is_dir():
        raise SettingsError("%s is not a folder." % root)
    source = root / LAB_FILE
    if source.exists():
        raise SettingsError("A lab already exists at %s; refusing to overwrite it." % source,
                            hint="Join it with `nerd lab join %s`." % root)
    for folder in REGISTRY_TYPES.values():
        (root / REGISTRY_DIR / folder).mkdir(parents=True, exist_ok=True)
    (root / SAVED_DIR).mkdir(parents=True, exist_ok=True)
    lab = {"name": name, "created_by": created_by, "created_at": now or utc_now()}
    write_toml(source, {"lab": lab, "qc": _review_qc()}, header=_HEADER, footer=_FOOTER,
               comments=_review_qc_comments())
    return load_lab(source)


def _review_qc() -> Dict[str, Dict[str, Dict[str, float]]]:
    """nerd's packaged review thresholds (D4), as lab.toml [qc] tables."""
    from nerd.qc import DEFAULTS

    return {workflow: {check: dict(levels) for check, levels in checks.items()}
            for workflow, checks in DEFAULTS.items()}


def _review_qc_comments() -> Dict[str, str]:
    from nerd.qc import DEFAULTS, PLACEHOLDERS

    comments: Dict[str, str] = {}
    for workflow, checks in DEFAULTS.items():
        first = next(iter(checks))
        comments["qc.%s.%s" % (workflow, first)] = (
            "Review thresholds (nerd's defaults, D4): the web review colours the k_deg card and suggests "
            "outliers with these. Edit them for the whole lab; an experiment's own [qc] replaces one per "
            "check. No task observes them, so they never change a result's status.")
    for (workflow, check), why in PLACEHOLDERS.items():
        key = "qc.%s.%s" % (workflow, check)
        comments[key] = (comments[key] + "\n" if key in comments else "") + why
    return comments
