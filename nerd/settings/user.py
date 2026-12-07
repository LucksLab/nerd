"""The user config: who I am, which lab I joined, my executor settings.

One file per person per computer, found at the first of:

1. ``$NERD_CONFIG``;
2. ``$XDG_CONFIG_HOME/nerd/config.toml``;
3. ``~/.config/nerd/config.toml``.

Example::

    [user]
    name = "Edric Choi"
    netid = "abc123"

    [lab]
    path = "/Users/me/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"

    [executors.quest]
    host = "quest-nerd"

    [[recent_experiments]]
    path = "/Users/me/work/EKC.07.00.000"
    name = "EKC.07.00.000"
    experiment_id = "exp_..."
    opened_at = "2026-12-05T15:04:05Z"

    [tokens.tube]
    description = "Tube label, read for context."

    [[ladders]]
    name = "DMS 37C"
    points_s = [30.0, 60.0, 120.0, 300.0]
    saved_at = "2026-12-06T10:00:00Z"

``[tokens.NAME]`` are your own sample-name tokens (beside nerd's built-in
ones; the same keys as a ``--tokens`` YAML: ``maps_to``, ``normalize``,
``value_map``, ``scale``, ``match``, ``description``). ``[[ladders]]`` are
time ladders you saved while you had no lab; with a lab they go to the lab
registry (see :mod:`nerd.services.draft`).

A missing file is an empty config: nerd works without one, and nothing that
only reads settings ever creates it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional

from nerd.settings.errors import SettingsError
from nerd.settings.schema import (
    USER_EXECUTOR_FIELDS, check_executor_table, check_keys, require_string, require_table,
)
from nerd.settings.tomlio import read_toml, write_toml

ENV_VAR = "NERD_CONFIG"
#: How many recent experiments the user config remembers.
RECENT_LIMIT = 20

_NETID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_TOP_LEVEL = ("user", "lab", "executors", "recent_experiments", "tokens", "ladders")
#: The keys of a ``[tokens.NAME]`` table (a TokenSpec's fields).
TOKEN_FIELDS = ("match", "maps_to", "normalize", "value_map", "scale", "description")
#: The keys of a ``[[ladders]]`` entry.
LADDER_FIELDS = ("name", "points_s", "saved_at")
_ELSEWHERE = {
    "qc": "belongs in lab.toml or .nerd/experiment.toml, not the user config.",
    "defaults": "belongs in lab.toml or .nerd/experiment.toml, not the user config.",
    "experiment": "belongs in .nerd/experiment.toml, not the user config.",
    "paths": "belongs in .nerd/experiment.toml, not the user config.",
}
_EXECUTOR_ELSEWHERE = {
    key: "is shared by the lab; set it in lab.toml or .nerd/experiment.toml."
    for key in ("type", "preset", "preamble", "container_runtime", "container_sif",
                "partition", "qos", "constraint", "time", "env", "stage_out",
                "shared_filesystem", "ssh_options", "port")
}
_HEADER = """\
nerd user config: who you are, the lab you joined, your own executor
settings, and recent experiments. Written by `nerd setup`, `nerd lab join`
and `nerd experiment new|open`. You may edit it; nerd keeps your values
but not your comments. See docs/cli/setup.md."""


def user_config_path(environ: Optional[Mapping[str, str]] = None) -> Path:
    """Where this computer's user config lives (it may not exist yet)."""
    env = os.environ if environ is None else environ
    explicit = env.get(ENV_VAR)
    if explicit:
        return Path(explicit).expanduser().absolute()
    xdg = env.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg).expanduser().absolute() / "nerd" / "config.toml"
    home = Path(env["HOME"]) if env.get("HOME") else Path.home()
    return home / ".config" / "nerd" / "config.toml"


def validate_netid(value: Any, where: str = "netid") -> str:
    hint = "A NetID is lower-case letters and digits, for example abc123."
    text = require_string(value, where, hint=hint).strip()
    if not _NETID.match(text):
        raise SettingsError("%s %r is not a NetID." % (where, value), hint=hint)
    return text


def validate_person_name(value: Any, where: str = "name") -> str:
    return require_string(value, where, hint="Give your full name, e.g. --name 'Ada Lovelace'.").strip()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class RecentProject:
    """A ``[[recent_experiments]]`` entry (``project_uuid`` is its ``experiment_id``)."""

    path: str
    name: Optional[str] = None
    project_uuid: Optional[str] = None
    opened_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {key: value for key, value in (
            ("path", self.path), ("name", self.name),
            ("experiment_id", self.project_uuid), ("opened_at", self.opened_at),
        ) if value is not None}


@dataclass
class UserConfig:
    """One person's settings on this computer."""

    path: Path
    exists: bool = False
    name: Optional[str] = None
    netid: Optional[str] = None
    lab_path: Optional[Path] = None
    executors: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    recent_projects: List[RecentProject] = field(default_factory=list)
    #: Your own sample-name tokens: name -> TokenSpec fields.
    tokens: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    #: Time ladders saved without a lab: {name, points_s, saved_at}.
    ladders: List[Dict[str, Any]] = field(default_factory=list)

    def executor_netid(self, executor: str) -> Optional[str]:
        value = (self.executors.get(executor) or {}).get("netid")
        return str(value) if value else None

    def layer(self) -> Dict[str, Any]:
        """This file's settings in the shared key space (for the resolver)."""
        data: Dict[str, Any] = {}
        user = {key: value for key, value in (("name", self.name), ("netid", self.netid)) if value}
        if user:
            data["user"] = user
        if self.lab_path is not None:
            data["lab"] = {"path": str(self.lab_path)}
        if self.executors:
            data["executors"] = {name: dict(table) for name, table in self.executors.items()}
        return data

    def to_data(self) -> Dict[str, Any]:
        data = self.layer()
        if self.recent_projects:
            data["recent_experiments"] = [item.to_dict() for item in self.recent_projects]
        if self.tokens:
            data["tokens"] = {name: dict(spec) for name, spec in self.tokens.items()}
        if self.ladders:
            data["ladders"] = [dict(item) for item in self.ladders]
        return data


def load_user_config(path: Optional[Path] = None, *,
                     environ: Optional[Mapping[str, str]] = None) -> UserConfig:
    """Read and validate the user config; a missing file gives an empty one."""
    source = Path(path) if path is not None else user_config_path(environ)
    config = UserConfig(path=source)
    if not source.exists():
        return config
    hint = "Fix %s by hand, or move it aside and run `nerd setup` again." % source
    raw = read_toml(source, "user config")
    check_keys(raw, _TOP_LEVEL, str(source), hint=hint, elsewhere=_ELSEWHERE)
    config.exists = True

    user = require_table(raw.get("user"), "%s [user]" % source, hint=hint)
    check_keys(user, ("name", "netid"), "%s [user]" % source, hint=hint)
    if "name" in user:
        config.name = validate_person_name(user["name"], "%s [user].name" % source)
    if "netid" in user:
        config.netid = validate_netid(user["netid"], "%s [user].netid" % source)

    lab = require_table(raw.get("lab"), "%s [lab]" % source, hint=hint)
    check_keys(lab, ("path",), "%s [lab]" % source, hint=hint, elsewhere={
        "name": "is the lab's own name; it lives in the lab's lab.toml.",
    })
    if "path" in lab:
        value = Path(require_string(lab["path"], "%s [lab].path" % source, hint=hint)).expanduser()
        # The path rule: relative to the file it is written in.
        config.lab_path = value if value.is_absolute() else (source.parent / value).resolve()

    executors = require_table(raw.get("executors"), "%s [executors]" % source, hint=hint)
    for name, table in executors.items():
        where = "%s [executors.%s]" % (source, name)
        checked = check_executor_table(table, USER_EXECUTOR_FIELDS, where, hint=hint,
                                       elsewhere=_EXECUTOR_ELSEWHERE)
        if "netid" in checked:
            checked["netid"] = validate_netid(checked["netid"], "%s.netid" % where)
        config.executors[str(name)] = checked

    recent = raw.get("recent_experiments") or []
    if not isinstance(recent, list):
        raise SettingsError("%s recent_experiments must be an array of tables." % source, hint=hint)
    for index, entry in enumerate(recent):
        where = "%s recent_experiments[%d]" % (source, index)
        entry = require_table(entry, where, hint=hint)
        check_keys(entry, ("path", "name", "experiment_id", "opened_at"), where, hint=hint)
        config.recent_projects.append(RecentProject(
            path=require_string(entry.get("path"), "%s.path" % where, hint=hint),
            name=entry.get("name"), project_uuid=entry.get("experiment_id"),
            opened_at=entry.get("opened_at"),
        ))

    tokens = require_table(raw.get("tokens"), "%s [tokens]" % source, hint=hint)
    for name, table in tokens.items():
        where = "%s [tokens.%s]" % (source, name)
        table = require_table(table, where, hint=hint)
        check_keys(table, TOKEN_FIELDS, where, hint=hint)
        if "value_map" in table:
            require_table(table["value_map"], "%s.value_map" % where, hint=hint)
        config.tokens[str(name)] = dict(table)

    ladders = raw.get("ladders") or []
    if not isinstance(ladders, list):
        raise SettingsError("%s ladders must be an array of tables." % source, hint=hint)
    for index, entry in enumerate(ladders):
        where = "%s ladders[%d]" % (source, index)
        entry = require_table(entry, where, hint=hint)
        check_keys(entry, LADDER_FIELDS, where, hint=hint)
        points = entry.get("points_s")
        if not isinstance(points, list) or not all(
                isinstance(p, (int, float)) and not isinstance(p, bool) for p in points):
            raise SettingsError("%s.points_s must be a list of seconds." % where, hint=hint)
        ladder = {"name": require_string(entry.get("name"), "%s.name" % where, hint=hint),
                  "points_s": [float(p) for p in points]}
        if entry.get("saved_at"):
            ladder["saved_at"] = entry["saved_at"]
        config.ladders.append(ladder)
    return config


def save_user_config(config: UserConfig) -> Path:
    """Write the whole user config atomically."""
    path = write_toml(config.path, config.to_data(), header=_HEADER)
    config.exists = True
    return path


def update_identity(*, name: str, netid: str, lab_path: Optional[Path] = None,
                    environ: Optional[Mapping[str, str]] = None) -> UserConfig:
    """Set ``[user]`` (and optionally ``[lab]``), keeping everything else."""
    config = load_user_config(environ=environ)
    config.name = validate_person_name(name)
    config.netid = validate_netid(netid)
    if lab_path is not None:
        config.lab_path = Path(lab_path).expanduser().resolve()
    save_user_config(config)
    return config


def remember_project(path: Path, *, name: Optional[str], project_uuid: Optional[str],
                     environ: Optional[Mapping[str, str]] = None,
                     now: Optional[str] = None) -> UserConfig:
    """Put an experiment first in the recent list (once), keeping RECENT_LIMIT entries."""
    config = load_user_config(environ=environ)
    root = str(Path(path).expanduser().resolve())
    kept = [item for item in config.recent_projects
            if item.path != root and not (project_uuid and item.project_uuid == project_uuid)]
    entry = RecentProject(path=root, name=name, project_uuid=project_uuid,
                          opened_at=now or utc_now())
    config.recent_projects = [entry] + kept[:RECENT_LIMIT - 1]
    save_user_config(config)
    return config
