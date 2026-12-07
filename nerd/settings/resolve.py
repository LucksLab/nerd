"""One value per setting, and which layer it came from.

Layers, most specific first::

    flag -> env -> experiment -> user -> lab -> preset

* **flag**: a command-line option (``--lab PATH``);
* **env**: an environment variable (``NERD_SSH_HOST_<NAME>`` for an
  ssh_slurm executor's ``host``);
* **experiment**: ``.nerd/experiment.toml``;
* **user**: the user config (:mod:`nerd.settings.user`);
* **lab**: the joined lab's ``lab.toml``;
* **preset**: a packaged executor preset, used only when a layer names it.

Rules by kind of key:

* **Executors merge field by field.** ``executors.quest.host`` can come from
  the user config while ``executors.quest.account`` comes from the lab.
  ``resources`` and ``env`` merge key by key too. An executor exists when
  the experiment or the lab defines it; a user-config entry only fills in
  fields.
* **Personal executor fields rank the user above the experiment**: for
  ``host``, ``netid``, ``remote_base_dir``, ``container_cache_dir``,
  ``account`` and ``resources`` the order is
  ``flag -> env -> user -> experiment -> lab -> preset``. Someone re-running
  in a labmate's experiment gets their own SSH alias, ``/scratch`` and
  allocation without editing that experiment's file, even one with literal
  values. The user config may set nothing else, so shared fields keep
  ``flag -> env -> experiment -> lab -> preset``.
* **QC thresholds replace per check.** An experiment's
  ``[qc.mut_count.read_depth_median]`` replaces the lab's whole entry for
  that check (both levels), and the lab's other checks still apply.
* **Defaults merge key by key** (the experiment wins).
* Everything else: the most specific layer that sets the key wins.

``{user}`` in any executor string is replaced by nerd, not by the remote
shell, with the first of: the user config's ``[executors.NAME].netid``, its
``[user].netid``, and the ``User`` that ``ssh -G HOST`` reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from nerd.settings.errors import SettingsError, SettingsFileUnavailable
from nerd.settings.lab import LabConfig, load_lab
from nerd.settings.presets import preset as packaged_preset
from nerd.settings.schema import EXECUTOR_FIELDS, NESTED_EXECUTOR_FIELDS, USER_EXECUTOR_FIELDS
from nerd.settings.user import UserConfig, load_user_config, user_config_path
from nerd.specs.base import suggest

SOURCES = ("flag", "env", "experiment", "user", "lab", "preset")
#: The order for the executor fields a person sets (USER_EXECUTOR_FIELDS).
PERSONAL_SOURCES = ("flag", "env", "user", "experiment", "lab", "preset")
#: Executor fields that steer resolution and are not passed to executors.
META_FIELDS = ("preset", "netid")

PLACEHOLDER = "{user}"
# ``${user}`` is shell syntax, not nerd's placeholder.
_PLACEHOLDER = re.compile(r"(?<!\$)\{user\}")

_TYPE_ALIASES = {
    "local": "local", "process": "local", "local_process": "local",
    "slurm": "slurm", "local_slurm": "slurm",
    "ssh_slurm": "ssh_slurm", "remote_slurm": "ssh_slurm",
}

SshUserLookup = Callable[[str], Optional[str]]


# ------------------------------------------------------------------ values

@dataclass(frozen=True)
class Setting:
    """A resolved value, the layer it came from, and the layers it beat."""

    key: str
    value: Any
    source: str
    origin: str
    overridden: Tuple[Tuple[str, str, Any], ...] = ()
    #: ``value`` with ``{user}`` filled in (None when nothing to fill or unknown).
    filled: Any = None

    @property
    def has_placeholder(self) -> bool:
        return has_placeholder(self.value)

    @property
    def effective(self) -> Any:
        return self.filled if self.filled is not None else self.value

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "key": self.key, "value": _plain(self.effective),
            "source": self.source, "origin": self.origin,
        }
        if self.has_placeholder:
            data["written"] = _plain(self.value)
        data["overridden"] = [
            {"source": source, "origin": origin, "value": _plain(value)}
            for source, origin, value in self.overridden
        ]
        return data


@dataclass(frozen=True)
class Layer:
    source: str
    origin: str
    data: Mapping[str, Any]


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (str, Path)):
        return str(value)
    return value


def _get(data: Mapping[str, Any], parts: Sequence[str]) -> Tuple[bool, Any]:
    current: Any = data
    for part in parts:
        if not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _unflatten(flat: Mapping[str, Any]) -> Dict[str, Any]:
    nested: Dict[str, Any] = {}
    for key, value in flat.items():
        parts = str(key).split(".")
        here = nested
        for part in parts[:-1]:
            here = here.setdefault(part, {})
        here[parts[-1]] = value
    return nested


def _leaves(data: Any, prefix: str = "") -> List[str]:
    if isinstance(data, Mapping):
        found: List[str] = []
        for key, value in data.items():
            found.extend(_leaves(value, "%s.%s" % (prefix, key) if prefix else str(key)))
        return found
    return [prefix] if prefix else []


# ------------------------------------------------------------------ {user}

def has_placeholder(value: Any) -> bool:
    if isinstance(value, str):
        return bool(_PLACEHOLDER.search(value))
    if isinstance(value, Mapping):
        return any(has_placeholder(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(has_placeholder(item) for item in value)
    return False


def fill(value: Any, user: str) -> Any:
    """``value`` with every ``{user}`` replaced by ``user`` (recursively)."""
    if isinstance(value, str):
        return _PLACEHOLDER.sub(user, value)
    if isinstance(value, Mapping):
        return {key: fill(item, user) for key, item in value.items()}
    if isinstance(value, list):
        return [fill(item, user) for item in value]
    if isinstance(value, tuple):
        return tuple(fill(item, user) for item in value)
    return value


@functools.lru_cache(maxsize=32)
def _ssh_g_user(host: str, timeout: float = 5.0) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["ssh", "-G", host], check=False, text=True, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return parse_ssh_g_user(completed.stdout)


def parse_ssh_g_user(output: str) -> Optional[str]:
    """The ``user`` line of ``ssh -G`` output."""
    for line in (output or "").splitlines():
        key, _, value = line.strip().partition(" ")
        if key.lower() == "user" and value.strip():
            return value.strip()
    return None


def ssh_config_user(host: str) -> Optional[str]:
    """The login ``ssh HOST`` would use, from ``ssh -G`` (reads config only, no network).

    Tests replace this module attribute with a fake.
    """
    if not host or shutil.which("ssh") is None:
        return None
    return _ssh_g_user(host)


def resolve_user(executor: str, host: Optional[str], *, user: UserConfig,
                 ssh_user: Optional[SshUserLookup] = None) -> Optional[Setting]:
    """The value of ``{user}`` for one executor, with its source."""
    netid = user.executor_netid(executor)
    if netid:
        return Setting(PLACEHOLDER, netid, "user", "%s [executors.%s].netid" % (user.path, executor))
    if user.netid:
        return Setting(PLACEHOLDER, user.netid, "user", "%s [user].netid" % user.path)
    if host and not has_placeholder(host):
        lookup = ssh_user or ssh_config_user
        found = lookup(str(host))
        if found:
            return Setting(PLACEHOLDER, found, "ssh", "ssh -G %s" % host)
    return None


def _missing_user_error(executor: str, user: UserConfig, where: str) -> SettingsError:
    return SettingsError(
        "executors.%s.%s uses {user}, but nerd cannot tell your NetID." % (executor, where),
        hint="Run `nerd setup --name NAME --netid NETID`, or set netid under "
             "[executors.%s] in %s." % (executor, user.path))


def fill_executor_options(executor: str, options: Mapping[str, Any], *,
                          user: Optional[UserConfig] = None,
                          environ: Optional[Mapping[str, str]] = None,
                          ssh_user: Optional[SshUserLookup] = None) -> Dict[str, Any]:
    """Fill ``{user}`` in one executor's options; raise when it cannot be known.

    The user config is read only when a placeholder is present.
    """
    options = dict(options)
    if not has_placeholder(options):
        return options
    user = user if user is not None else load_user_config(environ=environ)
    found = resolve_user(executor, options.get("host"), user=user, ssh_user=ssh_user)
    if found is None:
        first = next(key for key, value in options.items() if has_placeholder(value))
        raise _missing_user_error(executor, user, first)
    return fill(options, str(found.value))


def ssh_host_override(executor: str, environ: Optional[Mapping[str, str]] = None
                      ) -> Optional[Tuple[str, str]]:
    """``(variable, alias)`` from ``NERD_SSH_HOST_<NAME>`` or ``NERD_SSH_HOST``.

    Executor names are shared experiment identifiers, while SSH aliases are
    details of one computer; the profile-specific variable wins.
    """
    env = os.environ if environ is None else environ
    suffix = re.sub(r"[^A-Za-z0-9]", "_", str(executor)).upper()
    for variable in ("NERD_SSH_HOST_%s" % suffix, "NERD_SSH_HOST"):
        value = env.get(variable)
        if value and value.strip():
            return variable, value.strip()
    return None


# ------------------------------------------------------------------ executors

@dataclass
class ResolvedExecutor:
    """Every field of one executor, each with its source."""

    name: str
    fields: Dict[str, Setting]
    defined_by: Tuple[str, ...]
    user: Optional[Setting] = None
    #: Set when a field uses {user} and no NetID could be found.
    user_error: Optional[SettingsError] = None

    def options(self, *, filled: bool = False) -> Dict[str, Any]:
        """The executor options nerd passes on (preset and netid removed)."""
        flat = {key: (setting.effective if filled else setting.value)
                for key, setting in self.fields.items()
                if key.split(".", 1)[0] not in META_FIELDS}
        return _unflatten(flat)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "1.0", "name": self.name,
            "defined_by": list(self.defined_by),
            "fields": {key: setting.to_dict() for key, setting in self.fields.items()},
            "user": self.user.to_dict() if self.user else None,
            "user_error": str(self.user_error) if self.user_error else None,
        }


def _flatten_executor(table: Mapping[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for key, value in table.items():
        if key in NESTED_EXECUTOR_FIELDS and isinstance(value, Mapping):
            for sub, item in value.items():
                flat["%s.%s" % (key, sub)] = item
        else:
            flat[str(key)] = value
    return flat


def _field_order(names: Iterable[str]) -> List[str]:
    order = list(EXECUTOR_FIELDS)

    def rank(name: str) -> Tuple[int, str]:
        head = name.split(".", 1)[0]
        return (order.index(head) if head in order else len(order), name)

    return sorted(set(names), key=rank)


# ------------------------------------------------------------------ settings

_WARNED: set = set()


def _warn_once(message: str) -> None:
    """One stderr line per message per process.

    An experiment is loaded several times in one command (discovery, then the
    run), and the same missing lab should not be reported each time.
    stderr keeps ``--json`` output on stdout clean.
    """
    if message in _WARNED:
        return
    _WARNED.add(message)
    sys.stderr.write("warning: %s\n" % message)
    sys.stderr.flush()


class Settings:
    """The layers for one invocation, and the resolution rules over them."""

    def __init__(self, *, project: Optional[Layer] = None, user: Optional[UserConfig] = None,
                 lab: Optional[LabConfig] = None, flags: Optional[Mapping[str, Any]] = None,
                 environ: Optional[Mapping[str, str]] = None,
                 ssh_user: Optional[SshUserLookup] = None) -> None:
        self.environ = os.environ if environ is None else environ
        self.user = user if user is not None else UserConfig(path=user_config_path(self.environ))
        self.lab = lab
        #: Set by :meth:`load` when the joined lab could not be read.
        self.lab_warning: Optional[str] = None
        self.flags = dict(flags or {})
        self._ssh_user = ssh_user
        self.flag_layer = Layer("flag", "command-line flag", _unflatten(self.flags))
        self.project_layer = project if project is not None else Layer("experiment", "", {})
        self.user_layer = Layer("user", str(self.user.path), self.user.layer())
        self.lab_layer = Layer("lab", str(lab.path) if lab else "", lab.layer() if lab else {})

    @classmethod
    def load(cls, *, project: Optional[Layer] = None, flags: Optional[Mapping[str, Any]] = None,
             environ: Optional[Mapping[str, str]] = None, user: Optional[UserConfig] = None,
             ssh_user: Optional[SshUserLookup] = None) -> "Settings":
        """Read the user config and the lab it names (or ``flags['lab.path']``).

        A joined lab that is missing or unreadable (a synced folder that has
        not arrived yet) is one warning, and nerd goes on without the lab's
        layer. A ``--lab`` flag is explicit, so there it is an error, as is a
        lab.toml that is present but wrong.
        """
        user = user if user is not None else load_user_config(environ=environ)
        flags = dict(flags or {})
        lab_path = flags.get("lab.path") or user.lab_path
        lab = None
        lab_warning = None
        if lab_path:
            where = "--lab" if flags.get("lab.path") else "%s [lab].path" % user.path
            try:
                lab = load_lab(Path(lab_path))
            except SettingsError as exc:
                reason = str(exc).rstrip(".")
                if not isinstance(exc, SettingsFileUnavailable) or flags.get("lab.path"):
                    raise type(exc)("%s (lab from %s)." % (reason, where), hint=exc.hint) from exc
                lab_warning = ("the joined lab is not available: %s. Continuing without its "
                               "executors, defaults and QC thresholds (lab from %s)."
                               % (reason, where))
                _warn_once(lab_warning)
        settings = cls(project=project, user=user, lab=lab, flags=flags, environ=environ,
                       ssh_user=ssh_user)
        settings.lab_warning = lab_warning
        return settings

    # -- generic keys

    @property
    def layers(self) -> List[Layer]:
        """Layers that hold plain keys, most specific first."""
        return [self.flag_layer, self.project_layer, self.user_layer, self.lab_layer]

    def where(self, key: str) -> Setting:
        """Resolve one dotted key, e.g. ``executors.quest.remote_base_dir``."""
        parts = [part for part in str(key).split(".") if part]
        if not parts:
            raise SettingsError("Give a dotted key, e.g. executors.quest.host.")
        if parts[0] == "executors" and len(parts) >= 3:
            return self._executor_key(parts[1], ".".join(parts[2:]))
        if parts[0] == "qc" and len(parts) == 4:
            return self._qc_key(parts)
        found: List[Tuple[Layer, Any]] = []
        for layer in self.layers:
            present, value = _get(layer.data, parts)
            if present:
                found.append((layer, value))
        if not found:
            raise self._unknown(key)
        layer, value = found[0]
        if isinstance(value, Mapping):
            children = sorted("%s.%s" % (key, child) for child in value)
            raise SettingsError("%s is a table, not a value." % key,
                                hint="Ask for one of: %s." % ", ".join(children[:8]))
        return Setting(key, value, layer.source, layer.origin,
                       tuple((other.source, other.origin, item) for other, item in found[1:]))

    def known_keys(self) -> List[str]:
        keys = set()
        for layer in self.layers:
            keys.update(_leaves(layer.data))
        for name in self.executor_names():
            for field_name in self.executor(name).fields:
                keys.add("executors.%s.%s" % (name, field_name))
        return sorted(keys)

    def _unknown(self, key: str) -> SettingsError:
        return SettingsError("%s is not set in any layer.%s" % (key, suggest(key, self.known_keys())),
                             hint="Layers checked: %s." % ", ".join(SOURCES))

    def _qc_key(self, parts: List[str]) -> Setting:
        key = ".".join(parts)
        workflow, check, level = parts[1:]
        found: List[Tuple[Layer, Any]] = []
        winner: Optional[Layer] = None
        for layer in (self.flag_layer, self.project_layer, self.lab_layer):
            present, levels = _get(layer.data, ["qc", workflow, check])
            if not present or not isinstance(levels, Mapping):
                continue
            winner = winner or layer
            if level in levels:
                found.append((layer, levels[level]))
        if winner is None:
            from nerd.qc import default_levels

            levels = default_levels(workflow, check)
            if level in levels:
                return Setting(key, levels[level], "default", "nerd")
            raise self._unknown(key)
        if not found or found[0][0] is not winner:
            raise SettingsError(
                "%s is not set: %s sets [qc.%s.%s], which replaces the lower layers' "
                "thresholds for that check, and it has no %r." % (
                    key, winner.origin or winner.source, workflow, check, level),
                hint="Add %s to that table, or remove the table to use the lab's." % level)
        layer, value = found[0]
        return Setting(key, value, layer.source, layer.origin,
                       tuple((other.source, other.origin, item) for other, item in found[1:]))

    # -- executors

    def _executor_tables(self, name: str) -> List[Tuple[Layer, Dict[str, Any]]]:
        tables = []
        for layer in self.layers:
            present, table = _get(layer.data, ["executors", name])
            if not present:
                continue
            if isinstance(table, str):
                table = {"type": table}
            if isinstance(table, Mapping):
                tables.append((layer, dict(table)))
        return tables

    def executor_names(self) -> List[str]:
        """Executors the experiment or the lab (or a flag) defines, in first-seen order."""
        names: Dict[str, None] = {}
        for layer in (self.flag_layer, self.project_layer, self.lab_layer):
            for name in (layer.data.get("executors") or {}):
                names.setdefault(str(name), None)
        return list(names)

    def user_only_executors(self) -> List[str]:
        """User-config entries no experiment or lab defines (they are ignored)."""
        defined = set(self.executor_names())
        return [name for name in (self.user.executors or {}) if name not in defined]

    def executor(self, name: str) -> ResolvedExecutor:
        tables = self._executor_tables(name)
        defined_by = tuple(layer.source for layer, _ in tables if layer.source != "user")
        if not defined_by:
            known = self.executor_names()
            message = "Executor %r is not defined by the experiment or the lab.%s" % (
                name, suggest(name, known))
            if name in self.user.executors:
                message += " Your user config sets fields for it, but only an experiment or lab defines one."
            raise SettingsError(message, hint="Defined executors: %s." % (", ".join(known) or "none"))
        layered: List[Tuple[str, str, Dict[str, Any]]] = [
            (layer.source, layer.origin, _flatten_executor(table)) for layer, table in tables]

        preset_name = next((flat["preset"] for _, _, flat in layered if "preset" in flat), None)
        if preset_name:
            layered.append(("preset", "packaged preset %r" % preset_name,
                            _flatten_executor(packaged_preset(str(preset_name),
                                                              "executors.%s.preset" % name))))
        type_value = next((flat["type"] for _, _, flat in layered if "type" in flat), name)
        if _TYPE_ALIASES.get(str(type_value).lower()) == "ssh_slurm":
            override = ssh_host_override(name, self.environ)
            if override:
                layered.insert(1 if layered and layered[0][0] == "flag" else 0,
                               ("env", override[0], {"host": override[1]}))

        fields: Dict[str, Setting] = {}
        for field_name in _field_order(key for _, _, flat in layered for key in flat):
            order = (PERSONAL_SOURCES if field_name.split(".", 1)[0] in USER_EXECUTOR_FIELDS
                     else SOURCES)
            hits = sorted(((source, origin, flat[field_name]) for source, origin, flat in layered
                           if field_name in flat), key=lambda hit: order.index(hit[0]))
            source, origin, value = hits[0]
            fields[field_name] = Setting("executors.%s.%s" % (name, field_name), value,
                                         source, origin, tuple(hits[1:]))
        resolved = ResolvedExecutor(name=name, fields=fields, defined_by=defined_by)
        if any(setting.has_placeholder for setting in fields.values()):
            host = fields.get("host")
            resolved.user = resolve_user(name, host.value if host else None, user=self.user,
                                         ssh_user=self._ssh_user)
            if resolved.user is None:
                first = next(key for key, s in fields.items() if s.has_placeholder)
                resolved.user_error = _missing_user_error(name, self.user, first)
            else:
                user_value = str(resolved.user.value)
                for key, setting in list(fields.items()):
                    if setting.has_placeholder:
                        fields[key] = Setting(setting.key, setting.value, setting.source,
                                              setting.origin, setting.overridden,
                                              filled=fill(setting.value, user_value))
        return resolved

    def _executor_key(self, name: str, field_name: str) -> Setting:
        resolved = self.executor(name)
        if field_name in resolved.fields:
            return resolved.fields[field_name]
        children = ["executors.%s.%s" % (name, key) for key in resolved.fields
                    if key.startswith(field_name + ".")]
        if children:
            raise SettingsError("executors.%s.%s is a table, not a value." % (name, field_name),
                                hint="Ask for one of: %s." % ", ".join(children))
        raise SettingsError(
            "executors.%s.%s is not set in any layer.%s" % (
                name, field_name, suggest(field_name, list(resolved.fields) + list(EXECUTOR_FIELDS))),
            hint="Set fields: %s." % ", ".join(resolved.fields))

    def merged_executors(self) -> Dict[str, Dict[str, Any]]:
        """Every executor as merged options, ``{user}`` still written as ``{user}``.

        The environment layer is left out: it is applied when an executor is
        used (:func:`nerd.scheduler.profiles.load_executor_profile`), as
        before. Personal fields are kept here, since executors need them,
        and :func:`nerd.utils.hashing.config_hash` drops them.
        """
        merged: Dict[str, Dict[str, Any]] = {}
        for name in self.executor_names():
            resolved = self.executor(name)
            merged[name] = _unflatten({
                key: setting.value for key, setting in resolved.fields.items()
                if setting.source != "env" and key.split(".", 1)[0] not in META_FIELDS
            })
            env_host = resolved.fields.get("host")
            if env_host is not None and env_host.source == "env":
                # Use the value the env variable replaced, if any layer set one.
                below = env_host.overridden
                if below:
                    merged[name]["host"] = below[0][2]
        return merged

    # -- QC and defaults

    def merged_qc(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Lab thresholds, with each experiment (or flag) check replacing the lab's."""
        merged: Dict[str, Dict[str, Dict[str, float]]] = {}
        for layer in (self.lab_layer, self.project_layer, self.flag_layer):
            for workflow, checks in (layer.data.get("qc") or {}).items():
                target = merged.setdefault(str(workflow), {})
                for check, levels in (checks or {}).items():
                    target[str(check)] = dict(levels)
        return merged

    def qc_levels(self, workflow: str, check: str) -> Tuple[Dict[str, float], str, str]:
        """One check's threshold levels and where they came from: ``(levels, source, origin)``.

        The most specific layer with a ``[qc.<workflow>.<check>]`` table wins
        the whole check (flag, experiment, lab); without one, nerd's packaged
        default (:data:`nerd.qc.DEFAULTS`) has source ``default`` and origin
        ``nerd``. A check with neither has empty levels.
        """
        from nerd.qc import default_levels

        for layer in (self.flag_layer, self.project_layer, self.lab_layer):
            present, levels = _get(layer.data, ["qc", workflow, check])
            if present and isinstance(levels, Mapping):
                return ({str(k): float(v) for k, v in levels.items()}, layer.source,
                        layer.origin or layer.source)
        levels = default_levels(workflow, check)
        return (levels, "default", "nerd") if levels else ({}, "", "")

    def merged_defaults(self) -> Dict[str, Dict[str, Any]]:
        """``[defaults.<workflow>]``: lab, then experiment (and flags) key by key."""
        from nerd.settings.defaults import merge

        merged: Dict[str, Dict[str, Any]] = {}
        for layer in (self.lab_layer, self.project_layer, self.flag_layer):
            for workflow, block in (layer.data.get("defaults") or {}).items():
                merged[str(workflow)] = merge(merged.get(str(workflow), {}), block or {})
        return merged
