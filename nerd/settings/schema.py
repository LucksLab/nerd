"""Which keys the user config and lab.toml accept, and what each one means.

Like the workflow specs, these files are strict: an unknown key is an error
with a did-you-mean, and a key in the wrong file (a NetID in lab.toml) is an
error naming the right file. ``.nerd/experiment.toml`` executor tables stay
permissive (older executor spellings still load there).

Executor fields split by owner:

* **shared** facts about a cluster and the lab's allocation (type, account,
  partition, preamble, resources, container runtime) live in ``lab.toml``
  or an experiment;
* **personal** facts about one person on one computer (the SSH alias, the
  NetID, their own ``/scratch`` folders) live in the user config.

``remote_base_dir`` and ``container_cache_dir`` may be either: the lab can
write ``/scratch/{user}/nerd-runs`` once for everyone, and a person can
override it. Whatever the user config may set (:data:`USER_EXECUTOR_FIELDS`)
beats the experiment and stays out of the cache hash.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional

from nerd.settings.errors import SettingsError
from nerd.specs.base import suggest

SHARED, PERSONAL, EITHER = "shared", "personal", "either"

#: Executor field -> (who sets it, meaning). The order is the display order.
EXECUTOR_FIELDS: Dict[str, tuple] = {
    "type": (SHARED, "local, slurm or ssh_slurm."),
    "preset": (SHARED, "A packaged preset (quest) that fills fields no layer sets."),
    "host": (EITHER, "OpenSSH Host alias for an ssh_slurm executor (from ~/.ssh/config)."),
    "netid": (PERSONAL, "Your login on the cluster; fills {user}."),
    "remote_base_dir": (EITHER, "Remote folder for task work directories; may use {user}."),
    "container_cache_dir": (EITHER, "Remote folder for container images; may use {user}."),
    "container_runtime": (SHARED, "Container runtime on the cluster (singularity, apptainer)."),
    "container_sif": (SHARED, "A prepared container image file to use instead of pulling."),
    "preamble": (SHARED, "Shell lines run before each job, e.g. 'module load ...'."),
    "account": (EITHER, "Slurm account (allocation)."),
    "partition": (SHARED, "Slurm partition."),
    "qos": (SHARED, "Slurm quality of service."),
    "constraint": (SHARED, "Slurm node constraint."),
    "time": (SHARED, "Default Slurm time limit (HH:MM:SS)."),
    "resources": (EITHER, "Slurm resources: account, partition, qos, constraint, time, cpus, memory."),
    "env": (SHARED, "Environment variables set for each job."),
    "stage_out": (SHARED, "Extra file patterns copied back from the cluster."),
    "shared_filesystem": (SHARED, "true when this computer and the cluster share a filesystem."),
    "ssh_options": (SHARED, "Extra OpenSSH options (credentials are rejected)."),
    "port": (SHARED, "SSH port, when the alias does not set one."),
}

#: Executor fields that are tables merged key by key across layers.
NESTED_EXECUTOR_FIELDS = ("resources", "env")

RESOURCE_KEYS = ("account", "partition", "qos", "constraint", "time", "cpus", "memory")

#: Fields a person may set for an executor in their user config: where their
#: work runs and on whose allocation, never what it computes. A person's
#: value beats the experiment's (re-running in a labmate's experiment must
#: use your SSH alias and /scratch without editing their experiment.toml), and
#: these fields never enter the cache hash, so two people running the same
#: analysis share one cache key.
USER_EXECUTOR_FIELDS = ("host", "netid", "remote_base_dir", "container_cache_dir",
                        "account", "resources")
#: Fields lab.toml may set: everything except what only a person knows.
LAB_EXECUTOR_FIELDS = tuple(name for name, (owner, _) in EXECUTOR_FIELDS.items()
                            if owner != PERSONAL)

#: Older spellings nerd still reads in experiment.toml, refused in new files.
EXECUTOR_RENAMED = {"runtime": "container_runtime", "options": "ssh_options"}

#: Keys that never belong in any nerd file.
CREDENTIAL_KEYS = ("password", "passphrase", "private_key", "identity_file", "key_file",
                   "token", "secret", "api_key", "access_key", "secret_key")


def check_keys(table: Mapping[str, Any], allowed: Iterable[str], where: str, *,
               hint: Optional[str] = None,
               renamed: Optional[Mapping[str, str]] = None,
               elsewhere: Optional[Mapping[str, str]] = None) -> None:
    """Raise SettingsError for the first unknown key in ``table``.

    ``elsewhere`` maps a key that is valid in another file to a sentence
    saying where it goes.
    """
    allowed = list(allowed)
    for raw_key in table:
        key = str(raw_key)
        if key in allowed:
            continue
        if any(part in key.lower() for part in ("password", "secret", "private_key")) \
                or key.lower() in CREDENTIAL_KEYS:
            raise SettingsError(
                "%s.%s: credentials never go in nerd files." % (where, key),
                hint="Use ~/.ssh/config and ssh-agent for SSH logins.")
        if renamed and key in renamed:
            raise SettingsError("%s: `%s` is spelled `%s` here." % (where, key, renamed[key]),
                                hint=hint)
        if elsewhere and key in elsewhere:
            raise SettingsError("%s: `%s` %s" % (where, key, elsewhere[key]), hint=hint)
        guess = suggest(key, allowed)
        if not guess:
            guess = " Known keys: %s." % ", ".join(allowed) if allowed else " This table takes no keys."
        raise SettingsError("%s: unknown key %r.%s" % (where, key, guess), hint=hint)


def require_table(value: Any, where: str, *, hint: Optional[str] = None) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SettingsError("%s must be a table." % where, hint=hint)
    return dict(value)


def require_string(value: Any, where: str, *, hint: Optional[str] = None,
                   allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise SettingsError("%s must be a non-empty string." % where, hint=hint)
    return value


def check_executor_table(table: Mapping[str, Any], allowed: Iterable[str], where: str, *,
                         hint: Optional[str] = None,
                         elsewhere: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Validate one executor table's keys and value types; return a copy."""
    table = require_table(table, where, hint=hint)
    check_keys(table, allowed, where, hint=hint, renamed=EXECUTOR_RENAMED, elsewhere=elsewhere)
    for key, value in table.items():
        here = "%s.%s" % (where, key)
        if key in ("type", "preset", "host", "netid", "remote_base_dir", "container_cache_dir",
                   "container_runtime", "container_sif", "account", "partition", "qos",
                   "constraint", "time", "ssh_options"):
            require_string(value, here, hint=hint)
        elif key == "preamble":
            if not (isinstance(value, str) or (
                    isinstance(value, list) and all(isinstance(item, str) for item in value))):
                raise SettingsError("%s must be a string or a list of strings." % here, hint=hint)
        elif key == "stage_out":
            if not (isinstance(value, list) and all(isinstance(item, str) for item in value)):
                raise SettingsError("%s must be a list of strings." % here, hint=hint)
        elif key == "shared_filesystem":
            if not isinstance(value, bool):
                raise SettingsError("%s must be true or false." % here, hint=hint)
        elif key == "port":
            if isinstance(value, bool) or not isinstance(value, int):
                raise SettingsError("%s must be an integer." % here, hint=hint)
        elif key == "resources":
            resources = require_table(value, here, hint=hint)
            check_keys(resources, RESOURCE_KEYS, here, hint=hint)
        elif key == "env":
            env = require_table(value, here, hint=hint)
            for name, item in env.items():
                if not isinstance(item, (str, int, float)) or isinstance(item, bool):
                    raise SettingsError("%s.%s must be a string or number." % (here, name), hint=hint)
    return table
