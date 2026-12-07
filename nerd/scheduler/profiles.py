"""Named executor profile loading, including legacy run configuration shims."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import shlex
from typing import Any, Dict, Optional


@dataclass
class ExecutorProfile:
    name: str
    executor_type: str
    options: Dict[str, Any] = field(default_factory=dict)


_TYPE_ALIASES = {
    "local": "local",
    "process": "local",
    "local_process": "local",
    "slurm": "slurm",
    "local_slurm": "slurm",
    "ssh_slurm": "ssh_slurm",
    "remote_slurm": "ssh_slurm",
}


def _ssh_host_override(profile_name: str) -> Optional[str]:
    """Return this computer's SSH alias override for a named profile.

    Executor profile names are stable project identifiers, while OpenSSH Host
    aliases are local workstation details.  A profile-specific environment
    variable wins over the single-profile convenience variable.
    """
    from nerd.settings.resolve import ssh_host_override

    found = ssh_host_override(profile_name, os.environ)
    return found[1] if found else None


def _apply_local_ssh_host(profile: ExecutorProfile) -> ExecutorProfile:
    if profile.executor_type == "ssh_slurm":
        override = _ssh_host_override(profile.name)
        if override:
            profile.options["host"] = override
    return profile


def _legacy_profile(cfg: Dict[str, Any]) -> ExecutorProfile:
    run = cfg.get("run", {}) or {}
    backend = str(run.get("backend", "local")).lower()
    remote = run.get("remote") or run.get("slurm") or run.get("ssh") or {}
    slurm = remote.get("slurm_config") or run.get("slurm_config") or {}
    ssh = remote.get("ssh") or {}
    options = dict(slurm)
    if remote.get("remote_base_dir"):
        options["remote_base_dir"] = remote["remote_base_dir"]
    if remote.get("preamble"):
        options["preamble"] = remote["preamble"]
    if remote.get("stage_out"):
        options["stage_out"] = remote["stage_out"]
    options.update({key: value for key, value in ssh.items() if value not in (None, "")})
    if backend in {"slurm"} and not ssh.get("host"):
        executor_type = "slurm"
    elif backend in {"slurm", "remote_slurm", "ssh", "remote"}:
        executor_type = "ssh_slurm"
    else:
        executor_type = "local"
    return _apply_local_ssh_host(ExecutorProfile(
        name=backend or "local", executor_type=executor_type, options=options,
    ))


def _with_preset(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Fill fields a profile leaves unset from the packaged preset it names.

    Project and lab executors arrive already merged (see nerd.settings);
    this covers an executor defined only in an analysis YAML.
    """
    if not raw.get("preset"):
        return raw
    from nerd.settings.presets import preset

    merged = preset(str(raw["preset"]), "executors.preset")
    for key, value in raw.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def _fill_user(profile: ExecutorProfile) -> ExecutorProfile:
    """Replace ``{user}`` in the profile's options with this person's NetID.

    nerd fills it in itself rather than relying on the remote shell: remote
    paths are passed through shlex.quote, so ``$USER`` would never expand.
    """
    from nerd.settings.resolve import fill_executor_options

    profile.options = fill_executor_options(profile.name, profile.options)
    return profile


def load_executor_profile(
    cfg: Dict[str, Any], requested: Optional[str] = None, *, fill_user: bool = True,
) -> ExecutorProfile:
    """Resolve a named profile, falling back to the existing ``run.backend`` shape.

    ``fill_user=False`` checks a profile without resolving ``{user}`` (no
    user config read, no ``ssh -G``); use it to validate profiles that may
    never run.
    """
    run = cfg.get("run", {}) or {}
    name = requested or run.get("executor") or run.get("executor_profile")
    profiles = cfg.get("executors") or run.get("executors") or {}
    if name:
        if name not in profiles:
            if name in _TYPE_ALIASES:
                return ExecutorProfile(name=name, executor_type=_TYPE_ALIASES[name])
            raise ValueError("Executor profile '%s' is not defined." % name)
        raw = profiles[name] or {}
        if isinstance(raw, str):
            raw = {"type": raw}
        raw = _with_preset(dict(raw))
        executor_type = _TYPE_ALIASES.get(str(raw.get("type", name)).lower())
        if executor_type is None:
            raise ValueError("Executor profile '%s' has unknown type '%s'." % (name, raw.get("type")))
        profile = _apply_local_ssh_host(ExecutorProfile(
            name=str(name), executor_type=executor_type,
            # preset and netid steer settings resolution; executors never read them.
            options={k: v for k, v in raw.items() if k not in ("type", "preset", "netid")},
        ))
        if fill_user:
            _fill_user(profile)
        _validate_ssh_auth(profile)
        return profile
    profile = _legacy_profile(cfg)
    if fill_user:
        _fill_user(profile)
    _validate_ssh_auth(profile)
    return profile


def _validate_ssh_auth(profile: ExecutorProfile) -> None:
    if profile.executor_type != "ssh_slurm":
        return
    forbidden = {"password", "private_key", "identity_file", "key_file"}
    supplied = forbidden.intersection(profile.options)
    options = str(profile.options.get("ssh_options") or profile.options.get("options") or "")
    tokens = shlex.split(options)
    if supplied or "-i" in tokens or any(token.lower().startswith("identityfile=") for token in tokens):
        raise ValueError(
            "SSH credentials must not be stored in a NERD profile; use OpenSSH config and ssh-agent."
        )


def profile_resources(profile: ExecutorProfile, run: Dict[str, Any]) -> Dict[str, Any]:
    """Combine task defaults and scheduler profile resource settings."""
    resources = dict(profile.options.get("resources") or {})
    for key in ("partition", "account", "qos", "constraint", "time"):
        if key in profile.options and key not in resources:
            resources[key] = profile.options[key]
    resources.setdefault("time", run.get("time", "02:00:00"))
    resources.setdefault("cpus", run.get("threads", 8))
    resources.setdefault("memory", run.get("mem_gb", 32))
    return resources
