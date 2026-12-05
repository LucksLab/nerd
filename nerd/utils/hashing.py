# nerd/utils/hashing.py
"""
Utilities for generating consistent hashes from configurations.
"""

import json
import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def without_personal_fields(hash_data: Any) -> Any:
    """``hash_data`` without the executor fields one person sets for themselves.

    The SSH alias, NetID, /scratch folders, account and resources say where
    and on whose allocation work runs, not what it computes, and they differ
    between labmates (and between a literal project value and a user-config
    override). Dropping them, filled or not, from every executor table
    (``executors`` and ``run.executors``) lets two people running the same
    analysis share one cache key. Every signature goes through here,
    including per-unit configs.
    """
    from nerd.settings.schema import USER_EXECUTOR_FIELDS

    def strip_profiles(profiles: Any) -> Any:
        if not isinstance(profiles, dict):
            return profiles
        return {name: ({key: value for key, value in profile.items()
                        if key not in USER_EXECUTOR_FIELDS}
                       if isinstance(profile, dict) else profile)
                for name, profile in profiles.items()}

    if not isinstance(hash_data, dict):
        return hash_data
    data = dict(hash_data)
    if "executors" in data:
        data["executors"] = strip_profiles(data["executors"])
    run = data.get("run")
    if isinstance(run, dict) and "executors" in run:
        data["run"] = dict(run, executors=strip_profiles(run["executors"]))
    return data


def config_hash(cfg: Dict[str, Any], length: int = 7) -> str:
    """
    Creates a short, deterministic hash from a configuration dictionary.

    Args:
        cfg: The configuration dictionary.
        length: The desired length of the hash.

    Returns:
        A hexadecimal hash string.
    """
    # Convert the dict to a sorted JSON string to ensure consistency
    # Runtime path normalization must not invalidate cache identities for an
    # otherwise unchanged YAML file.
    hash_data = without_personal_fields(getattr(cfg, "hash_data", cfg))
    config_string = json.dumps(hash_data, sort_keys=True, ensure_ascii=True)
    
    # Use SHA256 for hashing
    sha256 = hashlib.sha256(config_string.encode('utf-8')).hexdigest()
    
    # Truncate to the desired length
    return sha256[:length]


def cache_key(cfg: Dict[str, Any], fingerprint: Optional[str] = None, length: int = 64) -> str:
    """The task signature: hash(config + input fingerprint).

    Without a fingerprint this equals ``config_hash(cfg)``, so tasks that read
    no database rows keep their existing cache identity.
    """
    if not fingerprint:
        return config_hash(cfg, length=length)
    combined = config_hash(cfg, length=64) + ":" + str(fingerprint)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:length]


class Fingerprint:
    """Incremental, order-sensitive hash of input rows and files."""

    def __init__(self, kind: str) -> None:
        self._sha = hashlib.sha256(kind.encode("utf-8"))

    def add(self, *values: Any) -> "Fingerprint":
        self._sha.update(json.dumps(values, sort_keys=True, default=str).encode("utf-8"))
        self._sha.update(b"\n")
        return self

    def add_rows(self, rows: Iterable[Any]) -> "Fingerprint":
        for row in rows:
            self.add(*tuple(row))
        return self

    def add_file(self, path: Any) -> "Fingerprint":
        """Hash a file's bytes; a missing file contributes its path only."""
        target = Path(str(path)).expanduser()
        try:
            with target.open("rb") as handle:
                digest = hashlib.sha256()
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            return self.add("file", str(target), digest.hexdigest())
        except OSError:
            return self.add("missing-file", str(target))

    def hexdigest(self) -> str:
        return self._sha.hexdigest()
