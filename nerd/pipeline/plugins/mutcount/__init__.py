from __future__ import annotations

from typing import Dict, Optional, Type

from .base import MutCountPlugin
from .shapemapper import ShapeMapperPlugin


#: Registered mut_count plugins by their one canonical name.
MUTCOUNT_PLUGINS: Dict[str, Type[MutCountPlugin]] = {"shapemapper": ShapeMapperPlugin}


def available_mutcount_plugins() -> Dict[str, Type[MutCountPlugin]]:
    return dict(MUTCOUNT_PLUGINS)


def load_mutcount_plugin(name: str, bin_path: Optional[str] = None, version: Optional[str] = None,
                         container_execution: Optional[Dict] = None) -> MutCountPlugin:
    key = (name or "").strip().lower()
    cls = MUTCOUNT_PLUGINS.get(key)
    if cls is None:
        raise ValueError("Unknown mut_count plugin: %s (available: %s)" % (
            name, ", ".join(sorted(MUTCOUNT_PLUGINS))))
    return cls(bin_path=bin_path, version=version, container_execution=container_execution)
