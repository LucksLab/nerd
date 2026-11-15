"""NERD: quantitative analysis of RNA reactivity, energetics and kinetics."""

from __future__ import annotations

from importlib import metadata as _metadata
from pathlib import Path as _Path


def _read_version() -> str:
    """Return the installed distribution version.

    ``pyproject.toml`` is the only place the version is written. An installed
    nerd (including an editable install) reports it through package metadata.
    A source checkout run without installing falls back to reading
    ``pyproject.toml`` directly.
    """
    try:
        return _metadata.version("nerd")
    except _metadata.PackageNotFoundError:
        pass
    pyproject = _Path(__file__).resolve().parent.parent / "pyproject.toml"
    try:
        import tomllib

        with pyproject.open("rb") as handle:
            project = tomllib.load(handle).get("project", {})
        if project.get("name") == "nerd" and project.get("version"):
            return str(project["version"])
    except (OSError, ValueError):
        pass
    return "0+unknown"


__version__ = _read_version()
