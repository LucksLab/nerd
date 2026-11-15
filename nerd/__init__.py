"""NERD: quantitative analysis of RNA reactivity, energetics and kinetics."""

from __future__ import annotations

from importlib import metadata as _metadata
from pathlib import Path as _Path


def _read_version() -> str:
    """Return nerd's version.

    ``pyproject.toml`` is the only place the version is written. A source
    checkout (pyproject.toml next to the package) reads it directly, so a
    worktree reports its own version even when another checkout is installed;
    an installed wheel reports its package metadata.
    """
    pyproject = _Path(__file__).resolve().parent.parent / "pyproject.toml"
    try:
        import tomllib

        with pyproject.open("rb") as handle:
            project = tomllib.load(handle).get("project", {})
        if project.get("name") == "nerd" and project.get("version"):
            return str(project["version"])
    except (OSError, ValueError):
        pass
    try:
        return _metadata.version("nerd")
    except _metadata.PackageNotFoundError:
        return "0+unknown"


__version__ = _read_version()
