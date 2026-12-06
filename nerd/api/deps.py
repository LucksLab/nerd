"""Shared route dependencies: which experiment ``{e}`` is, and who is asking.

``{e}`` in a path is an experiment's ``exp_`` ID. The API serves the
experiments the person has opened (``[[recent_experiments]]`` in the user
config, which ``nerd experiment new|open`` and the UI's open action fill).
A path is never taken from the URL, so the API only reaches folders the
person opened themselves.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from nerd.errors import NerdUserError


class NotFoundError(NerdUserError):
    """No such experiment, result, task or draft (HTTP 404)."""


class ConflictError(NerdUserError):
    """The request is based on a stale state, e.g. an old draft revision (HTTP 409)."""


def known_experiments() -> Dict[str, Path]:
    """exp_ ID -> folder, for the experiments in the user config that still exist."""
    from nerd.services.projects import project_list

    found: Dict[str, Path] = {}
    for entry in project_list().get("experiments", []):
        exp_id: Optional[str] = entry.get("experiment_id")
        if exp_id and entry.get("exists"):
            found.setdefault(exp_id, Path(entry["path"]))
    return found


def experiment_root(e: str) -> Path:
    """The folder of experiment ``e`` (an ``exp_`` ID), or NotFoundError."""
    root = known_experiments().get(e)
    if root is None:
        raise NotFoundError(
            "No open experiment has the ID %s." % e,
            hint="Open it once with `nerd experiment open PATH` (or from Home), then retry.")
    return root


def current_person() -> str:
    """The NetID of the person running the server (see nerd.services.projects)."""
    from nerd.services.projects import current_person as person

    return person()
