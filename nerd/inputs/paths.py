"""Local paths in the inputs store, relative to the experiment root.

An experiment lives in a synced folder (Dropbox) that each labmate sees at a
different place (``/Users/smf/...``, ``/Users/ekc/...``), so an absolute
path stored by the owner breaks on everyone else's computer. Local paths
(a local sample's ``fq_dir``, an NMR reaction's ``kinetic_data_dir``,
``mnova_analysis_dir`` and ``raw_fid_dir``, and each NMR trace file's
``path``) are therefore stored relative to the experiment root, marked
with the prefix ``experiment:``::

    experiment:../demo_data/probe_data

The relative part may climb out of the experiment with ``..``; it still
resolves wherever the experiment and its data sit in the same synced tree.
It is written with ``/`` on every system.

Only data on another drive or volume than the experiment (where a relative
path would not survive the move to another computer) is stored absolute,
as resolved, and the import warns ``path_not_portable``. Remote paths
(``fq_source`` ``remote_hpc:<executor>``) are stored as written and never
pass through here.

Readers call :func:`resolve_input_path` to get a usable path from either
form.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePath
from typing import Optional, Union

#: Marks a stored path as relative to the experiment root (the folder holding ``.nerd/``).
PROJECT_PREFIX = "experiment:"

PathLike = Union[str, "os.PathLike[str]"]


def _volume(path: Path) -> Optional[int]:
    """The device the path (or its nearest existing parent) is on; None when nothing exists."""
    for candidate in (path, *path.parents):
        try:
            return os.stat(candidate).st_dev
        except OSError:
            continue
    return None


def to_stored(resolved: PathLike, project_root: PathLike) -> Optional[str]:
    """``resolved`` (an absolute path) as the inputs store holds it, or None when
    it cannot be made relative to ``project_root`` (another drive or volume).

    The caller stores the absolute path then, with a ``path_not_portable`` warning.
    """
    target = Path(resolved)
    root = Path(project_root).expanduser().resolve()
    if not target.is_absolute():
        raise ValueError("%s is not an absolute path; resolve it by the path rule first." % target)
    volume, root_volume = _volume(target), _volume(root)
    if volume is not None and root_volume is not None and volume != root_volume:
        return None
    try:
        relative = os.path.relpath(target, root)
    except ValueError:  # Windows: another drive
        return None
    return PROJECT_PREFIX + PurePath(relative).as_posix()


def is_project_relative(stored: str) -> bool:
    return str(stored).startswith(PROJECT_PREFIX)


def resolve_input_path(project_root: PathLike, stored: str) -> Path:
    """A usable path for a local path the inputs store holds.

    ``experiment:<relative>`` resolves against ``project_root`` (the folder
    that holds ``.nerd/``, wherever this computer sees it); an absolute
    path (stored with a ``path_not_portable`` warning) is returned as it
    is. Anything else is not a local path the inputs store wrote.
    """
    text = str(stored)
    if text.startswith(PROJECT_PREFIX):
        relative = text[len(PROJECT_PREFIX):]
        root = Path(project_root).expanduser().resolve()
        # normpath, not resolve(): the folder may not exist on this computer
        # yet, and '..' should apply to the experiment's path as this computer sees it.
        return Path(os.path.normpath(root / relative))
    path = Path(text)
    if path.is_absolute():
        return path
    raise ValueError("%r is not a path the inputs store wrote: a local path is %s<relative> or "
                     "absolute. A remote fq_dir is used as written." % (text, PROJECT_PREFIX))


__all__ = ["PROJECT_PREFIX", "to_stored", "is_project_relative", "resolve_input_path"]
