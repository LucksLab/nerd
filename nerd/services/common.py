"""What the services share: finding the project, opening a session or a reader, and plain values.

``project`` is always optional: a path (or a loaded
:class:`~nerd.project.ProjectConfig`), else the project containing
``config_path``, else the one containing the working directory (or
``$NERD_EXPERIMENT``), exactly as the CLI finds it. ``person`` defaults to
you (``nerd setup``'s NetID, else the login name).
"""

from __future__ import annotations

import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple, Union

from nerd.project import ProjectConfig, ProjectContext

PathLike = Union[str, os.PathLike]
ProjectLike = Union[PathLike, ProjectConfig, None]


def find_project(project: ProjectLike = None, *, config_path: Optional[PathLike] = None) -> ProjectConfig:
    """The project: ``project``, else the one containing ``config_path`` or the working directory.

    Raises :class:`~nerd.errors.ContextError` (with a hint) when there is none.
    """
    if isinstance(project, ProjectConfig):
        return project
    context = ProjectContext(project=Path(project) if project is not None else None)
    return context.resolve_project(config_path=Path(config_path) if config_path else None, required=True)


def project_root(project: ProjectLike = None, *, config_path: Optional[PathLike] = None) -> Path:
    return Path(find_project(project, config_path=config_path).root)


def open_session(project: ProjectLike = None, person: Optional[str] = None, *,
                 config_path: Optional[PathLike] = None):
    """A :class:`nerd.tasks.session.Session` for ``person`` in the project; close it when done."""
    from nerd.tasks.session import open_session as _open

    if isinstance(project, ProjectConfig):
        return _open(person=person, project_config=project)
    return _open(project, person, config_path=config_path)


def open_reader(project: ProjectLike = None) -> Tuple[Path, Any]:
    """(project root, a read-only reader over every store file); close the reader when done."""
    from nerd.read import open_project_reader

    root = project_root(project)
    return root, open_project_reader(root)


def names(values: Optional[Iterable[str]]) -> List[str]:
    """Names from repeated or comma-separated values, stripped, in order, each once."""
    found: List[str] = []
    for value in values or ():
        for part in str(value).split(","):
            text = part.strip()
            if text and text not in found:
                found.append(text)
    return found


def plain(value: Any) -> Any:
    """``value`` as JSON types: paths become strings, dataclasses and mappings dicts."""
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        return str(value)  # resolved config paths are str subclasses
    return value


__all__ = ["PathLike", "ProjectLike", "find_project", "project_root", "open_session", "open_reader", "names",
           "plain"]
