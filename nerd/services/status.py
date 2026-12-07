"""The project at a glance: the status matrix and the store files (all read-only).

Behind ``nerd status`` and ``nerd db info|schema|summary|check``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from nerd.services.common import ProjectLike, open_reader, project_root


@dataclass
class ProjectStatus:
    """The status matrix (:class:`nerd.read.StatusMatrix`) of a project."""

    project_root: Path
    matrix: Any

    def to_dict(self) -> Dict[str, Any]:
        """The matrix's JSON (``nerd status --json``) with ``experiment_root``."""
        return dict(self.matrix.to_dict(), experiment_root=str(self.project_root))


def project_status(project: ProjectLike = None, *, groups: Optional[Sequence[str]] = None,
                   owner: Optional[str] = None) -> ProjectStatus:
    """Reaction groups by step and NMR reactions; ``owner`` counts only that person's results."""
    from nerd.read import Selection, status_matrix

    root, conn = open_reader(project)
    try:
        selection = Selection.of(owner=owner) if owner else None
        return ProjectStatus(root, status_matrix(conn, selection, groups=list(groups) if groups else None))
    finally:
        conn.close()


def store_info(path: Path, role: str) -> Dict[str, Any]:
    """One store file: path, role, owner, experiment_id, schema_version, nerd_version, created_at,
    size_bytes and rows (table -> count, non-empty tables only)."""
    from nerd.store.connect import open_store, read_meta

    conn = open_store(path, role, read_only=True)
    try:
        meta = read_meta(conn)
        tables = [str(row[0]) for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        counts = {name: conn.execute('SELECT COUNT(*) FROM "%s"' % name.replace('"', '""')).fetchone()[0]
                  for name in tables}
    finally:
        conn.close()
    return {
        "path": str(path), "role": meta.get("role"), "owner": meta.get("owner"),
        "experiment_id": meta.get("experiment_id"), "schema_version": meta.get("schema_version"),
        "nerd_version": meta.get("nerd_version"), "created_at": meta.get("created_at"),
        "size_bytes": path.stat().st_size, "rows": {name: count for name, count in counts.items() if count},
    }


def store_files(project: ProjectLike = None) -> Dict[str, Any]:
    """``nerd db info --json``: schema_version, experiment_root, files (:func:`store_info` each), skipped."""
    from nerd.read.files import project_files

    root = project_root(project)
    found = project_files(root)
    files = [store_info(found.inputs.path, "inputs")]
    files += [store_info(item.path, "results") for item in found.results]
    return {"schema_version": "2.0", "experiment_root": str(root), "files": files,
            "skipped": [item.to_dict() for item in found.skipped]}


def schema() -> Dict[str, Any]:
    """Store tables and the v_* views with column types, meaning and units (any project)."""
    from nerd.read import describe_schema

    return describe_schema()


def summary(project: ProjectLike = None) -> Dict[str, Any]:
    """Counts of inputs, results by step, status and owner, fits and tasks (``nerd db summary --json``)."""
    from nerd.read import summarize

    root, conn = open_reader(project)
    try:
        return dict(summarize(conn), experiment_root=str(root))
    finally:
        conn.close()


def check(project: ProjectLike = None):
    """Every reference between the store files, checked: a :class:`nerd.read.CheckReport`."""
    from nerd.read import check_references

    return check_references(project_root(project))


__all__ = ["ProjectStatus", "project_status", "store_info", "store_files", "schema", "summary", "check"]
