"""Who runs a task, in which experiment: the stores a task reads and writes.

A :class:`Session` names the experiment root, the person running the task
(their results file is where results and task records go), the experiment
owner (the only person who writes the inputs store) and the experiment ID.
:func:`open_session` finds them: the experiment from
``.nerd/experiment.toml`` (found from the config, or given), the person
from the user config (``nerd setup``; your OS login until then, as for
``nerd init``), and the ID from the experiment file or, when it has none,
from its inputs store.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from nerd.errors import ConfigError
from nerd.project import ProjectConfig, ProjectContext
from nerd.steps.stores import Workspace, inputs_path, results_path
from nerd.store import schema
from nerd.store.connect import open_store, read_meta, refuse_legacy_project
from nerd.store.errors import StoreError
from nerd.tasks.records import StoreTaskRecords

PathLike = Union[str, os.PathLike]


@dataclass
class Session:
    """One person working in one experiment."""

    root: Path
    person: str
    owner: str
    project_uuid: str
    project: Optional[ProjectConfig] = None
    lease_options: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        self.person = schema.person_id(self.person)
        self.owner = schema.person_id(self.owner)
        self._workspace: Optional[Workspace] = None
        self._records: Dict[str, StoreTaskRecords] = {}

    @property
    def is_owner(self) -> bool:
        return self.person == self.owner

    @property
    def inputs_store(self) -> Path:
        return inputs_path(self.root)

    @property
    def results_store(self) -> Path:
        return results_path(self.root, self.person)

    def workspace(self) -> Workspace:
        """The steps' view of the experiment (inputs and every results file read-only)."""
        if self._workspace is None:
            if not self.inputs_store.is_file():
                raise ConfigError("Experiment %s has no inputs yet (%s does not exist)." % (self.root, self.inputs_store),
                                  hint="Import samples or NMR reactions with the create task first.")
            self._workspace = Workspace(self.root, self.person, project_uuid=self.project_uuid,
                                        lease_options=self.lease_options)
        return self._workspace

    def records(self, role: str = "results") -> StoreTaskRecords:
        """Task records in this person's results file, or (``inputs``) in the inputs store."""
        if role not in self._records:
            if role == "inputs":
                self._records[role] = StoreTaskRecords(self.inputs_store, "inputs", self.owner, self.project_uuid,
                                                       lease_options=self.lease_options)
            elif role == "results":
                self._records[role] = StoreTaskRecords(self.results_store, "results", self.person,
                                                       self.project_uuid, lease_options=self.lease_options)
            else:
                raise ValueError("Tasks are recorded in the inputs or a results store, not %r." % role)
        return self._records[role]

    def refresh(self) -> None:
        """Forget open connections, so the next read sees files created meanwhile."""
        if self._workspace is not None:
            self._workspace.close()
            self._workspace = None

    def close(self) -> None:
        self.refresh()
        for records in self._records.values():
            records.close()
        self._records.clear()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _uuid_from_inputs(root: Path) -> Optional[str]:
    path = inputs_path(root)
    if not path.is_file():
        return None
    try:
        conn = open_store(path, "inputs", read_only=True)
    except StoreError:
        return None
    try:
        return read_meta(conn).get("experiment_id")
    finally:
        conn.close()


def _owner_from_inputs(root: Path) -> Optional[str]:
    path = inputs_path(root)
    if not path.is_file():
        return None
    try:
        conn = open_store(path, "inputs", read_only=True)
    except StoreError:
        return None
    try:
        return read_meta(conn).get("owner")
    finally:
        conn.close()


def open_session(
    project: Optional[PathLike] = None,
    person: Optional[str] = None,
    *,
    config_path: Optional[PathLike] = None,
    project_config: Optional[ProjectConfig] = None,
    lease_options: Optional[Mapping[str, Any]] = None,
) -> Session:
    """The session for ``person`` (default: you, from ``nerd setup``) in an experiment.

    The experiment is ``project_config``, else the one at ``project``, else the
    one containing ``config_path`` (or the working directory).
    """
    loaded = project_config
    if loaded is None:
        context = ProjectContext(project=Path(project) if project is not None else None)
        loaded = context.resolve_project(config_path=Path(config_path) if config_path else None, required=True)
    root = Path(loaded.root)
    # A 0.2 project (its database, no inputs store) is refused, never migrated.
    refuse_legacy_project(root, getattr(loaded, "database", None))
    if person is None:
        from nerd.settings.services import current_person

        person = current_person()
    owner = loaded.owner or _owner_from_inputs(root)
    if not owner:
        raise ConfigError("Experiment %s names no owner, so nerd cannot tell who writes its inputs." % root,
                          hint="Add owner = \"<netid>\" under [experiment] in .nerd/experiment.toml.")
    project_uuid = loaded.project_uuid or _uuid_from_inputs(root)
    if not project_uuid:
        raise ConfigError("Experiment %s has no experiment_id, so its stores cannot be created." % root,
                          hint="Add experiment_id under [experiment] in .nerd/experiment.toml (nerd init writes one).")
    return Session(root, person, owner, project_uuid, project=loaded, lease_options=dict(lease_options or {}))


__all__ = ["Session", "open_session"]
