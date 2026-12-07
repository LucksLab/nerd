"""Which store files a reader opens.

A project's files are its owner's inputs store (``.nerd/inputs.sqlite``)
and one results file per person (``.nerd/results/<netid>.sqlite``).
:func:`project_files` lists them with the steps' rule for which results
files count (:class:`nerd.steps.stores.ResultsFiles`): a file is read only
when it is a results store of the project and its name matches its owner,
so a Dropbox "conflicted copy" or a stray copy is skipped instead of
showing every result twice. The rule is repeated here, not imported,
because importing ``nerd.steps`` loads the fitting engines (over a second);
tests/test_read_files.py pins the two to the same answer.

Every file is described by a :class:`StoreFile` (path, role, owner,
project). A reader takes any list of them, so the lab's saved results (A6:
``<lab>/saved/<netid>/<result_id>.sqlite``, role ``saved``) are added the
same way: list them as ``StoreFile`` records with :func:`store_file` and
pass them to :func:`nerd.read.reader.open_reader` with the project's.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

from nerd.store import schema
from nerd.store.connect import open_store, read_meta
from nerd.store.errors import StoreError

PathLike = Union[str, os.PathLike]

NERD_DIR = ".nerd"
INPUTS_FILE = "inputs.sqlite"
RESULTS_DIR = "results"

#: Roles whose files hold inputs (registry copies, samples, groups, NMR reactions).
INPUT_ROLES = ("inputs", "saved")
#: Roles whose files hold results; a result's ``source`` in the views is its file's role.
RESULT_ROLES = ("results", "saved")


@dataclass(frozen=True)
class StoreFile:
    """One store a reader opens."""

    path: Path
    role: str
    owner: str
    project_uuid: Optional[str]

    def to_dict(self) -> Dict[str, Optional[str]]:
        return {"path": str(self.path), "role": self.role, "owner": self.owner,
                "experiment_id": self.project_uuid}


@dataclass(frozen=True)
class SkippedFile:
    """A file in a results folder that is not read, and why."""

    path: Path
    reason: str

    def to_dict(self) -> Dict[str, str]:
        return {"path": str(self.path), "reason": self.reason}


@dataclass
class ProjectFiles:
    """A project's stores: its inputs, everyone's results, and the files skipped."""

    root: Path
    inputs: StoreFile
    results: List[StoreFile] = field(default_factory=list)
    skipped: List[SkippedFile] = field(default_factory=list)

    @property
    def project_uuid(self) -> Optional[str]:
        return self.inputs.project_uuid

    @property
    def files(self) -> List[StoreFile]:
        """The inputs store first, then the results files in path order."""
        return [self.inputs] + list(self.results)


def store_file(path: PathLike, role: str, *, project_uuid: Optional[str] = None) -> StoreFile:
    """Check a store (role, schema, project) without writing it, and describe it.

    Raises :class:`~nerd.store.errors.StoreError` (or a subclass) when the
    file is not a store of ``role`` for ``project_uuid``.
    """
    path = Path(path)
    conn = open_store(path, role, read_only=True, project_uuid=project_uuid)
    try:
        meta = read_meta(conn)
    finally:
        conn.close()
    return StoreFile(path=path.resolve(), role=role, owner=str(meta.get("owner") or ""),
                     project_uuid=meta.get("experiment_id"))


def inputs_path(project: PathLike) -> Path:
    """``<project>/.nerd/inputs.sqlite`` (as :func:`nerd.steps.stores.inputs_path`)."""
    return Path(project) / NERD_DIR / INPUTS_FILE


def results_dir(project: PathLike) -> Path:
    """``<project>/.nerd/results`` (as :func:`nerd.steps.stores.results_dir`)."""
    return Path(project) / NERD_DIR / RESULTS_DIR


def netid_of(person: str) -> str:
    """``ekc`` for ``ekc`` or ``ppl_ekc`` (as :func:`nerd.steps.stores.netid_of`)."""
    return schema.person_id(person).split("_", 1)[1]


def results_file(path: Path, project_uuid: Optional[str]) -> Union[StoreFile, SkippedFile]:
    """A results file of the project, or why it is not read."""
    try:
        found = store_file(path, "results", project_uuid=project_uuid)
    except StoreError as exc:
        return SkippedFile(path.resolve(), str(exc))
    netid = netid_of(found.owner or "unknown")
    if path.name != "%s.sqlite" % netid:
        return SkippedFile(path.resolve(), "it belongs to %s, whose results file is %s.sqlite; it is probably a "
                                           "sync copy." % (found.owner, netid))
    return found


def project_files(project_root: PathLike, *, owners: Optional[Iterable[str]] = None) -> ProjectFiles:
    """The inputs store and every results file of the project at ``project_root``.

    ``owners`` (NetIDs or people IDs) keeps only those people's results
    files. Skipped files are listed with a reason, never raised; a missing
    or wrong inputs store raises :class:`~nerd.store.errors.StoreError`.
    """
    root = Path(project_root).expanduser().resolve()
    path = inputs_path(root)
    if not path.exists():
        from nerd.store.connect import refuse_legacy_project

        refuse_legacy_project(root)
        raise StoreError("No inputs store at %s; is %s a nerd 0.3 experiment?" % (path, root),
                         hint="Open the folder that holds .nerd/, or create the experiment with 'nerd experiment new'.")
    inputs = store_file(path, "inputs")
    wanted = {schema.person_id(owner) for owner in owners} if owners is not None else None
    results: List[StoreFile] = []
    skipped: List[SkippedFile] = []
    folder = results_dir(root)
    for candidate in sorted(folder.glob("*.sqlite")) if folder.is_dir() else []:
        found = results_file(candidate, inputs.project_uuid)
        if isinstance(found, SkippedFile):
            skipped.append(found)
        elif wanted is None or found.owner in wanted:
            results.append(found)
    return ProjectFiles(root=root, inputs=inputs, results=results, skipped=skipped)


__all__ = ["StoreFile", "SkippedFile", "ProjectFiles", "store_file", "results_file", "project_files",
           "inputs_path", "results_dir", "netid_of", "INPUT_ROLES", "RESULT_ROLES"]
