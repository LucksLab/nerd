"""The old web UI's session: the experiment's sample draft, held in memory.

The draft itself -- its file (``.nerd/sample-draft.json``), its revision and
every step that changes it -- is :class:`nerd.services.draft.Draft`, which
the web API and the terminal wizard share. :class:`Session` adds what the
old web UI (``nerd webui create``) needs: connecting to an experiment folder
and saving after each change.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from nerd.project import LEGACY_PROJECT_FILE, legacy_project_error, load_project, project_file_for
from nerd.services.draft import DRAFT_FILENAME, DRAFT_VERSION, LEGACY_DRAFT_FILENAME, Draft, _read_payload

__all__ = ["Session", "DRAFT_FILENAME", "DRAFT_VERSION", "LEGACY_DRAFT_FILENAME"]


class Session(Draft):
    def __init__(self) -> None:
        super().__init__()
        #: The experiment's inputs store (.nerd/inputs.sqlite); read-only here.
        self.inputs_store: Optional[Path] = None
        self.output_dir: Optional[Path] = None

    # ---- lifecycle ----

    @property
    def project_dir(self) -> Optional[Path]:
        return self.root

    @property
    def connected(self) -> bool:
        return self.root is not None

    def connect(self, project_dir: str, label: str, *, read_only: bool = False) -> Dict[str, Any]:
        """Open an experiment: its inputs store and lab registry become the catalog.

        Nothing here writes a store; the create workspace imports through
        the create task (`nerd create samples`' code). ``read_only`` is kept
        for the callers' sake: every mode reads the stores the same way.
        """
        from nerd.store.connect import refuse_legacy_project

        requested = Path(project_dir).expanduser()
        marker = project_file_for(requested, require=False)
        if not marker.is_file():
            if (marker.parent / LEGACY_PROJECT_FILE.name).is_file():
                raise legacy_project_error(marker.parent.parent)
            raise ValueError("No nerd experiment at %s; create one with `nerd experiment new`." % requested)
        project_config = load_project(marker)
        refuse_legacy_project(project_config.root, project_config.database)

        self.label = label or "sample_import"
        self.open(project_config)
        self.inputs_store = project_config.inputs_store
        self.output_dir = project_config.output_dir
        restored = bool(self.sheet.rows or any(self.catalog.staged.values()))
        return {
            "experiment_dir": str(project_config.root),
            "experiment_name": project_config.name,
            "experiment_file": str(project_config.source_path),
            "inputs_store": str(self.inputs_store),
            "output_dir": str(self.output_dir),
            "is_new_store": not self.inputs_store.is_file(),
            "restored_draft": restored,
            "db_entity_counts": {key: len(value) for key, value in self.catalog.db.items()},
        }

    # ---- persistence ----

    @property
    def draft_path(self) -> Optional[Path]:
        return self.path

    def _draft_candidates(self) -> List[Path]:
        if self.root is None:
            return []
        return [self.root / ".nerd" / DRAFT_FILENAME, self.root / LEGACY_DRAFT_FILENAME]

    def save_draft(self) -> None:
        """Save after a change (the experiment owner only); refused when the draft changed elsewhere."""
        if self.root is not None:
            self.save()

    def load_draft(self) -> bool:
        payload = _read_payload(self.root) if self.root is not None else None
        return self.restore(payload) if payload is not None else False
