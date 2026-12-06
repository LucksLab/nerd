"""Session state: everything the user has built, and its persistence.

The draft file holds the whole session -- rows *and* staged entities *and*
the pattern -- so a server restart or browser refresh loses nothing. (An
earlier design persisted only rows, which meant half your work survived a
restart and half silently vanished.)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from nerd.project import (
    LEGACY_PROJECT_FILE, ProjectConfig, legacy_project_error, load_project, project_file_for,
)

from .catalog import EntityCatalog
from .groups import GroupSet
from .model import Sheet
from .pattern import TokenRegistry

DRAFT_FILENAME = "sample-draft.json"
LEGACY_DRAFT_FILENAME = ".nerd_sample_draft.json"
DRAFT_VERSION = 3


class Session:
    def __init__(self) -> None:
        self.project_dir: Optional[Path] = None
        self.project_config: Optional[ProjectConfig] = None
        #: The experiment's inputs store (.nerd/inputs.sqlite); read-only here.
        self.inputs_store: Optional[Path] = None
        self.output_dir: Optional[Path] = None
        self.label: str = "sample_import"
        self.sheet: Sheet = Sheet()
        self.catalog: EntityCatalog = EntityCatalog()
        self.groups: GroupSet = GroupSet()
        self.registry: TokenRegistry = TokenRegistry.load()
        self.pattern: str = ""
        self.fq_dir: str = ""
        self.fq_source: str = "local"
        #: What the last Generate wrote (export()'s result); the web UI imports its configs.
        self.last_export: Optional[Dict[str, Any]] = None

    # ---- lifecycle ----

    @property
    def connected(self) -> bool:
        return self.project_dir is not None

    def connect(
        self,
        project_dir: str,
        label: str,
        *,
        read_only: bool = False,
    ) -> Dict[str, Any]:
        """Open an experiment: its inputs store and lab registry become the catalog.

        Nothing here writes a store; the create workspace imports through
        the create task (`nerd create samples`' code). ``read_only`` is kept
        for the callers' sake: every mode reads the stores the same way.
        """
        from nerd.samples.check import project_catalog
        from nerd.store.connect import refuse_legacy_project

        requested = Path(project_dir).expanduser()
        marker = project_file_for(requested, require=False)
        if not marker.is_file():
            if (marker.parent / LEGACY_PROJECT_FILE.name).is_file():
                raise legacy_project_error(marker.parent.parent)
            raise ValueError("No nerd experiment at %s; create one with `nerd experiment new`." % requested)
        project_config = load_project(marker)
        project = project_config.root
        refuse_legacy_project(project, project_config.database)

        self.project_dir = project
        self.project_config = project_config
        self.inputs_store = project_config.inputs_store
        self.output_dir = project_config.output_dir
        self.label = label or "sample_import"
        self.catalog = project_catalog(project_config)
        self.sheet = Sheet()
        self.groups = GroupSet()
        self.pattern = ""
        self.fq_dir = ""
        self.fq_source = "local"
        self.last_export = None

        restored = self.load_draft()

        return {
            "experiment_dir": str(project),
            "experiment_name": project_config.name,
            "experiment_file": str(project_config.source_path),
            "inputs_store": str(self.inputs_store),
            "output_dir": str(self.output_dir),
            "is_new_store": not self.inputs_store.is_file(),
            "restored_draft": restored,
            "db_entity_counts": {
                key: len(value) for key, value in self.catalog.db.items()
            },
        }

    def refresh_catalog(self) -> None:
        """Re-read the inputs store and lab entities, keeping staged ones."""
        from nerd.samples.check import project_catalog

        staged = self.catalog.staged
        self.catalog = project_catalog(self.project_config)
        self.catalog.staged = staged

    # ---- persistence ----

    @property
    def draft_path(self) -> Optional[Path]:
        if self.project_dir is None:
            return None
        if self.project_config is not None:
            return self.project_dir / ".nerd" / DRAFT_FILENAME
        return self.project_dir / LEGACY_DRAFT_FILENAME

    def _draft_candidates(self) -> List[Path]:
        primary = self.draft_path
        if primary is None:
            return []
        candidates = [primary]
        legacy = self.project_dir / LEGACY_DRAFT_FILENAME
        if legacy not in candidates:
            candidates.append(legacy)
        return candidates

    def save_draft(self) -> None:
        path = self.draft_path
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": DRAFT_VERSION,
            "label": self.label,
            "pattern": self.pattern,
            "fq_dir": self.fq_dir,
            "fq_source": self.fq_source,
            "sheet": self.sheet.to_dict(),
            "catalog": self.catalog.to_dict(),
            "groups": self.groups.to_dict(),
        }
        path.write_text(json.dumps(payload, indent=2, default=str))

    def load_draft(self) -> bool:
        path = next((item for item in self._draft_candidates() if item.is_file()), None)
        if path is None:
            return False
        try:
            payload = json.loads(path.read_text())
        except (ValueError, OSError):
            return False
        if int(payload.get("version", 1)) != DRAFT_VERSION:
            return False
        self.pattern = payload.get("pattern", "") or ""
        self.fq_dir = payload.get("fq_dir", "") or ""
        self.fq_source = payload.get("fq_source", "local") or "local"
        self.label = payload.get("label") or self.label
        self.sheet = Sheet.from_dict(payload.get("sheet") or {})
        self.catalog.load_staged(payload.get("catalog") or {})
        self.groups = GroupSet.from_dict(payload.get("groups") or {})
        return bool(self.sheet.rows or any(self.catalog.staged.values()))
