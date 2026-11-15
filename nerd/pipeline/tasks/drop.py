"""
Task for marking sequencing samples as dropped based on a configuration file.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from nerd.utils.config import require_file, resolve_relative
from nerd.utils.logging import get_logger

from .base import Selection, Task, TaskContext, TaskScope

log = get_logger(__name__)


class DropTask(Task):
    """
    Marks sequencing samples with the `to_drop` flag.
    """

    name = "drop"
    scope_kind = "global"

    _DEFAULT_FLAG = 1
    _MISSING_POLICIES = {"warn", "error", "ignore"}

    def prepare(self, cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if self.name not in cfg:
            raise ValueError("Configuration must contain a 'drop' section.")

        block = dict(cfg[self.name])
        drop_flag = self._normalize_flag(block.get("to_drop", self._DEFAULT_FLAG))
        missing_policy = str(block.get("on_missing", "warn")).strip().lower()
        if missing_policy not in self._MISSING_POLICIES:
            raise ValueError("drop.on_missing must be one of: warn, error, ignore.")

        sample_names: List[str] = []
        sample_names.extend(self._normalize_samples(block.get("samples")))

        yaml_sources = block.get("samples_file")
        if yaml_sources:
            if isinstance(yaml_sources, (str, Path)):
                sources_iter = [yaml_sources]
            elif isinstance(yaml_sources, (list, tuple, set)):
                sources_iter = list(yaml_sources)
            else:
                raise TypeError("drop.samples_file must be a path or list of paths.")

            for raw_path in sources_iter:
                path = require_file(
                    resolve_relative(raw_path, getattr(cfg, "source_path", None)),
                    "Samples config for drop",
                )
                loaded = self._load_samples_from_yaml(path)
                sample_names.extend(loaded)

        unique_samples = self._unique_preserve_order(sample_names)
        if not unique_samples:
            raise ValueError("drop task did not resolve any sample names to update.")

        inputs = {
            "sample_names": unique_samples,
            "to_drop": drop_flag,
            "missing_policy": missing_policy,
            "replace_selection": self._normalize_bool(block.get("replace_selection", False)),
        }
        return inputs, {}

    def command(self, ctx: TaskContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Optional[str]:
        return None

    def consume_outputs(
        self,
        ctx: TaskContext,
        inputs: Dict[str, Any],
        params: Dict[str, Any],
        run_dir: Path,
        task_id: Optional[int] = None,
    ):
        sample_names = list(inputs.get("sample_names") or [])
        drop_flag = int(inputs.get("to_drop", self._DEFAULT_FLAG))
        missing_policy = str(inputs.get("missing_policy", "warn"))
        replace_selection = bool(inputs.get("replace_selection", False))

        if not sample_names:
            log.warning("No sample names provided to drop task; nothing to update.")
            return

        provided_set = set(sample_names)
        found: List[str] = []
        marked: List[str] = []
        missing: List[str] = []
        to_change: List[str] = []
        undropped_changed: List[str] = []

        # Check everything first; nothing is written until the checks pass.
        try:
            for name in sample_names:
                row = ctx.db.execute(
                    "SELECT to_drop FROM sequencing_samples WHERE sample_name = ?",
                    (name,),
                ).fetchone()
                if row is None:
                    missing.append(name)
                    continue
                found.append(name)
                if int(row["to_drop"]) != drop_flag:
                    to_change.append(name)
                if drop_flag == 1:
                    marked.append(name)
            # By default only the listed samples change. Resetting every unlisted
            # sample to to_drop=0 requires an explicit replace_selection: true.
            if replace_selection:
                for row in ctx.db.execute(
                    "SELECT sample_name, to_drop FROM sequencing_samples"
                ).fetchall():
                    if row["sample_name"] not in provided_set and int(row["to_drop"]) != 0:
                        undropped_changed.append(row["sample_name"])
        except sqlite3.Error as exc:
            log.exception("Failed to read sequencing_samples.to_drop: %s", exc)
            raise

        missing_msg = None
        if missing:
            preview = ", ".join(missing[:10])
            missing_msg = (
                f"{len(missing)} sample(s) not found in sequencing_samples. "
                f"First entries: {preview}"
            )
            if missing_policy == "error":
                raise RuntimeError(missing_msg + " No samples were changed.")

        try:
            with ctx.db:  # type: ignore[arg-type]  # one transaction for all writes
                ctx.db.executemany(
                    "UPDATE sequencing_samples SET to_drop = ? WHERE sample_name = ?",
                    [(drop_flag, name) for name in to_change],
                )
                ctx.db.executemany(
                    "UPDATE sequencing_samples SET to_drop = 0 WHERE sample_name = ?",
                    [(name,) for name in undropped_changed],
                )
        except sqlite3.Error as exc:
            log.exception("Failed to update sequencing_samples.to_drop: %s", exc)
            raise
        changed_count = len(to_change)

        log.info(
            "drop task updated to_drop=%d for %d sequencing_samples (names provided: %d).",
            drop_flag,
            len(found),
            len(sample_names),
        )

        if missing_msg is not None:
            if missing_policy == "warn":
                log.warning("%s", missing_msg)
            else:
                log.info("%s (ignored)", missing_msg)

        summary_lines = [
            f"Total sample names provided: {len(sample_names)}",
            f"Samples found in sequencing_samples: {len(found)}",
            f"Samples changed to to_drop={drop_flag}: {changed_count}",
            f"Samples not found: {len(missing)}",
        ]
        if replace_selection:
            summary_lines.append(
                f"Samples changed to to_drop=0 (not listed): {len(undropped_changed)}"
            )
        if drop_flag == 1:
            summary_lines.append(f"Samples flagged to_drop=1: {len(marked)}")

        summary_path = run_dir / "drop_summary.txt"
        summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        log.info("Wrote drop summary to %s", summary_path)

        if drop_flag == 1:
            marked_path = run_dir / "samples_marked_to_drop.txt"
            marked_path.write_text("\n".join(marked) + ("\n" if marked else ""), encoding="utf-8")
            log.info("Listed %d samples marked to_drop=1 in %s", len(marked), marked_path)

        undropped_path = run_dir / "samples_marked_to_keep.txt"
        undropped_path.write_text("\n".join(undropped_changed) + ("\n" if undropped_changed else ""), encoding="utf-8")
        log.info("Listed %d samples reset to to_drop=0 in %s", len(undropped_changed), undropped_path)

        missing_path = run_dir / "samples_not_found.txt"
        missing_path.write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
        log.info("Listed %d samples not found in %s", len(missing), missing_path)
        already_set = len(found) - changed_count
        from nerd import qc
        return {
            "checks": [qc.observe(
                "samples_not_found", len(missing),
                message=(", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""))
                if missing else None,
            )],
            "counts": {
                "attempted": len(sample_names), "succeeded": len(found),
                "failed": 0, "skipped": len(missing), "requested": len(sample_names),
                "found": len(found), "changed": changed_count, "already_set": already_set,
                "missing": len(missing), "reset": len(undropped_changed),
            },
            "metrics": {"replacement_mode": replace_selection, "target_to_drop": drop_flag},
            "artifacts": [
                {"kind": "drop_summary", "path": str(summary_path)},
                {"kind": "missing_samples", "path": str(missing_path)},
            ],
        }

    def plan(self, ctx, inputs, params) -> Selection:
        names = list(inputs.get("sample_names") or [])
        found = set()
        for name in names:
            if ctx.db.execute("SELECT 1 FROM sequencing_samples WHERE sample_name = ?",
                              (name,)).fetchone() is not None:
                found.add(name)
        selection = Selection(workflow=self.name, items={
            "samples": [name for name in names if name in found],
            "samples_not_found": [name for name in names if name not in found],
        })
        selection.details["to_drop"] = inputs.get("to_drop")
        selection.details["on_missing"] = inputs.get("missing_policy")
        if inputs.get("replace_selection"):
            others = [row[0] for row in ctx.db.execute(
                "SELECT sample_name FROM sequencing_samples WHERE to_drop != 0").fetchall()
                if row[0] not in set(names)]
            selection.items["samples_restored"] = others
        return selection

    def input_fingerprint(self, db, inputs) -> Optional[str]:
        """The sample names as loaded (a referenced samples file may change)."""
        from nerd.utils.hashing import Fingerprint

        return Fingerprint("drop").add(inputs).hexdigest()

    def resolve_scope(self, ctx: Optional[TaskContext], inputs: Any) -> TaskScope:
        if isinstance(inputs, dict):
            sample_names = inputs.get("sample_names") or []
            label = f"{len(sample_names)} samples" if sample_names else None
            return TaskScope(kind=self.scope_kind, label=label)
        return TaskScope(kind=self.scope_kind)

    @staticmethod
    def _normalize_bool(raw: Any) -> bool:
        if isinstance(raw, str):
            return raw.strip().lower() in {"1", "true", "yes", "on"}
        return bool(raw)

    @staticmethod
    def _normalize_flag(raw: Any) -> int:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = 1 if raw else 0
        return 1 if value else 0

    def _normalize_samples(self, raw: Any) -> List[str]:
        if raw in (None, "", False):
            return []
        if isinstance(raw, str):
            value = raw.strip()
            return [value] if value else []
        if isinstance(raw, (list, tuple, set)):
            collected: List[str] = []
            for item in raw:
                collected.extend(self._normalize_samples(item))
            return collected
        if isinstance(raw, dict):
            collected: List[str] = []
            keys = ("sample_name", "sample_names", "samples")
            matched = False
            for key in keys:
                if key in raw:
                    matched = True
                    collected.extend(self._normalize_samples(raw[key]))
            if not matched:
                for value in raw.values():
                    collected.extend(self._normalize_samples(value))
            return collected
        raise TypeError(f"Unsupported sample specification type: {type(raw).__name__}")

    def _load_samples_from_yaml(self, path: Path) -> List[str]:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        samples = self._normalize_samples(data)
        if not samples and isinstance(data, dict):
            # Common pattern: {"sample_name": [...]}
            samples = self._normalize_samples(data.get("sample_name"))
        log.info("Loaded %d sample(s) from %s", len(samples), path)
        return samples

    @staticmethod
    def _unique_preserve_order(values: Sequence[str]) -> List[str]:
        seen = set()
        result: List[str] = []
        for value in values:
            if value not in seen:
                seen.add(value)
                result.append(value)
        return result
