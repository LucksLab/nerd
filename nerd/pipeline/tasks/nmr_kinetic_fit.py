"""Unified public NMR kinetic-fitting task."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from nerd import qc
from nerd.reporting.summary import TaskIssue
from nerd.utils.hashing import Fingerprint

from ._nmr_common import fetch_reactions
from .base import Selection, Task, TaskContext, TaskScope
from .nmr_add_kinetics import NmrAddKineticsTask
from .nmr_deg_kinetics import NmrDegKineticsTask


class NmrKineticFitTask(Task):
    """Dispatch degradation or adduction fitting through one public workflow."""

    name = "nmr_kinetic_fit"
    scope_kind = "nmr_batch"
    _TASKS = {
        "degradation": NmrDegKineticsTask,
        "adduction": NmrAddKineticsTask,
    }

    def _delegate(self, fit_type: str) -> Task:
        task_class = self._TASKS.get(fit_type)
        if task_class is None:
            raise ValueError(
                "nmr_kinetic_fit.fit_type must be 'degradation' or 'adduction'."
            )
        return task_class()

    def prepare(self, cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        block = cfg.get(self.name)
        if not isinstance(block, dict):
            raise ValueError("Configuration must contain an 'nmr_kinetic_fit' section.")
        fit_type = str(block.get("fit_type", "")).strip().lower()
        delegate = self._delegate(fit_type)
        delegated_cfg = dict(cfg)
        delegated_cfg[delegate.name] = {
            key: value for key, value in block.items() if key != "fit_type"
        }
        inputs, params = delegate.prepare(delegated_cfg)
        inputs["fit_type"] = fit_type
        return inputs, params

    def command(
        self, ctx: TaskContext, inputs: Dict[str, Any], params: Dict[str, Any]
    ) -> Optional[str]:
        return self._delegate(str(inputs["fit_type"])).command(ctx, inputs, params)

    def consume_outputs(
        self,
        ctx: TaskContext,
        inputs: Dict[str, Any],
        params: Dict[str, Any],
        run_dir: Path,
        task_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        delegated = self._delegate(str(inputs["fit_type"])).consume_outputs(
            ctx, inputs, params, run_dir, task_id=task_id
        ) or {}
        outcomes = list(delegated.get("outcomes") or [])
        completed = sum(1 for item in outcomes if item.status == "completed")
        failed = sum(1 for item in outcomes if item.status == "failed")
        missing_traces = sum(1 for item in outcomes if item.reason == "missing_trace")
        fit_errors = sum(1 for item in outcomes if item.reason == "fit_error")
        r2_values: List[float] = []
        chisq_values: List[float] = []
        observations: List[Dict[str, Any]] = []
        failures: List[TaskIssue] = []
        entities: Dict[str, Dict[str, Any]] = {"nmr_reaction": {}}
        rate_points: List[List[float]] = []
        for item in outcomes:
            label = "reaction %s (%s)" % (item.reaction_id, item.label)
            entity = ("nmr_reaction", item.reaction_id)
            entities["nmr_reaction"][str(item.reaction_id)] = {
                "label": item.label, "failed": item.status != "completed",
                "fit_type": inputs["fit_type"],
            }
            if item.status != "completed":
                failures.append(TaskIssue(item.reason or "fit_error", item.message or "", item=label))
                continue
            result = item.result
            r2 = qc.finite(result.r2)
            if r2 is not None:
                r2_values.append(r2)
            chisq = qc.finite(result.chisq)
            if chisq is not None:
                chisq_values.append(chisq)
            k_value = qc.finite(result.k_value)
            k_error = qc.finite(result.k_error)
            rel = abs(k_error / k_value) if k_value and k_error is not None else None
            observations.append(qc.observe("fit_r2", r2, item=label, entity=entity))
            observations.append(qc.observe("k_rel_error", rel, item=label, entity=entity,
                                           message=None if k_error is not None else
                                           "The fit reported no k error."))
            temperature = qc.finite(item.temperature)
            if temperature is not None and k_value and k_value > 0:
                rate_points.append([temperature, k_value])
        observations.append(qc.observe("fit_failures", fit_errors))
        observations.append(qc.observe("missing_trace_failures", missing_traces))
        attempted = len(outcomes)
        plugin = str(inputs.get("plugin") or "") or None
        plots = []
        if rate_points:
            plots.append({
                "section": "Fitted rate constants", "title": "k by temperature",
                "x_label": "temperature (°C)", "y_label": "k", "log_y": True,
                "series": [{"name": "k", "kind": "points", "points": rate_points}],
            })
        def _quality_summary(values):
            if not values:
                return None
            return {"count": len(values), "min": min(values),
                    "mean": sum(values) / len(values), "max": max(values)}
        return {
            "plugin": plugin,
            "counts": {"attempted": attempted, "succeeded": completed, "failed": failed,
                       "skipped": max(0, attempted - completed - failed),
                       "reactions_attempted": attempted, "reactions_succeeded": completed,
                       "reactions_failed": failed,
                       "reactions_skipped": max(0, attempted - completed - failed),
                       "convergence_failures": fit_errors,
                       "missing_trace_failures": missing_traces},
            "metrics": {"fit_type": inputs["fit_type"],
                        "fit_success_rate": (completed / attempted if attempted else None),
                        "r2_summary": _quality_summary(r2_values),
                        "chisq_summary": _quality_summary(chisq_values)},
            "failures": failures,
            "checks": observations,
            "distributions": {"r2": r2_values, "chisq": chisq_values},
            "entities": entities,
            "plots": plots,
            "artifacts": [{"kind": "results_directory", "path": str(run_dir / "results")}],
        }

    def plan(self, ctx, inputs, params) -> Selection:
        """The NMR reactions that would be fitted."""
        reaction_type = "deg" if inputs.get("fit_type") == "degradation" else "add"
        reactions = fetch_reactions(ctx.db, reaction_type=reaction_type,
                                    reaction_ids=inputs.get("reaction_ids"))
        selection = Selection(workflow=self.name, items={"nmr_reactions": [
            "%s: %s %s°C rep %s" % (row["id"], row["reaction_type"], row["temperature"], row["replicate"])
            for row in reactions
        ]})
        selection.details.update({"fit_type": inputs.get("fit_type"), "plugin": inputs.get("plugin"),
                                  "species": inputs.get("species") or inputs.get("species_list")})
        return selection

    def input_fingerprint(self, db, inputs) -> Optional[str]:
        """Selected reaction rows plus the bytes of their trace files."""
        from nerd.db import api as db_api

        reaction_type = "deg" if inputs.get("fit_type") == "degradation" else "add"
        reactions = fetch_reactions(db, reaction_type=reaction_type,
                                    reaction_ids=inputs.get("reaction_ids"))
        fingerprint = Fingerprint("nmr_kinetic_fit")
        traces = db_api.fetch_nmr_trace_files(db, [row["id"] for row in reactions])
        for row in reactions:
            fingerprint.add("reaction", {key: row[key] for key in row.keys()})
            for role, record in sorted((traces.get(row["id"]) or {}).items()):
                fingerprint.add("trace", role, record["species"] if "species" in record.keys() else None)
                fingerprint.add_file(record["path"])
        return fingerprint.hexdigest()

    def resolve_scope(
        self, ctx: Optional[TaskContext], inputs: Any
    ) -> TaskScope:
        if not isinstance(inputs, dict) or not inputs.get("fit_type"):
            return TaskScope(kind=self.scope_kind)
        return self._delegate(str(inputs["fit_type"])).resolve_scope(ctx, inputs)
