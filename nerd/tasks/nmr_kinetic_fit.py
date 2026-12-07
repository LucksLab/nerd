"""The nmr_kinetic_fit task: one result per NMR reaction."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nerd.errors import SelectionError
from nerd.qc import observe
from nerd.steps import nmr_kinetic_fit as nmr
from nerd.steps.common import Recorded, Unit
from nerd.steps.stores import Workspace
from nerd.store import schema
from nerd.tasks.base import Skipped, StepTask, TaskRun
from nerd.specs.workflows import NmrKineticFitOptions as NmrKineticFitTaskOptions, as_list

ACTIVE_STATUSES = tuple(schema.USABLE_STATUSES) + ("pending", "running")


class NmrKineticFitTask(StepTask):
    workflow = "nmr_kinetic_fit"
    step = "nmr_kinetic_fit"
    options: NmrKineticFitTaskOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.fit_failures = 0
        self.missing_traces = 0

    def tool(self) -> Optional[str]:
        o = self.options
        default = nmr.FIT_TYPES.get(o.fit_type, (None, None, None))[1]
        return str(o.plugin or default or "") or None

    def select(self, ws: Workspace) -> List[Unit]:
        o = self.options
        units = nmr.select_nmr_kinetic_fit(
            ws, fit_type=o.fit_type, reactions=as_list(o.nmr_reactions), plugin=o.plugin,
            plugin_options=o.plugin_options, species=as_list(o.species) or None,
            substrates=as_list(o.substrates) or None, model=o.model, trace_roles=o.trace_roles)
        if not o.missing_only:
            return units
        kept = []
        for unit in units:
            if ws.results.latest(self.step, unit.subject_kind, unit.subject_id, owner=o.owner,
                                 statuses=ACTIVE_STATUSES) is not None:
                self.skipped.append(Skipped(unit.label, "NMR reaction %s already has an nmr_kinetic_fit result."
                                            % unit.label, unit.subject_kind, unit.subject_id))
            else:
                kept.append(unit)
        if not kept:
            raise SelectionError("Every selected NMR reaction already has an nmr_kinetic_fit result.",
                                 hint="Drop missing_only to fit them again.")
        return kept

    def describe(self, unit: Unit) -> Dict[str, Any]:
        data: nmr.NmrFitInput = unit.data
        return {"reaction": data.label, "temperature_c": data.temperature_c, "species": data.species,
                "traces": sorted(data.traces)}

    def run_unit(self, run: TaskRun, unit: Unit) -> Recorded:
        try:
            result = nmr.run_nmr_fit(unit, run.run_dir / "work")
        except FileNotFoundError as exc:
            self.missing_traces += 1
            return nmr.record_nmr_kinetic_fit(run.ws, unit, None, error="Missing trace: %s" % exc,
                                              thresholds=run.thresholds, task_id=run.task_id, force=run.force)
        except Exception as exc:  # a fit failure is this reaction's failed result
            self.fit_failures += 1
            return nmr.record_nmr_kinetic_fit(run.ws, unit, None, error="%s: %s" % (type(exc).__name__, exc),
                                              thresholds=run.thresholds, task_id=run.task_id, force=run.force)
        return nmr.record_nmr_kinetic_fit(run.ws, unit, result, thresholds=run.thresholds, task_id=run.task_id,
                                          force=run.force)

    def task_observations(self, run: TaskRun) -> List[Dict[str, Any]]:
        return [observe("fit_failures", self.fit_failures, item="task"),
                observe("missing_trace_failures", self.missing_traces, item="task")]


__all__ = ["NmrKineticFitTask"]
