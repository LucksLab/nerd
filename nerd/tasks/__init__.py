"""The 0.3 tasks: workflows over the inputs store and the people's results files.

A task turns one config block into results (one per subject: sample,
reaction group, NMR reaction or series) through a step of
:mod:`nerd.steps`: select, claim, run the engine, record. Its task record,
attempts and artifacts go in the person's results file
(``.nerd/results/<netid>.sqlite``); create, which only the project owner
runs, records its task in the inputs store.

* :func:`run_task`, :func:`submit_task` (detached), and the lifecycle
  (:func:`reconcile`, :func:`collect`, :func:`cancel`, :func:`retry`,
  :func:`logs`, :func:`wait`, :func:`watch`, :func:`list_tasks`,
  :func:`show_task`): :mod:`nerd.tasks.service`;
* :func:`open_session`: who runs the task, in which project;
* :func:`reap_stale_claims`: release results whose task died;
* the task classes: :data:`TASKS`.

Names are loaded on first use, so importing a submodule (as
``nerd.pipeline.tasks.derived`` imports :mod:`nerd.tasks.derived`) does not
import the whole task layer.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "TASKS": "nerd.tasks.service",
    "TaskOutcome": "nerd.tasks.service",
    "StoreTaskHandler": "nerd.tasks.service",
    "load_task": "nerd.tasks.service",
    "plan_task": "nerd.tasks.service",
    "run_task": "nerd.tasks.service",
    "submit_task": "nerd.tasks.service",
    "reconcile": "nerd.tasks.service",
    "collect": "nerd.tasks.service",
    "cancel": "nerd.tasks.service",
    "retry": "nerd.tasks.service",
    "logs": "nerd.tasks.service",
    "wait": "nerd.tasks.service",
    "watch": "nerd.tasks.service",
    "list_tasks": "nerd.tasks.service",
    "show_task": "nerd.tasks.service",
    "records_for": "nerd.tasks.service",
    "Session": "nerd.tasks.session",
    "open_session": "nerd.tasks.session",
    "StoreTaskRecords": "nerd.tasks.records",
    "reap_stale_claims": "nerd.tasks.stale",
    "StepTask": "nerd.tasks.base",
    "CreateTask": "nerd.tasks.create",
    "MutCountTask": "nerd.tasks.mut_count",
    "TimecourseTask": "nerd.tasks.timecourse",
    "TempgradTask": "nerd.tasks.tempgrad",
    "NmrKineticFitTask": "nerd.tasks.nmr_kinetic_fit",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError("module 'nerd.tasks' has no attribute %r" % name)
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value
