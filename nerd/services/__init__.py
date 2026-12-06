"""nerd's service layer: what every command does, without a terminal.

Each CLI command is a thin wrapper over one function here; the web UI and
scripts call the same functions. A service

* takes explicit arguments (a project path, IDs, selections, overrides);
  ``project`` defaults to the project containing the working directory and
  ``person`` to you;
* never prints, prompts or reads ``sys.argv``;
* returns plain data: dataclasses with ``to_dict()``, or dicts whose keys
  each function documents;
* raises nerd's errors (:mod:`nerd.errors`), each with a hint.

Modules:

* :mod:`~nerd.services.projects`: make, open and list projects; who you are;
* :mod:`~nerd.services.inputs`: import samples, NMR reactions and reaction
  groups (the owner only); list samples, groups and reactions;
* :mod:`~nerd.services.draft`: the sample draft the New samples wizard
  builds (list FASTQs, read names, fill, groups, ladders, check, import),
  and your name tokens and saved time ladders;
* :mod:`~nerd.services.runs`: build a step's config from defaults, a file
  and overrides, then plan, run or submit it;
* :mod:`~nerd.services.results`: list and show results; pick, reject or
  unpick your own;
* :mod:`~nerd.services.tasks`: list, show, follow and manage your tasks;
* :mod:`~nerd.services.status`: the status matrix and the store files.

For the web API (imported on use, not here):

* :mod:`~nerd.services.who`: you, your experiments, an experiment's header
  and inputs, a step's form, the quick executor check;
* :mod:`~nerd.services.launch`: a run's dry run, or a run started in a
  thread that answers with its task ID;
* :mod:`~nerd.services.live`: everyone's tasks, their logs, a result's run
  log and the event stream's tracker (all read-only);
* :mod:`~nerd.services.review`: results with their verdicts, accept,
  unaccept and reject, staged drops, the refit, residuals, k_deg context,
  history and accepted results, and the stream's event and staged watchers;
* :mod:`~nerd.services.progress`: the sidebar tree with each node's review
  progress (the states ``nerd status`` shows);
* :mod:`~nerd.services.payloads`: a result's payload by step, its k_deg
  summary, residuals and k_deg candidates (read-only).

The lab and its registry are :mod:`nerd.settings.services`'; they are
re-exported here too.
"""

from nerd.services import inputs, projects, results, runs, status, tasks
from nerd.services.inputs import create_group, create_nmr, create_samples, list_groups, list_samples
from nerd.services.projects import (
    current_netid, current_person, find_project, project_list, project_new, project_open, project_summary,
)
from nerd.services.results import list_results, pick, reject, show_result, unpick
from nerd.services.runs import StepRequest, build_step_config, plan_step, run_step, submit_step
from nerd.services.status import project_status
from nerd.services.tasks import list_tasks, show_task
from nerd.settings.services import current_lab, lab_add, lab_init, lab_join, registry_list, setup_user

__all__ = [
    "inputs", "projects", "results", "runs", "status", "tasks",
    "create_samples", "create_nmr", "create_group", "list_groups", "list_samples",
    "find_project", "project_new", "project_open", "project_list", "project_summary", "current_netid",
    "current_person",
    "list_results", "show_result", "pick", "reject", "unpick",
    "StepRequest", "build_step_config", "plan_step", "run_step", "submit_step",
    "project_status", "list_tasks", "show_task",
    "setup_user", "lab_init", "lab_join", "current_lab", "lab_add", "registry_list",
]
