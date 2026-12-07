"""The API's routers, one module per area (ui-handoff-v7.md §4).

Each area belongs to one piece of work, so parallel branches don't edit the
same module. Add a router to ``ROUTERS`` here only when you add a module.

* :mod:`.who`: who and where, experiment header, inputs, executor check, specs (B3c).
* :mod:`.runs`: running steps, tasks, logs and live events (B3c).
* :mod:`.review`: results, accept, residuals, k_deg, staging, re-fit, tree,
  history and accepted results (B3b).
* :mod:`.actions`: what a page runs instead of showing a command to copy.
* :mod:`.create`: the sample draft, tokens, ladders, check, import (B3a).
"""

from nerd.api.routes import actions, create, review, runs, who

# actions first: POST /experiments/open must win over /experiments/{e}/... routes.
ROUTERS = [actions.router, who.router, runs.router, review.router, create.router]

__all__ = ["ROUTERS"]
