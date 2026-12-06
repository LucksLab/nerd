"""Running steps and tasks (§4, owned by B3c).

* ``POST /experiments/{e}/run``: mirrors ``nerd run STEP`` (``dry_run`` returns the selection)
* ``GET /experiments/{e}/tasks``, ``GET /tasks/{id}``, ``GET /tasks/{id}/logs``
* ``GET /experiments/{e}/events``: Server-Sent Events
* ``GET /results/{id}/log``: the raw run log (S6)
"""

from fastapi import APIRouter

router = APIRouter(tags=["runs"])
