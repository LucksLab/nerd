"""Creating samples (§4 "Create", S10, owned by B3a). Owner only; read-only for others.

* ``GET|PUT /experiments/{e}/draft`` (``PUT`` with a stale ``revision`` is 409)
* ``POST /experiments/{e}/draft/list``, ``/draft/patterns/preview``, ``/draft/patterns/suggest``
* ``POST /experiments/{e}/draft/fill``, ``/draft/groups/find``, ``/draft/groups/{label}/ladder``
* ``POST /experiments/{e}/draft/check``, ``/draft/import``, ``/draft/write-config``
* ``GET /tokens``, ``POST|DELETE /tokens/{name}``, ``GET|POST /ladders``
"""

from fastapi import APIRouter

router = APIRouter(tags=["create"])
