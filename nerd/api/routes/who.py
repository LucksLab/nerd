"""Who and where (§4, owned by B3c).

* ``GET /me``
* ``GET /experiments``
* ``GET /experiments/{e}``: the header (name, title, kind, owner, role, counts)
* ``GET /experiments/{e}/inputs``
* ``GET /specs/{step}``
* ``POST /executors/{name}/check`` (S9)
"""

from fastapi import APIRouter

router = APIRouter(tags=["who"])
