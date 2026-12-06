"""Results and the review loop (§4, owned by B3b).

* ``GET /experiments/{e}/tree`` (S7)
* ``GET /experiments/{e}/results``, ``GET /results/{id}``
* ``POST /results/{id}/accept``, ``/unaccept``, ``/reject`` (S1)
* ``GET /results/{id}/residuals`` (S4), ``GET /results/{id}/kdeg-context`` (S5, D5)
* ``GET|POST /experiments/{e}/staged``, ``DELETE /staged/{id}`` (S3)
* ``POST /experiments/{e}/groups/{g}/refit`` (S3)
* ``GET /experiments/{e}/history`` (S8)
* ``GET /experiments/{e}/accepted``
"""

from fastapi import APIRouter

router = APIRouter(tags=["review"])
