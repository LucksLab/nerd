"""nerd stores: the 0.3 storage layout (inputs, results and saved files).

* :mod:`nerd.store.schema`: one DDL for every store, and the shared vocabulary.
* :mod:`nerd.store.roles`: which tables each role writes, and sealing.
* :mod:`nerd.store.connect`: :func:`open_store`.
* :mod:`nerd.store.lease`: :class:`WriterLease`, one writer per file across computers.
* :mod:`nerd.store.results`: the result header (versions, cache hits, uses, picks).

The table-by-table design and its mapping from the 0.2 tables are in
``docs/design/store-schema.md``.
"""

from nerd.store.connect import open_store, read_meta
from nerd.store.errors import LeaseError, LegacyDatabaseError, PickError, RoleError, StoreError, legacy_database_error
from nerd.store.lease import WriterLease
from nerd.store.roles import seal
from nerd.store.schema import ROLES, SCHEMA_VERSION

__all__ = [
    "open_store", "read_meta", "seal", "WriterLease", "ROLES", "SCHEMA_VERSION",
    "StoreError", "LegacyDatabaseError", "RoleError", "LeaseError", "PickError",
]
