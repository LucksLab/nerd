"""Errors raised by nerd stores.

Each is a :class:`~nerd.errors.NerdUserError`, so the CLI prints the message
on one line without a traceback. Messages name the problem and the fix.
"""

from __future__ import annotations

from nerd.errors import NerdUserError


class StoreError(NerdUserError):
    """A store file that cannot be opened or written as asked."""


class LegacyDatabaseError(StoreError):
    """A nerd 0.2 project database, which nerd 0.3 neither reads nor migrates."""


class RoleError(StoreError):
    """A store opened or written in a role it does not have."""


class LeaseError(StoreError):
    """Another computer or process holds the writer lease on a store."""


class PickError(StoreError):
    """A pick or reject by someone other than the result's owner."""
