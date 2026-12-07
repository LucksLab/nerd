"""Errors raised by nerd stores.

Each is a :class:`~nerd.errors.NerdUserError`, so the CLI prints the message
on one line without a traceback. Messages name the problem and the fix.
"""

from __future__ import annotations

from nerd.errors import NerdUserError, NotOwnerError


class StoreError(NerdUserError):
    """A store file that cannot be opened or written as asked."""


class LegacyDatabaseError(StoreError):
    """A nerd 0.2 project database, which nerd 0.3 neither reads nor migrates."""

    hint = "Create an experiment with `nerd experiment new` and re-import its samples with `nerd create samples`."


def legacy_database_error(path: object) -> LegacyDatabaseError:
    """The one-line refusal of a 0.2 database (with its hint), wherever nerd meets one."""
    return LegacyDatabaseError("%s is a nerd 0.2 database, which this nerd does not read or migrate." % path)


class RoleError(StoreError):
    """A store opened or written in a role it does not have."""


class LeaseError(StoreError):
    """Another computer or process holds the writer lease on a store."""


class PickError(StoreError, NotOwnerError):
    """A pick or reject by someone other than the result's owner."""
