"""User-facing error types.

A :class:`NerdUserError` is a problem the user can fix: a bad config, a path
that does not exist, a selection that matched nothing, a malformed QC table.
The CLI prints its message (and ``hint``, when set) on one line each, with no
traceback. Anything else is a bug or an environment failure: the CLI prints
one line and points at ``--verbose`` for the traceback.

Every subclass also derives from :class:`ValueError`, so callers that caught
``ValueError`` before these types existed keep working.
"""

from __future__ import annotations

from typing import Optional


class NerdUserError(ValueError):
    """An error the user can fix; printed without a traceback."""

    #: One line telling the user what to do next; subclasses set a default.
    hint: Optional[str] = None

    def __init__(self, message: str = "", *, hint: Optional[str] = None) -> None:
        super().__init__(message)
        if hint is not None:
            self.hint = hint


class NotOwnerError(NerdUserError):
    """Something only the owner may do: import inputs, or mark a result.

    The web API answers it with 403.
    """


class NotFoundError(NerdUserError):
    """No such experiment, result, task, draft row or group.

    The web API answers it with 404 (it is ``nerd.api.deps.NotFoundError``).
    """


class ConflictError(NerdUserError):
    """A change based on a stale state, e.g. an old sample-draft revision.

    The web API answers it with 409 (it is ``nerd.api.deps.ConflictError``).
    """


class ConfigError(NerdUserError):
    """An analysis config (YAML) that does not match its workflow spec."""

    hint = "Run 'nerd describe WORKFLOW' to see every key, its type and its default."


class PathError(NerdUserError):
    """A path in a config or sheet that nerd cannot use."""

    hint = None  # path messages already state the path rule


class SelectionError(NerdUserError):
    """A selector (samples, reaction groups, reactions, series) matched nothing."""

    hint = "Run with --dry-run to see what the config selects."


class QCError(NerdUserError):
    """A malformed QC threshold table."""

    hint = "See docs/cli/qc.md for each workflow's checks and their keys."


class ContextError(NerdUserError):
    """No valid, unambiguous experiment context, or a malformed experiment file."""

    hint = "Run 'nerd init' to create an experiment, or pass --experiment PATH."
