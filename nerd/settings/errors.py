"""The error raised for a bad user config, lab folder or registry entry."""

from __future__ import annotations

from nerd.errors import NerdUserError


class SettingsError(NerdUserError):
    """A user config, lab.toml or registry problem the user can fix.

    Raised with a one-line message naming the file, and a ``hint`` naming
    the command or edit that fixes it.
    """

    hint = "See docs/cli/setup.md and docs/cli/lab.md."
