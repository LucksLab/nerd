"""The error raised for a bad user config, lab folder or registry entry."""

from __future__ import annotations

from nerd.errors import NerdUserError


class SettingsError(NerdUserError):
    """A user config, lab.toml or registry problem the user can fix.

    Raised with a one-line message naming the file, and a ``hint`` naming
    the command or edit that fixes it.
    """

    hint = "See docs/cli/setup.md and docs/cli/lab.md."


class SettingsFileUnavailable(SettingsError):
    """A settings file that is missing or cannot be read, as opposed to one
    that is wrong.

    A joined lab lives in a synced folder that may not have synced yet, so
    loading an experiment treats this as a warning; a lab.toml that is there
    but malformed stays a plain SettingsError.
    """


class LabWriteNotConfirmed(SettingsError):
    """A change to the shared lab file that nobody confirmed.

    ``lab.toml`` is shared by everyone in the lab, so commands that write it
    ask first in a terminal and need ``--yes`` without one (exit 2, like a
    missing option).
    """

    hint = "Pass --yes to change the shared lab file, or use --scope experiment."
    exit_code = 2
