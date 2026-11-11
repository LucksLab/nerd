"""Automation-safe OpenSSH command construction shared by remote workflows."""

from __future__ import annotations

import shlex
from typing import Any, List, Mapping


def ssh_destination(options: Mapping[str, Any]) -> str:
    """Return the OpenSSH destination for an executor-style options mapping."""
    host = str(options.get("host") or "")
    user = options.get("user")
    return "%s@%s" % (user, host) if user else host


def ssh_base(options: Mapping[str, Any]) -> List[str]:
    """Build an SSH command suitable for unattended NERD operations.

    Command-line ``-o`` values precede user configuration because OpenSSH uses
    the first value it obtains for these settings. ``-T`` is deliberately last
    so it also wins over a legacy ``-t`` in ``ssh_options``.
    """
    args = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "RemoteCommand=none",
    ]
    if options.get("port"):
        args.extend(["-p", str(options["port"])])
    configured = options.get("ssh_options") or options.get("options")
    if configured:
        args.extend(shlex.split(str(configured)))
    args.append("-T")
    return args


def rsync_base(options: Mapping[str, Any]) -> List[str]:
    """Build rsync arguments that use the same automation-safe SSH command."""
    return ["rsync", "-e", shlex.join(ssh_base(options))]
