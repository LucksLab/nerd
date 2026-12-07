"""Folders on this computer, for the web UI's New experiment dialog.

A browser never learns where a dropped folder is (only its name), and it
cannot show a native folder picker that returns a path. The server runs on
the person's own computer, so it does both for the page:

* :func:`choose_folder` and :func:`choose_file` show the native pickers
  (macOS ``choose folder`` and ``choose file``).
* :func:`find_folder` finds a dropped folder by its name with Spotlight
  (macOS ``mdfind``), under the home folder, most recently used first.
* :func:`folder_info` says what a path is: missing, empty, has files, or
  already an experiment.

Each answers ``{path, exists, empty, experiment}`` items. Nothing here writes.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from nerd.errors import NerdUserError

#: Most folders :func:`find_folder` returns.
MAX_MATCHES = 8


def folder_info(path: Path) -> Dict[str, Any]:
    """``{path, exists, empty, experiment}`` for ``path`` (``~`` expanded)."""
    from nerd.project import PROJECT_FILE

    target = Path(path).expanduser()
    exists = target.is_dir()
    empty = False
    if exists:
        try:
            empty = not any(name for name in os.listdir(target) if name != ".DS_Store")
        except OSError:
            empty = False
    return {"path": str(target), "exists": exists, "empty": empty,
            "experiment": exists and (target / PROJECT_FILE).is_file()}


def choose_folder(prompt: str = "Choose a folder") -> Optional[Dict[str, Any]]:
    """Show the native folder picker; None when the person cancels."""
    if sys.platform != "darwin":
        raise NerdUserError("The folder picker works on macOS only.",
                            hint="Type the folder's path instead.")
    script = 'POSIX path of (choose folder with prompt "%s")' % prompt.replace('"', "'")
    proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if proc.returncode != 0:
        if "-128" in proc.stderr:  # User canceled.
            return None
        raise NerdUserError("The folder picker failed: %s" % proc.stderr.strip(),
                            hint="Type the folder's path instead.")
    return folder_info(Path(proc.stdout.strip().rstrip("/") or "/"))


def choose_file(prompt: str = "Choose a file") -> Optional[str]:
    """Show the native file picker; the file's path, or None when the person cancels."""
    if sys.platform != "darwin":
        raise NerdUserError("The file picker works on macOS only.", hint="Type the file's path instead.")
    script = 'POSIX path of (choose file with prompt "%s")' % prompt.replace('"', "'")
    proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if proc.returncode != 0:
        if "-128" in proc.stderr:
            return None
        raise NerdUserError("The file picker failed: %s" % proc.stderr.strip(),
                            hint="Type the file's path instead.")
    return proc.stdout.strip() or None


def find_folder(name: str, *, home: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Folders named ``name`` under the home folder, most recently used first (macOS Spotlight)."""
    name = name.strip().strip("/")
    if not name or "/" in name or sys.platform != "darwin":
        return []
    root = Path(home) if home is not None else Path.home()
    try:
        proc = subprocess.run(["mdfind", "-onlyin", str(root), "-name", name],
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = [Path(line) for line in proc.stdout.splitlines()
             if line and Path(line).name == name and Path(line).is_dir()]

    def last_used(path: Path) -> float:
        try:
            return path.stat().st_atime
        except OSError:
            return 0.0

    found.sort(key=last_used, reverse=True)
    return [folder_info(path) for path in found[:MAX_MATCHES]]


__all__ = ["choose_file", "choose_folder", "find_folder", "folder_info"]
