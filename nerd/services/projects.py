"""Experiments (projects, in the code): make, open, list and describe them, and who you are in them.

The functions live in :mod:`nerd.settings.services` (``nerd experiment`` and
``nerd setup`` use them); this module only re-exports them beside the
other services, so callers need one import path.
"""

from __future__ import annotations

from nerd.services.common import find_project, project_root
from nerd.settings.services import (
    current_netid,
    current_person,
    project_list,
    project_new,
    project_open,
    project_summary,
)

__all__ = ["find_project", "project_root", "project_new", "project_open", "project_list", "project_summary",
           "current_netid", "current_person"]
