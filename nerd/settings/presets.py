"""Packaged executor presets: the lowest settings layer.

An executor uses a preset only when some layer names it (``preset =
"quest"``); a preset never applies by executor name alone, so a project
written before 0.3 with an executor called ``quest`` behaves exactly as it
did. The preset fills only the fields no other layer sets.

A preset holds facts about a cluster that are true for every lab using it.
Facts about one lab's allocation (Slurm account, partition) belong in that
lab's ``lab.toml``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict

from nerd.settings.errors import SettingsError
from nerd.specs.base import suggest

PRESETS: Dict[str, Dict[str, Any]] = {
    # Northwestern Quest, reached from a laptop over SSH. Values follow
    # docs/guides/quest-new-user.md; {user} becomes each person's NetID.
    "quest": {
        "type": "ssh_slurm",
        "host": "quest",
        "remote_base_dir": "/scratch/{user}/nerd-runs",
        "container_runtime": "singularity",
        "container_cache_dir": "/scratch/{user}/nerd-container-cache",
        "preamble": ["module load singularityce/4.3.1-gcc-8.5.0"],
    },
}


def preset(name: str, where: str = "preset") -> Dict[str, Any]:
    """A copy of one preset, or a SettingsError naming the known ones."""
    if name not in PRESETS:
        raise SettingsError("%s: unknown preset %r.%s Known presets: %s." % (
            where, name, suggest(name, PRESETS), ", ".join(sorted(PRESETS))))
    return deepcopy(PRESETS[name])
