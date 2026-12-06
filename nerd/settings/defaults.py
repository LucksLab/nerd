"""``[defaults.<workflow>]``: analysis settings shared by a lab or an experiment.

A defaults table is a partial workflow block, for example::

    [defaults.mut_count]
    plugin = "shapemapper"

    [defaults.mut_count.params]
    dms_mode = true

nerd merges it under the workflow block of each analysis YAML for that
workflow (the YAML wins key by key). It is checked against the workflow spec
when loaded: unknown keys and wrong types are errors now, while "is
required" problems wait for the merged config, since a default rarely names
everything a run needs.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
from typing import Any, Dict, Mapping

from nerd.settings.errors import SettingsError

_INCOMPLETE = re.compile(r"( is required\.$)|(^\w+ requires )")


def validate_defaults(table: Any, where: str, base_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Check ``[defaults]`` and resolve its relative paths against ``base_dir``."""
    from nerd.specs import WORKFLOW_SPECS, block_errors, suggest
    from nerd.utils.config import ConfigPathError, _normalize_paths

    if table in (None, {}):
        return {}
    if not isinstance(table, Mapping):
        raise SettingsError("%s must be a table of workflows." % where)
    hint = "Run 'nerd describe WORKFLOW' to see every key, its type and its default."
    result: Dict[str, Dict[str, Any]] = {}
    for workflow, block in table.items():
        workflow = str(workflow)
        if workflow not in WORKFLOW_SPECS:
            raise SettingsError("%s: unknown workflow %r.%s Workflows: %s." % (
                where, workflow, suggest(workflow, WORKFLOW_SPECS), ", ".join(WORKFLOW_SPECS)),
                hint=hint)
        if not isinstance(block, Mapping):
            raise SettingsError("%s.%s must be a table." % (where, workflow), hint=hint)
        problems = [line for line in block_errors(workflow, with_engine_default(workflow, block))
                    if not _INCOMPLETE.search(line)]
        if problems:
            raise SettingsError("%s: %s" % (where, problems[0]), hint=hint)
        try:
            # The path rule: a relative path resolves against the folder of
            # the file it is written in (``base_dir`` names that folder).
            normalized = _normalize_paths({workflow: deepcopy(dict(block))}, base_dir / "_")
        except ConfigPathError as exc:
            raise SettingsError("%s: %s" % (where, exc)) from exc
        result[workflow] = normalized[workflow]
    return result


def with_engine_default(workflow: str, block: Mapping[str, Any]) -> Dict[str, Any]:
    """``block`` with the engine key's spec default filled in when it is absent.

    Defaults rarely name the engine (``plugin = "shapemapper"``), but their
    engine options (``params``) must still be checked against the engine a
    run will use; without an engine, ``block_errors`` cannot check them.
    Used for validation only: the stored defaults are not changed.
    """
    from nerd.specs import WORKFLOW_SPECS

    block = dict(block)
    spec = WORKFLOW_SPECS.get(workflow)
    slot = spec.engine if spec is not None else None
    if slot is None or slot.key in block:
        return block
    info = spec.options.model_fields.get(slot.key)
    if info is not None and not info.is_required() and info.default not in (None, ""):
        block[slot.key] = info.default
    return block


def merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Deep merge: ``override`` wins key by key, tables merge recursively."""
    result = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def written(value: Any) -> Any:
    """``value`` with each resolved path put back as the user wrote it.

    Defaults enter the scientific cache hash as written, so a lab folder
    synced to a different place on another computer gives the same hash.
    """
    if isinstance(value, Mapping):
        return {key: written(item) for key, item in value.items()}
    if isinstance(value, list):
        return [written(item) for item in value]
    return getattr(value, "written", value) if isinstance(value, str) else value
