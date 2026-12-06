"""What ``nerd defaults show|set|edit`` do: ``[defaults.<step>]`` in the lab or experiment.

A step's defaults are a partial workflow block merged under every run of
that step (the run's own config wins key by key). They live in the lab's
``lab.toml`` (shared by everyone) and the experiment's
``.nerd/experiment.toml`` (the experiment wins over the lab, key by key).
Values the spec declares a default for need not be set anywhere.

* :func:`defaults_show` lists each key with its value, meaning and source
  (``spec``, ``lab`` or ``experiment``);
* :func:`save_defaults` writes changes to one scope, checked against the
  step spec first (strict, with did-you-mean), keeping the file's comments;
* :func:`step_fields` is the list of :class:`~nerd.settings.forms.FormField`
  a form shows (the terminal form in ``defaults edit``, the web UI later).

Engine options (``params`` for mut_count, ``engine_options`` for timecourse
and tempgrad, ``plugin_options`` for nmr_kinetic_fit) are listed with the
options of the engine the defaults select.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from nerd.settings.errors import LabWriteNotConfirmed, SettingsError
from nerd.settings.forms import FormField, model_fields
from nerd.settings.resolve import Settings

#: Steps that take defaults (create imports inputs and has none).
STEPS = ("mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit")
#: Keys that choose what a run covers, not how: left out of forms (``set`` still takes them).
_SELECTION = ("force", "qc", "owner", "uses", "exclude", "missing_only")
SELECTION_KEYS: Dict[str, Tuple[str, ...]] = {
    "mut_count": _SELECTION + ("samples", "derived_samples", "reaction_groups"),
    "timecourse": _SELECTION + ("reaction_groups", "sites", "outliers", "rt_protocol", "done_by",
                                "global_metadata"),
    "tempgrad": _SELECTION + ("reaction_groups", "nmr_reactions", "filters", "metadata", "fits"),
    "nmr_kinetic_fit": _SELECTION + ("nmr_reactions", "trace_roles"),
}


def step_name(value: str) -> str:
    """A step that takes defaults, from any accepted spelling."""
    from nerd.specs import suggest, workflow_name

    name = workflow_name(str(value))
    if name not in STEPS:
        raise SettingsError("%s takes no defaults.%s Steps with defaults: %s." % (
            name, suggest(name, STEPS), ", ".join(STEPS)))
    return name


def _leaves(table: Any, prefix: str = "") -> Dict[str, Any]:
    """``{dotted key: value}`` for each non-table value (lists are values)."""
    if not isinstance(table, Mapping):
        return {prefix: table} if prefix else {}
    found: Dict[str, Any] = {}
    for key, value in table.items():
        dotted = "%s.%s" % (prefix, key) if prefix else str(key)
        if isinstance(value, Mapping) and value:
            found.update(_leaves(value, dotted))
        else:
            found[dotted] = value
    return found


def _layer_defaults(settings: Settings, step: str) -> List[Tuple[str, str, Dict[str, Any]]]:
    """``(source, file, leaves)`` for the experiment and the lab, most specific first."""
    from nerd.settings.defaults import written

    layers = []
    for layer in (settings.project_layer, settings.lab_layer):
        block = (layer.data.get("defaults") or {}).get(step) or {}
        layers.append((layer.source, layer.origin, _leaves(written(block))))
    return layers


def _engine(step: str, merged: Mapping[str, Any]) -> Tuple[Optional[str], Optional[type], Optional[str]]:
    """``(engine name, its OPTIONS model, options key)`` the merged defaults select."""
    from nerd.specs import WORKFLOW_SPECS, engines

    spec = WORKFLOW_SPECS[step]
    slot = spec.engine
    if slot is None:
        return None, None, None
    block = dict(merged)
    info = spec.options.model_fields.get(slot.key)
    if slot.key not in block and info is not None and not info.is_required() \
            and info.default not in (None, ""):
        # The spec default for the engine key (plugin: shapemapper, engine: python_baseline).
        block[slot.key] = info.default
    name = slot.selected(block)
    cls = engines(slot.family).get(name) if name else None
    return name, getattr(cls, "OPTIONS", None) if cls else None, slot.options_key


def _merged_block(settings: Settings, step: str) -> Dict[str, Any]:
    from nerd.settings.defaults import merge, written

    merged: Dict[str, Any] = {}
    for layer in (settings.lab_layer, settings.project_layer):
        merged = merge(merged, written((layer.data.get("defaults") or {}).get(step) or {}))
    return merged


def step_fields(step: str, settings: Settings, *, include_extra: bool = True) -> Dict[str, Any]:
    """The form fields of a step's defaults, with values and sources filled in.

    Returns ``{"step", "engine", "options_key", "fields"}``. With
    ``include_extra``, keys a layer sets that the form leaves out (a
    selection key, an option of another engine) are added as ``value``
    fields so ``show`` lists everything that is set.
    """
    from nerd.specs import WORKFLOW_SPECS

    step = step_name(step)
    spec = WORKFLOW_SPECS[step]
    merged = _merged_block(settings, step)
    engine, options_model, options_key = _engine(step, merged)
    fields = model_fields(spec.options, skip=SELECTION_KEYS.get(step, ()))
    if options_model is not None:
        fields.extend(model_fields(options_model, prefix="%s." % options_key))
    known = {field.key: field for field in fields}
    for source, origin, leaves in reversed(_layer_defaults(settings, step)):
        for key, value in leaves.items():
            field = known.get(key)
            if field is None and include_extra:
                field = FormField(key=key, kind="value", type="any",
                                  meaning=_meaning(spec, options_model, options_key, key))
                known[key] = field
                fields.append(field)
            if field is not None:
                field.value, field.source, field.origin = value, source, origin
    return {"step": step, "engine": engine, "options_key": options_key, "fields": fields}


def _meaning(spec: Any, options_model: Any, options_key: Optional[str], key: str) -> str:
    from nerd.specs.base import field_docs

    head, _, rest = key.partition(".")
    model = options_model if options_key and head == options_key and options_model else spec.options
    name = rest.split(".", 1)[0] if model is options_model and rest else head
    for doc in field_docs(model):
        if doc.name == name:
            return doc.meaning
    return "Set in a settings file; not an option of the selected engine."


def defaults_show(step: Optional[str] = None, *, settings: Settings) -> Dict[str, Any]:
    """Each step's defaults: value, meaning and source (spec, lab or experiment) per key."""
    steps = [step_name(step)] if step else list(STEPS)
    payload: Dict[str, Any] = {"schema_version": "1.0", "steps": {}, "lab_warning": settings.lab_warning,
                               "lab": str(settings.lab.path) if settings.lab else None,
                               "experiment": settings.project_layer.origin or None}
    for name in steps:
        found = step_fields(name, settings)
        payload["steps"][name] = {
            "engine": found["engine"], "options_key": found["options_key"],
            "fields": [field.to_dict() for field in found["fields"]],
        }
    return payload


# ------------------------------------------------------------------ writing

def parse_assignments(assignments: Iterable[str]) -> Dict[str, Any]:
    """``["params.dms_mode=true", "min_points=4"]`` -> typed values (TOML syntax, else text)."""
    from nerd.prompts.forms import parse_value

    parsed: Dict[str, Any] = {}
    for item in assignments:
        key, sep, raw = str(item).partition("=")
        key = key.strip()
        if not sep or not key or any(not part for part in key.split(".")):
            raise SettingsError("%r is not KEY=VALUE." % item,
                                hint="For example: nerd defaults set mut_count params.dms_mode=true")
        parsed[key] = parse_value(raw)
    return parsed


def _set(table: Dict[str, Any], parts: Sequence[str], value: Any, key: str) -> None:
    here = table
    for index, part in enumerate(parts[:-1]):
        child = here.get(part)
        if child is None:
            child = here[part] = {}
        elif not isinstance(child, dict):
            raise SettingsError("%s: %s is %r, not a table." % (key, ".".join(parts[:index + 1]), child))
        here = child
    here[parts[-1]] = value


def _unset(table: Dict[str, Any], parts: Sequence[str]) -> bool:
    if len(parts) == 1:
        return table.pop(parts[0], None) is not None
    child = table.get(parts[0])
    if not isinstance(child, dict):
        return False
    removed = _unset(child, parts[1:])
    if not child:
        table.pop(parts[0], None)
    return removed


def _base_dir(scope: str, path: Path) -> Path:
    # The path rule: relative paths in experiment.toml resolve against the
    # experiment root, and in lab.toml against the lab folder.
    return path.parent.parent if scope == "experiment" else path.parent


def _apply(step: str, changes: Mapping[str, Any], *, scope: str, project: Any,
           settings: Settings) -> Tuple[Path, Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """``(file, new table, {key: {old, new}})`` for changes to one scope; validated, not written."""
    from nerd.settings.defaults import validate_defaults
    from nerd.settings.executors import scope_file
    from nerd.settings.tomlio import read_toml

    path = scope_file(scope, project=project, settings=settings)
    data = read_toml(path, "%s file" % scope) if path.exists() else {}
    table = deepcopy(((data.get("defaults") or {}).get(step)) or {})
    before = _leaves(table)
    for key, value in changes.items():
        parts = str(key).split(".")
        if value is None:
            _unset(table, parts)
        else:
            _set(table, parts, value, key)
    after = _leaves(table)
    diff = {key: {"old": before.get(key), "new": after.get(key)}
            for key in sorted(set(before) | set(after)) if before.get(key) != after.get(key)}
    if diff:
        validate_defaults({step: table} if table else {}, "%s [defaults]" % path,
                          _base_dir(scope, path))
    return path, table, diff


def check_changes(step: str, changes: Mapping[str, Any], *, scope: str, project: Any = None,
                  settings: Settings) -> None:
    """Raise SettingsError when ``changes`` would not validate (nothing is written)."""
    _apply(step_name(step), changes, scope=scope, project=project, settings=settings)


def save_defaults(step: str, changes: Mapping[str, Any], *, scope: str, project: Any = None,
                  settings: Settings, confirmed: bool = False) -> Dict[str, Any]:
    """Apply ``{dotted key: value}`` to ``[defaults.STEP]`` of one scope; None removes a key.

    The new table is validated against the step spec before anything is
    written. The lab file needs ``confirmed``. Comments elsewhere in the
    file are kept (see :func:`nerd.settings.tomlio.replace_table`).
    """
    from nerd.settings.executors import _check_file, _read_text, _restore_on_failure, _scope_header
    from nerd.settings.tomlio import replace_table

    step = step_name(step)
    if scope == "lab" and not confirmed:
        raise LabWriteNotConfirmed("This changes [defaults.%s] in the shared lab file%s." % (
            step, " %s" % settings.lab.path if settings.lab else ""))
    path, table, diff = _apply(step, changes, scope=scope, project=project, settings=settings)
    payload: Dict[str, Any] = {
        "schema_version": "1.0", "status": "saved" if diff else "unchanged", "step": step,
        "scope": scope, "file": str(path), "changes": diff, "comments_kept": True,
    }
    if not diff:
        return payload
    original = _read_text(path)
    payload["comments_kept"] = replace_table(path, ["defaults", step], table or None,
                                             header=_scope_header(scope))
    _restore_on_failure(path, original, lambda: _check_file(scope, path))
    return payload


def defaults_set(step: str, assignments: Iterable[str] = (), *, unset: Iterable[str] = (),
                 scope: str, project: Any = None, settings: Settings,
                 confirmed: bool = False) -> Dict[str, Any]:
    """``nerd defaults set STEP KEY=VALUE... [--unset KEY]``."""
    changes: Dict[str, Any] = parse_assignments(assignments)
    for key in unset:
        changes[str(key).strip()] = None
    if not changes:
        raise SettingsError("Nothing to set.",
                            hint="Give KEY=VALUE (e.g. params.dms_mode=true) or --unset KEY.")
    return save_defaults(step, changes, scope=scope, project=project, settings=settings,
                         confirmed=confirmed)
