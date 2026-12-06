"""Workflow and engine specs: the single source of truth for config keys.

Use :func:`block_errors` to validate one workflow block, :func:`engine_specs`
to list engines with their options, and :func:`workflow_schema` /
:func:`engine_schema` for JSON Schema (``nerd describe --json``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple, Type

from pydantic import ValidationError

from .base import NoOptions, StrictModel, format_errors, model_errors, suggest
from .workflows import (
    ALIASES, ENGINE_FAMILIES, OPTION_MODELS, REMOVED_WORKFLOWS, ROOT_SECTIONS, SECTION_MODELS, WORKFLOW_SPECS,
    WORKFLOW_STEPS, WORKFLOWS, EngineSlot, RunOptions, WorkflowOptions, WorkflowSpec, as_list, block_of,
    check_root_sections, engines, parse_options, removed_workflow_error, workflow_name,
)

__all__ = [
    "ALIASES", "ENGINE_FAMILIES", "OPTION_MODELS", "REMOVED_WORKFLOWS", "ROOT_SECTIONS", "SECTION_MODELS",
    "WORKFLOW_SPECS", "WORKFLOW_STEPS", "WORKFLOWS", "EngineSlot", "RunOptions", "WorkflowOptions",
    "WorkflowSpec", "as_list", "block_errors", "block_of", "check_root_sections", "engine_class",
    "engine_specs", "engine_schema", "engines", "model_errors", "parse_options", "removed_workflow_error",
    "suggest", "workflow_name", "workflow_schema",
]


def engine_class(spec: WorkflowSpec, block: Mapping[str, Any]) -> Tuple[Optional[str], Optional[type], List[str]]:
    """The engine a block selects, its class, and any problem selecting it."""
    slot = spec.engine
    if slot is None:
        return None, None, []
    name = slot.selected(block)
    if name is None:
        return None, None, []
    registry = engines(slot.family)
    cls = registry.get(name)
    if cls is None:
        return name, None, ["%s.%s: unknown %s %r.%s Available: %s." % (
            spec.name, slot.key, slot.key, name, suggest(name, registry),
            ", ".join(sorted(registry)))]
    if not getattr(cls, "available", True):
        usable = sorted(key for key, item in registry.items() if getattr(item, "available", True))
        return name, cls, ["%s.%s: %r is not implemented yet; available: %s." % (
            spec.name, slot.key, name, ", ".join(usable))]
    return name, cls, []


def block_errors(workflow: str, block: Any) -> List[str]:
    """Every problem with one workflow block (or ``nmr_create`` section), including its engine options."""
    if workflow in REMOVED_WORKFLOWS:
        return [REMOVED_WORKFLOWS[workflow]]
    if workflow in SECTION_MODELS:
        return model_errors(SECTION_MODELS[workflow], block, workflow)
    spec = WORKFLOW_SPECS[workflow]
    if block is None:
        block = {}
    if not isinstance(block, Mapping):
        return ["%s must be a mapping." % workflow]
    errors = model_errors(spec.options, block, workflow)
    if spec.engine is not None:
        name, cls, problems = engine_class(spec, block)
        errors.extend(problems)
        if cls is not None and not problems:
            options = block.get(spec.engine.options_key)
            if options is not None and not isinstance(options, Mapping):
                errors.append("%s.%s must be a mapping." % (workflow, spec.engine.options_key))
            else:
                errors.extend(model_errors(
                    getattr(cls, "OPTIONS", NoOptions), options or {},
                    "%s.%s" % (workflow, spec.engine.options_key)))
    return list(dict.fromkeys(errors))


def engine_specs(family: Optional[str] = None) -> Dict[str, Tuple[str, type]]:
    """``{engine name: (family, class)}`` for one family or all of them."""
    found: Dict[str, Tuple[str, type]] = {}
    for name in ([family] if family else list(ENGINE_FAMILIES)):
        for engine, cls in sorted(engines(name).items()):
            found[engine] = (name, cls)
    return found


def engine_summary(cls: type) -> str:
    doc = (cls.__doc__ or "").strip().splitlines()
    return doc[0].strip() if doc else ""


def engine_schema(name: str) -> Dict[str, Any]:
    family, cls = engine_specs()[name]
    options = getattr(cls, "OPTIONS", NoOptions)
    schema = options.model_json_schema()
    schema["title"] = "%s engine options" % name
    schema["description"] = engine_summary(cls) or schema.get("description", "")
    schema["x-nerd-family"] = family
    schema["x-nerd-available"] = bool(getattr(cls, "available", True))
    if getattr(options, "PASS_THROUGH", None):
        schema["x-nerd-pass-through"] = options.PASS_THROUGH
    return schema


def families_for(workflow: str) -> List[str]:
    spec = WORKFLOW_SPECS[workflow]
    return [spec.engine.family] if spec.engine else []


def workflow_schema(workflow: str) -> Dict[str, Any]:
    """JSON Schema of a workflow block, with its engines' option schemas attached."""
    spec = WORKFLOW_SPECS[workflow]
    schema = spec.options.model_json_schema()
    schema["title"] = workflow
    schema["description"] = spec.summary
    schema["x-nerd-requires"] = list(spec.requires)
    schema["x-nerd-produces"] = list(spec.produces)
    schema["x-nerd-qc-checks"] = {
        name: {"comparator": check.comparator, "observes": check.observes,
               "params": list(check.params)}
        for name, check in spec.qc_checks.items()
    }
    renamed = _renamed_keys(spec.options)
    if renamed:
        schema["x-nerd-renamed"] = renamed
    if spec.engine is not None:
        embedded = {}
        for name in engine_specs(spec.engine.family):
            engine = engine_schema(name)
            # Hoist nested definitions so every "#/$defs/..." resolves from the root.
            schema.setdefault("$defs", {}).update(engine.pop("$defs", {}))
            embedded[name] = engine
        schema["x-nerd-engine"] = {
            "key": spec.engine.key, "options_key": spec.engine.options_key, "engines": embedded,
        }
    return schema


def _renamed_keys(model: type, prefix: str = "") -> Dict[str, str]:
    from .base import field_docs

    found = {("%s%s" % (prefix, old)): new for old, new in getattr(model, "RENAMED", {}).items()}
    for doc in field_docs(model):
        if doc.model is not None:
            found.update(_renamed_keys(doc.model, "%s%s." % (prefix, doc.name)))
    return found
