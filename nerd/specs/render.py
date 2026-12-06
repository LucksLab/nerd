"""Render specs as commented YAML templates and Markdown reference pages."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

import yaml

from .base import FieldDoc, NoOptions, StrictModel, field_docs
from .workflows import ENGINE_FAMILIES, RunOptions, WORKFLOW_SPECS, engines


#: Keys every workflow accepts; listed last in templates.
COMMON_KEYS = ("force", "qc")


def _yaml_value(value: Any) -> str:
    if hasattr(value, "value") and not isinstance(value, (str, int, float, bool)):
        value = value.value
    text = yaml.safe_dump(value, default_flow_style=True, sort_keys=False, allow_unicode=True)
    text = text.strip()
    if text.endswith("..."):
        text = text[:-3].strip()
    return text


def _describe(doc: FieldDoc) -> str:
    parts = [doc.type]
    if doc.required:
        parts.append("required")
    elif doc.default is not None and doc.model is None:
        parts.append("default %s" % _yaml_value(doc.default))
    if doc.units:
        parts.append("units %s" % doc.units)
    text = ", ".join(parts)
    return "%s. %s" % (text, doc.meaning) if doc.meaning else text + "."


def _engine_options_model(workflow: str) -> Optional[Type[StrictModel]]:
    spec = WORKFLOW_SPECS[workflow]
    if spec.engine is None:
        return None
    example = {
        doc.name: doc.example for doc in field_docs(spec.options) if doc.example is not None
    }
    name = spec.engine.selected(example)
    cls = engines(spec.engine.family).get(name or "")
    return getattr(cls, "OPTIONS", None) if cls is not None else None


def _render_fields(model: Type[StrictModel], indent: int, *, active: bool,
                   workflow: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None
                   ) -> List[str]:
    """Lines for every key of ``model``; ``active`` False comments everything out."""
    pad = " " * indent
    lines: List[str] = []
    overrides = overrides or {}
    engine_model = _engine_options_model(workflow) if workflow else None
    engine_key = WORKFLOW_SPECS[workflow].engine.options_key if workflow and WORKFLOW_SPECS[workflow].engine else None
    docs = field_docs(model)
    hidden = set(getattr(model, "TEMPLATE_HIDE", ()))
    common = [doc for doc in docs if doc.name in COMMON_KEYS]
    docs = [doc for doc in docs if doc.name not in COMMON_KEYS and doc.name not in hidden] + common
    for doc in docs:
        about = _describe(doc)
        if doc.choices:
            about += " Choices: %s." % ", ".join(str(c) for c in doc.choices)
        set_it = active and (doc.required or doc.template)
        value = overrides.get(doc.name, doc.example)
        if doc.name == engine_key and engine_model is not None:
            lines.append("%s# %s:  # %s" % (pad, doc.name, about))
            lines.extend(_commented(_render_fields(engine_model, indent + 2, active=False)))
            continue
        if doc.model is not None and value is None:
            if set_it and doc.is_list:
                lines.append("%s# %s: %s" % (pad, doc.name, about))
                lines.append("%s%s:" % (pad, doc.name))
                inner = _render_fields(doc.model, indent + 4, active=True)
                lines.extend(_as_list_item(inner, indent + 2))
            else:
                lines.append("%s# %s:  # %s" % (pad, doc.name, about))
                lines.extend(_commented(_render_fields(doc.model, indent + 2, active=False)))
            continue
        if set_it and value is not None:
            lines.append("%s# %s: %s" % (pad, doc.name, about))
            lines.append("%s%s: %s" % (pad, doc.name, _yaml_value(value)))
        else:
            shown = value if value is not None else doc.default
            lines.append("%s# %s: %s  # %s" % (pad, doc.name, _yaml_value(shown), about))
    return lines


def _commented(lines: List[str]) -> List[str]:
    out = []
    for line in lines:
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        out.append(line if stripped.startswith("#") else "%s# %s" % (" " * indent, stripped))
    return out


def _as_list_item(lines: List[str], indent: int) -> List[str]:
    """Turn the first value line of a mapping into a ``- `` list item."""
    out = []
    marked = False
    for line in lines:
        stripped = line.lstrip(" ")
        if not marked and not stripped.startswith("#"):
            out.append("%s- %s" % (" " * indent, stripped))
            marked = True
        else:
            out.append(line)
    return out


def render_template(workflow: str, *, samples_file: str = "samples.csv") -> str:
    """A commented starter config: required keys set, optional keys commented out."""
    from nerd import __version__

    spec = WORKFLOW_SPECS[workflow]
    lines = [
        "# nerd %s config (nerd %s): %s" % (workflow, __version__, spec.summary),
        "# Required keys are set; optional keys are commented out with their default.",
        "# Each comment gives the type, default, units and meaning. Relative paths",
        "# resolve against this file. 'nerd describe %s' prints the JSON Schema;" % workflow,
        ("# 'nerd create samples THIS_FILE --dry-run' shows what an import would add."
         if workflow == "create" else
         "# 'nerd run %s THIS_FILE --dry-run' shows what a run would select." % workflow),
        "run:",
    ]
    lines.extend(_render_fields(RunOptions, 2, active=True, overrides={"label": "%s-run" % workflow}))
    lines.append("%s:" % workflow)
    overrides = {"samples": samples_file} if workflow == "create" else {}
    lines.extend(_render_fields(spec.options, 2, active=True, workflow=workflow, overrides=overrides))
    if workflow == "create":
        # NMR reactions are imported by the same task, from their own block.
        lines += ["# NMR reactions go in their own block (see 'nerd describe create'):",
                  "# nmr_create:",
                  "#   reactions:  # A list of reactions, or a CSV sheet."]
        lines += ["#     %s%s" % ("- " if index == 0 else "", line) for index, line in enumerate(_NMR_EXAMPLE)]
    return "\n".join(lines) + "\n"


#: One commented NMR reaction for the create template.
_NMR_EXAMPLE = (
    "reaction_type: deg  # deg (probe degradation) or add (adduction)",
    "  temperature: 25.0  # °C",
    "  replicate: 1",
    "  num_scans: 64",
    "  time_per_read: 5.0  # min",
    "  total_kinetic_reads: 96",
    "  total_kinetic_time: 28800.0  # s",
    "  probe: dms",
    "  probe_conc: 0.01585  # M",
    "  probe_solvent: etoh",
    "  substrate: none",
    "  substrate_conc: 0.0  # M",
    "  buffer: buffer-name",
    "  nmr_machine: instrument-name",
    "  kinetic_data_dir: data/reaction-01",
    "  trace_files: {decay_trace: data/reaction-01.csv}",
)


# ---------------------------------------------------------------------------
# Markdown reference
# ---------------------------------------------------------------------------

def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(model: Type[StrictModel], prefix: str = "") -> List[str]:
    rows = ["| Key | Type | Default | Units | Meaning |", "|---|---|---|---|---|"]
    nested: List[tuple] = []
    docs = field_docs(model)
    docs = [d for d in docs if d.name not in COMMON_KEYS] + [d for d in docs if d.name in COMMON_KEYS]
    for doc in docs:
        default = "required" if doc.required else ("" if doc.default is None else "`%s`" % _yaml_value(doc.default))
        rows.append("| `%s%s` | %s | %s | %s | %s |" % (
            prefix, doc.name, _cell(doc.type), default, _cell(doc.units or ""), _cell(doc.meaning)))
        if doc.model is not None and doc.model is not NoOptions:
            nested.append(("%s%s%s" % (prefix, doc.name, "[]" if doc.is_list else ""), doc.model))
    lines = rows
    for name, sub in nested:
        lines += ["", "#### `%s`" % name, ""]
        if sub.__doc__:
            lines += [" ".join(sub.__doc__.split()), ""]
        lines += _table(sub, "")
    return lines


def _renamed(model: Type[StrictModel], prefix: str = "") -> List[tuple]:
    found = [("%s%s" % (prefix, old), new, "renamed") for old, new in model.RENAMED.items()]
    found += [("%s%s" % (prefix, old), why, "removed") for old, why in model.REMOVED.items()]
    for doc in field_docs(model):
        if doc.model is not None:
            found += _renamed(doc.model, "%s%s." % (prefix, doc.name))
    return found


def _options_section(name: str, cls: type, level: str = "###") -> List[str]:
    options = getattr(cls, "OPTIONS", NoOptions)
    summary = " ".join((cls.__doc__ or "").split())
    lines = ["%s `%s`" % (level, name), ""]
    if summary:
        lines += [summary, ""]
    if not getattr(cls, "available", True):
        lines += ["Not implemented yet; selecting it is an error.", ""]
    if not options.model_fields:
        lines += ["Takes no options.", ""]
    else:
        lines += _table(options) + [""]
    if getattr(options, "PASS_THROUGH", None):
        lines += ["Pass-through: %s" % options.PASS_THROUGH, ""]
    renamed = _renamed(options)
    if renamed:
        lines += ["Old spellings (errors):", ""]
        lines += ["- `%s`: %s `%s`" % (old, kind, new) if kind == "renamed" else
                  "- `%s`: removed; %s" % (old, new) for old, new, kind in renamed]
        lines.append("")
    return lines


GENERATED = ("<!-- Generated by scripts/gen_docs.py from nerd/specs; do not edit. "
             "Run `python scripts/gen_docs.py` after changing a spec. -->")


def render_workflow_doc(workflow: str) -> str:
    spec = WORKFLOW_SPECS[workflow]
    lines = [GENERATED, "", "# `%s` reference" % workflow, "", spec.summary, ""]
    if spec.options.__doc__:
        lines += [" ".join(spec.options.__doc__.split()), ""]
    lines += ["- Task: `%s`" % spec.task.replace(":", "."),
              "- Requires: %s" % (", ".join(spec.requires).replace("|", " or ") or "nothing"),
              "- Produces: %s" % (", ".join(spec.produces) or "nothing"), "",
              ("Import it with `nerd create samples CONFIG` (add `--dry-run` to see what it would add)."
               if workflow == "create" else
               "Run it with `nerd run %s CONFIG` (add `--dry-run` to see what it would select)." % workflow),
              "Start a config with `nerd config init %s`." % workflow, "",
              "## Keys", ""]
    lines += _table(spec.options, "")
    keys, message = spec.options.REQUIRE_ONE_OF
    if keys:
        lines += ["", "At least one of %s must be set." % ", ".join("`%s`" % k for k in keys)]
    renamed = _renamed(spec.options)
    if renamed:
        lines += ["", "## Old spellings", "",
                  "These keys are errors; the message names the replacement.", "",
                  "| Old key | Status | Use instead |", "|---|---|---|"]
        lines += ["| `%s` | %s | %s |" % (old, kind, _cell(new)) for old, new, kind in renamed]
    if workflow == "create":
        from .workflows import NmrCreateOptions

        lines += ["", "## The `nmr_create` block", "",
                  "`nerd create samples CONFIG` also imports a config's `nmr_create:` block; "
                  "`nerd create nmr CONFIG` imports a config that must hold one.", ""]
        lines += [" ".join((NmrCreateOptions.__doc__ or "").split()), ""]
        lines += _table(NmrCreateOptions, "")
    if spec.engine is not None:
        lines += ["", "## Engines", "",
                  "Choose with `%s`; options go under `%s`. Unknown option keys are errors."
                  % (spec.engine.key, spec.engine.options_key), ""]
        for name, cls in sorted(engines(spec.engine.family).items()):
            lines += _options_section(name, cls)
    if spec.qc_checks:
        lines += ["", "## QC checks", "",
                  "Thresholds go under `%s.qc` (see [QC checks](../cli/qc.md))." % workflow, "",
                  "| Check | Passes when | Observes |", "|---|---|---|"]
        for name, check in spec.qc_checks.items():
            lines.append("| `%s` | %s | %s |" % (
                name, "higher" if check.comparator == ">=" else "lower", _cell(check.observes)))
    return "\n".join(lines).rstrip() + "\n"


def render_engines_doc() -> str:
    lines = [GENERATED, "", "# Engines and plugins", "",
             "Every engine declares an `OPTIONS` spec; unknown option keys are errors.", ""]
    owners = {spec.engine.family: (name, spec.engine) for name, spec in WORKFLOW_SPECS.items()
              if spec.engine is not None}
    for family in ENGINE_FAMILIES:
        workflow, slot = owners[family]
        lines += ["## %s (`%s.%s`)" % (workflow, workflow, slot.key), "",
                  "Options go under `%s.%s`." % (workflow, slot.options_key), ""]
        for name, cls in sorted(engines(family).items()):
            lines += _options_section(name, cls)
    return "\n".join(lines).rstrip() + "\n"


def render_index_doc() -> str:
    lines = [GENERATED, "", "# Workflow reference", "",
             "One page per workflow, generated from its spec, plus [engines](engines.md).", "",
             "| Workflow | Summary | Requires | Produces |", "|---|---|---|---|"]
    for name, spec in WORKFLOW_SPECS.items():
        lines.append("| [`%s`](%s.md) | %s | %s | %s |" % (
            name, name, spec.summary, ", ".join(spec.requires).replace("|", " or ") or "-",
            ", ".join(spec.produces) or "-"))
    from .workflows import ALIASES, REMOVED_WORKFLOWS

    lines += ["", "`create` is imported with `nerd create samples|nmr`, not `nerd run`. "
              "`nerd describe` and `nerd config init` also accept %s." % ", ".join(
                  "`%s` for `%s`" % item for item in sorted(ALIASES.items())), "",
              "0.2 workflow names are errors, as workflow arguments and as config blocks:", ""]
    lines += ["- %s" % message for message in REMOVED_WORKFLOWS.values()]
    return "\n".join(lines) + "\n"


def reference_docs() -> Dict[str, str]:
    """``{relative path under docs/reference: content}``."""
    pages = {"index.md": render_index_doc(), "engines.md": render_engines_doc()}
    for name in WORKFLOW_SPECS:
        pages["%s.md" % name] = render_workflow_doc(name)
    return pages
