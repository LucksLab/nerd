"""Every config key a task reads is declared in its workflow (or engine) spec.

A 0.3 task reads its block through the validated option model
(``self.options.x``), so most reads are attribute reads, and pydantic
refuses an undeclared one at run time. The few dict reads left (engine
options, tool params, plan details) are found by parsing each task and step
module for string keys read from the config-derived mappings
(``block.get("x")``, ``inputs["x"]``, ``"x" in filters``...). Each must be a
key declared somewhere in the workflow's spec tree, an engine option, or one
of the internal keys listed below (values the task computes and reads back).
"""

import ast
from pathlib import Path

import pytest

from nerd.specs import WORKFLOW_SPECS, engines
from nerd.specs.base import all_field_names
from nerd.specs.workflows import RunOptions

NERD = Path(__file__).resolve().parents[1] / "nerd"

#: Names of local variables that hold the workflow block or something derived from it.
RECEIVERS = {
    "block", "mc", "inputs", "probe", "filters", "options", "entry", "param_opts", "tool_cfg",
    "engine_options_template", "reaction", "create_cfg", "cfg_block", "data", "original",
    "residual", "options_for_rg", "params", "engine_options", "tool",
}

#: Keys a task computes (or reads from a store row) and then reads back.
INTERNAL = {
    "create": set(),
    "mut_count": set(),
    "timecourse": {"metadata", "points"},
    "nmr_kinetic_fit": set(),
    "tempgrad": {"model", "view"},
}

#: Modules whose reads belong to a workflow: its task and its step.
MODULES = {
    "create": ["tasks/create.py"],
    "mut_count": ["tasks/mut_count.py", "steps/mut_count.py"],
    "timecourse": ["tasks/timecourse.py", "steps/timecourse.py"],
    "nmr_kinetic_fit": ["tasks/nmr_kinetic_fit.py", "steps/nmr_kinetic_fit.py"],
    "tempgrad": ["tasks/tempgrad.py", "steps/tempgrad.py"],
}


def _keys_read(path: Path):
    tree = ast.parse(path.read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in {"get", "pop", "setdefault"} \
                and isinstance(node.func.value, ast.Name) and node.func.value.id in RECEIVERS \
                and node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            found.add(node.args[0].value)
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) \
                and node.value.id in RECEIVERS and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, str) and isinstance(node.ctx, ast.Load):
            found.add(node.slice.value)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 \
                and isinstance(node.ops[0], (ast.In, ast.NotIn)) \
                and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str) \
                and isinstance(node.comparators[0], ast.Name) \
                and node.comparators[0].id in RECEIVERS:
            found.add(node.left.value)
    return found


def _option_attributes(path: Path):
    """``self.options.x`` and ``options.x`` reads (methods of the model excluded)."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Attribute):
            continue
        owner = node.value
        if (isinstance(owner, ast.Attribute) and owner.attr == "options") or \
                (isinstance(owner, ast.Name) and owner.id == "options"):
            found.add(node.attr)
    return found - {"get", "pop", "items", "keys", "values", "model_dump", "model_fields"}


def _methods(workflow: str):
    """The option model's methods (``fit_specs()``...): attributes, but not keys."""
    model = WORKFLOW_SPECS[workflow].options
    return {name for name in dir(model) if not name.startswith("_") and callable(getattr(model, name, None))}


def _declared(workflow: str):
    spec = WORKFLOW_SPECS[workflow]
    names = all_field_names(spec.options) | all_field_names(RunOptions) | _methods(workflow)
    if spec.engine is not None:
        for cls in engines(spec.engine.family).values():
            names |= all_field_names(cls.OPTIONS)
    return names


def test_every_workflow_has_its_modules_listed():
    assert set(MODULES) == set(WORKFLOW_SPECS)


@pytest.mark.parametrize("workflow", list(WORKFLOW_SPECS))
def test_every_key_a_task_reads_is_declared(workflow):
    read = set()
    for module in MODULES[workflow]:
        read |= _keys_read(NERD / module) | _option_attributes(NERD / module)
    undeclared = sorted(read - _declared(workflow) - INTERNAL[workflow])
    assert undeclared == [], (
        "%s reads keys its spec does not declare: %s. Declare them in nerd/specs "
        "(or, for values the task computes, add them to INTERNAL here)." % (workflow, undeclared))


@pytest.mark.parametrize("workflow", list(WORKFLOW_SPECS))
def test_old_spellings_are_not_read_any_more(workflow):
    options = WORKFLOW_SPECS[workflow].options
    old = set(options.RENAMED) | set(options.REMOVED)
    for module in MODULES[workflow]:
        # The block is read through the model, so its attributes are the top-level keys read.
        literals = _option_attributes(NERD / module) - _methods(workflow)
        assert not (literals & old), (module, sorted(literals & old))
