"""Every config key a task reads is declared in its workflow (or engine) spec.

The test parses each task module and collects the string keys read from
the config-derived mappings (``block.get("x")``, ``inputs["x"]``,
``"x" in filters``...). Each must be a key declared somewhere in the
workflow's spec tree, an engine option, or one of the task's own internal
keys listed below (values ``prepare()`` computes and stores in ``inputs``).
"""

import ast
from pathlib import Path

import pytest

from nerd.specs import WORKFLOW_SPECS, engines
from nerd.specs.base import all_field_names
from nerd.specs.workflows import RunOptions

TASKS = Path(__file__).resolve().parents[1] / "nerd" / "pipeline" / "tasks"

#: Names of local variables that hold the workflow block or something derived from it.
RECEIVERS = {
    "block", "mc", "inputs", "probe", "filters", "options", "entry", "param_opts", "tool_cfg",
    "engine_options_template", "reaction", "create_cfg", "cfg_block", "data", "original",
    "residual", "options_for_rg",
}

#: Keys a task computes in prepare() (or reads from a database row) and then reads back.
INTERNAL = {
    # create.prepare() maps the plural sections to singular internal keys.
    "create": {"buffer", "construct", "sequencing_run", "rg_id"},
    "mut_count": {"_container_execution", "_resolved_sample_ids_by_name",
                  "_scope_resolution_cache", "_shared_filesystem", "id"},
    "nmr_create": set(),
    # prepare() normalizes nmr_reactions to reaction_ids and species to species_list.
    "nmr_kinetic_fit": {"fit_params", "reaction_ids", "species_list"},
    # sample_name is a key inside a samples_file, not in the config.
    "drop": {"missing_policy", "sample_name", "sample_names"},
    "probe_timecourse": {"_groups_resolved", "fmod", "metadata", "rg_ids", "valtypes"},
    # Per-series aggregation dicts built from database rows.
    "tempgrad_fit": {
        "buffer_disp", "buffer_name", "construct_disp", "construct_disps_set",
        "construct_ids_set", "construct_name", "construct_names_set", "construct_version",
        "done_by", "group_key", "group_label", "group_labels", "group_values", "kobs_values",
        "log_errs", "log_kappa", "log_kappa_values", "log_kdeg_values", "log_kobs", "nt_base",
        "nt_bases", "nt_ids", "nt_site", "nt_sites", "point_metadata", "point_nt_ids",
        "point_rg_ids", "probe_conc", "replicates", "rg_ids", "temps", "valtypes",
    },
}

#: Modules whose reads belong to a workflow.
MODULES = {
    "create": ["create.py"],
    "mut_count": ["mut_count.py"],
    "nmr_create": ["nmr_create.py"],
    "nmr_kinetic_fit": ["nmr_kinetic_fit.py", "nmr_deg_kinetics.py", "nmr_add_kinetics.py"],
    "drop": ["drop.py"],
    "probe_timecourse": ["timecourse.py"],
    "tempgrad_fit": ["tempgrad_fit.py"],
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


def _declared(workflow: str):
    spec = WORKFLOW_SPECS[workflow]
    names = all_field_names(spec.options) | all_field_names(RunOptions)
    if spec.engine is not None:
        for cls in engines(spec.engine.family).values():
            names |= all_field_names(cls.OPTIONS)
    return names


@pytest.mark.parametrize("workflow", list(WORKFLOW_SPECS))
def test_every_key_a_task_reads_is_declared(workflow):
    read = set()
    for module in MODULES[workflow]:
        read |= _keys_read(TASKS / module)
    undeclared = sorted(read - _declared(workflow) - INTERNAL[workflow])
    assert undeclared == [], (
        "%s reads keys its spec does not declare: %s. Declare them in nerd/specs "
        "(or, for values prepare() computes, add them to INTERNAL here)." % (workflow, undeclared))


@pytest.mark.parametrize("workflow", list(WORKFLOW_SPECS))
def test_old_spellings_are_not_read_any_more(workflow):
    options = WORKFLOW_SPECS[workflow].options
    old = set(options.RENAMED) | set(options.REMOVED)
    for module in MODULES[workflow]:
        tree = ast.parse((TASKS / module).read_text())
        literals = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "get" and isinstance(node.func.value, ast.Name) \
                    and node.func.value.id in {"block", "mc"} and node.args \
                    and isinstance(node.args[0], ast.Constant):
                literals.add(node.args[0].value)
        assert not (literals & old), (module, sorted(literals & old))
