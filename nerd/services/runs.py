"""Runs: build a step's config from defaults, a config file and flags, then plan, run or submit it.

A step (mut_count, timecourse, tempgrad, nmr_kinetic_fit) runs from a
:class:`StepRequest`: an optional config file and the overrides a command
line gives (``missing``, ``groups``, ``samples``, ``exclude``, ``uses``,
``force`` and ``key=value`` settings). :func:`build_step_config` merges

1. ``[defaults.<step>]``, the lab's then the project's (and the project's
   ``run`` settings: output folder, default executor),
2. the config file, when there is one,
3. the overrides, which win,

and checks the result exactly as a YAML config is checked (strict keys,
did-you-mean, old spellings), so an override can never set a key the
spec does not have. Each value's source is kept (``lab default``,
``experiment default``, ``experiment``, ``file``, ``flag`` or ``default``).
Override paths resolve against the working directory (or
``StepRequest.cwd``), file paths against the file.

:func:`run_step` plans (``dry_run``) or runs the step here;
:func:`submit_step` submits it on an executor. Both return a
:class:`RunOutcome`; every real run writes the resolved config into its
run directory (``.nerd-submitted-config.yaml``).
"""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from nerd.errors import ConfigError, NerdUserError, SelectionError
from nerd.services.common import PathLike, ProjectLike, names, plain

#: The steps ``nerd run`` runs; inputs are imported with ``nerd create``.
STEPS = ("mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit")
#: StepRequest field -> (the step-block key it sets, the flag that sets it).
FLAG_KEYS = {
    "missing": ("missing_only", "--missing"),
    "groups": ("reaction_groups", "--groups"),
    "samples": ("samples", "--samples"),
    "exclude": ("exclude", "--exclude"),
    "uses": ("uses", "--uses"),
    "force": ("force", "--force"),
}
#: The keys that choose what each step works on.
SELECTION_KEYS = {
    "mut_count": ("samples", "derived_samples", "reaction_groups", "missing_only"),
    "timecourse": ("reaction_groups", "missing_only"),
    "tempgrad": ("reaction_groups", "nmr_reactions", "filters"),
    "nmr_kinetic_fit": ("nmr_reactions", "missing_only"),
}
#: What replaces `nerd run create` and `nerd run nmr_create`.
CREATE_COMMANDS = {"create": "nerd create samples", "nmr_create": "nerd create nmr"}


@dataclass
class StepRequest:
    """What to run: a step, an optional config file and overrides.

    ``sets`` are ``key=value`` strings: dotted keys relative to the step's
    block (``params.n_proc=4``), or to the run block with ``run.``
    (``run.label=retry``); a leading ``<step>.`` is allowed. Values are read
    as YAML scalars or lists (``true``, ``4``, ``[a, b]``); underscores keep
    a value a string (``70_3``). ``uses`` are ``SUBJECT=res_...`` strings.
    ``executor`` is the executor profile a submission uses. ``values`` are
    step-block keys given as Python values, for callers that build a config
    rather than parse one (the review's refit); they apply after ``sets``.
    """

    step: str
    config: Optional[PathLike] = None
    missing: bool = False
    groups: Sequence[str] = ()
    samples: Sequence[str] = ()
    exclude: Sequence[str] = ()
    sets: Sequence[str] = ()
    uses: Sequence[str] = ()
    force: bool = False
    executor: Optional[str] = None
    cwd: Optional[PathLike] = None
    values: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class StepConfig:
    """A step's config, merged and checked.

    ``config`` is what the task reads (the file plus the overrides; the
    task applies the project's defaults again, as for any YAML);
    ``resolved`` is the config with the defaults, as it runs; ``sources``
    maps each dotted key of the run and step blocks to where its value
    came from; ``executor`` is the profile a submission uses (None: the
    config's ``run.executor``).
    """

    step: str
    config: Any
    resolved: Any
    sources: Dict[str, str] = field(default_factory=dict)
    config_path: Optional[Path] = None
    project_root: Optional[Path] = None
    executor: Optional[str] = None

    @property
    def label(self) -> str:
        return str((self.resolved.get("run") or {}).get("label") or "")

    def blocks(self) -> Dict[str, Any]:
        """The run and step blocks as they run (JSON types)."""
        return {"run": plain(dict(self.resolved.get("run") or {})),
                self.step: plain(dict(self.resolved.get(self.step) or {}))}

    def values(self) -> List[Tuple[str, Any, str]]:
        """(dotted key, value, source) for every value of the run and step blocks, run first."""
        found = []
        for block in ("run", self.step):
            for key, value in _leaves(self.resolved.get(block) or {}).items():
                dotted = "%s.%s" % (block, key)
                found.append((dotted, plain(value), self.sources.get(dotted, "file")))
        return found

    def to_dict(self) -> Dict[str, Any]:
        return {"step": self.step, "config_path": str(self.config_path) if self.config_path else None,
                "experiment_root": str(self.project_root) if self.project_root else None,
                "config": self.blocks(), "sources": dict(self.sources)}


@dataclass
class RunOutcome:
    """A step's :class:`nerd.tasks.service.TaskOutcome` and the config it ran with."""

    config: StepConfig
    outcome: Any

    @property
    def status(self) -> str:
        return str(self.outcome.status)

    def to_dict(self) -> Dict[str, Any]:
        """The task outcome's dict (status, task_id, run_dir, store, summary, plan) with ``config`` and
        ``sources``."""
        data = self.outcome.to_dict()
        data["config"] = self.config.blocks()
        data["sources"] = dict(self.config.sources)
        return data


# ---------------------------------------------------------------------------
# Overrides
# ---------------------------------------------------------------------------

class _ValueLoader(yaml.SafeLoader):
    """YAML scalars, except that a number never has underscores (``70_3`` is a group label)."""


_INT, _FLOAT = "tag:yaml.org,2002:int", "tag:yaml.org,2002:float"
_ValueLoader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag not in (_INT, _FLOAT)]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_ValueLoader.add_implicit_resolver(_INT, re.compile(r"^[-+]?(0|[1-9][0-9]*)$"), list("-+0123456789"))
_ValueLoader.add_implicit_resolver(
    _FLOAT, re.compile(r"^[-+]?([0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)([eE][-+]?[0-9]+)?$|^[-+]?\.(inf|Inf|INF)$"
                       r"|^\.(nan|NaN|NAN)$"), list("-+0123456789."))


def parse_value(text: str) -> Any:
    """A ``--set`` value: a YAML scalar, list or mapping; blank is None."""
    if not str(text).strip():
        return None
    try:
        return yaml.load(str(text), Loader=_ValueLoader)  # noqa: S506 - a SafeLoader subclass
    except yaml.YAMLError:
        return str(text)


def parse_set(text: str, step: str) -> Tuple[str, List[str], Any]:
    """(block, key path, value) of one ``key=value``: block is ``run`` or the step."""
    key, sep, raw = str(text).partition("=")
    parts = [part.strip() for part in key.strip().split(".")]
    if not sep or not key.strip() or any(not part for part in parts):
        raise NerdUserError("A setting is key=value; got %r." % text,
                            hint="For example params.n_proc=4, or run.label=retry for the run block.")
    block = step
    if parts[0] == "run":
        block, parts = "run", parts[1:]
    elif parts[0] == step:
        parts = parts[1:]
    if not parts:
        raise NerdUserError("A setting names a key inside a block; got %r." % text,
                            hint="For example %s.missing_only=true or run.label=retry." % step)
    return block, parts, parse_value(raw)


def _assign(target: Dict[str, Any], parts: Sequence[str], value: Any, text: str) -> None:
    for part in parts[:-1]:
        child = target.get(part)
        if child is None:
            child = target[part] = {}
        if not isinstance(child, dict):
            raise NerdUserError("Setting %s: %s is not a mapping." % (text, part),
                                hint="Set the mapping's keys one by one, or the whole value.")
        target = child
    target[parts[-1]] = value


def _uses(values: Sequence[str]) -> Dict[str, str]:
    found: Dict[str, str] = {}
    for text in values:
        subject, sep, result = str(text).partition("=")
        if not sep or not subject.strip() or not result.strip():
            raise NerdUserError("A use is SUBJECT=RESULT_ID; got %r." % text,
                                hint="For example 70_3=res_0193... (a group, sample or reaction, and the result "
                                     "it uses).")
        found[subject.strip()] = result.strip()
    return found


def overrides(request: StepRequest, step: str) -> Dict[str, Dict[str, Any]]:
    """The run and step blocks the request's overrides set: settings first, then the named flags."""
    from nerd import specs

    blocks: Dict[str, Dict[str, Any]] = {"run": {}, step: {}}
    for text in request.sets:
        block, parts, value = parse_set(text, step)
        _assign(blocks[block], parts, value, text)
    blocks[step] = _merge(blocks[step], dict(request.values or {}))
    fields = specs.OPTION_MODELS[step].model_fields
    values = {
        "missing": True if request.missing else None,
        "groups": names(request.groups) or None,
        "samples": names(request.samples) or None,
        "exclude": names(request.exclude) or None,
        "uses": _uses(request.uses) or None,
        "force": True if request.force else None,
    }
    for name, value in values.items():
        if value is None:
            continue
        key, flag = FLAG_KEYS[name]
        if key not in fields:
            applies = [FLAG_KEYS[other][1] for other in FLAG_KEYS if FLAG_KEYS[other][0] in fields]
            raise NerdUserError("%s does not apply to %s: it has no %s key." % (flag, step, key),
                                hint="%s takes %s; `nerd describe %s` lists every key."
                                     % (step, ", ".join(applies), step))
        if key == "uses":
            blocks[step].setdefault("uses", {}).update(value)
        else:
            blocks[step][key] = value
    return {block: values for block, values in blocks.items() if values}


# ---------------------------------------------------------------------------
# Building the config
# ---------------------------------------------------------------------------

def _leaves(value: Any, prefix: str = "") -> Dict[str, Any]:
    """Dotted key -> value for every non-mapping value (an empty mapping is a value)."""
    if not isinstance(value, Mapping) or (not value and prefix):
        return {prefix: value} if prefix else {}
    found: Dict[str, Any] = {}
    for key, child in value.items():
        found.update(_leaves(child, "%s.%s" % (prefix, key) if prefix else str(key)))
    return found


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    result = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _layer_defaults(project_cfg: Any, layer: str, step: str) -> Dict[str, Any]:
    settings = getattr(project_cfg, "settings", None)
    data = getattr(getattr(settings, "%s_layer" % layer, None), "data", None) or {}
    return dict((data.get("defaults") or {}).get(step) or {})


def _sources(step: str, resolved: Mapping[str, Any], source: Mapping[str, Any],
             flags: Mapping[str, Any], project_cfg: Any, built_label: bool) -> Dict[str, str]:
    """Dotted key -> where its value came from, for the run and step blocks."""
    flag_keys = set(_leaves(flags))
    file_keys = set(_leaves({key: source.get(key) or {} for key in ("run", step)}))
    project_defaults = set(_leaves({step: _layer_defaults(project_cfg, "project", step)}))
    lab_defaults = set(_leaves({step: _layer_defaults(project_cfg, "lab", step)}))
    sources: Dict[str, str] = {}
    for block in ("run", step):
        for key in _leaves(resolved.get(block) or {}):
            dotted = "%s.%s" % (block, key)
            if dotted in flag_keys:
                sources[dotted] = "flag"
            elif dotted == "run.label" and built_label:
                sources[dotted] = "default"
            elif dotted in file_keys:
                sources[dotted] = "file"
            elif dotted in project_defaults:
                sources[dotted] = "experiment default"
            elif dotted in lab_defaults:
                sources[dotted] = "lab default"
            else:
                sources[dotted] = "experiment"
    return sources


def _not_a_step_config(path: Path, step: str, source: Mapping[str, Any]) -> None:
    if step in source:
        return
    if "create" in source or "nmr_create" in source:
        command = CREATE_COMMANDS["nmr_create" if "create" not in source else "create"]
        raise ConfigError("%s imports inputs; `nerd run` runs steps." % path.name,
                          hint="Import it with `%s %s`." % (command, path.name))
    present = [name for name in STEPS if name in source]
    if present:
        raise ConfigError("%s is a %s config, not a %s config." % (path.name, present[0], step),
                          hint="Run it with `nerd run %s %s`." % (present[0], path.name))


def step_name(step: str) -> str:
    """The step a name or alias means; `create` and `nmr_create` name the command that replaced them."""
    from nerd import specs

    text = str(step or "").strip().lower()
    if text in CREATE_COMMANDS:
        raise ConfigError("`nerd run %s` was replaced by `%s`." % (text, CREATE_COMMANDS[text]),
                          hint="Import a sample sheet or create config with `nerd create samples`, NMR "
                               "reactions with `nerd create nmr`.")
    name = specs.workflow_name(text)
    if name not in STEPS:
        raise ConfigError("%s is not a step `nerd run` runs." % name, hint="Steps: %s." % ", ".join(STEPS))
    return name


def _selection_hint(step: str, project_cfg: Any) -> str:
    if step == "mut_count":
        from nerd.services.inputs import counted_lines, list_groups

        try:
            groups = list_groups(project_cfg.root if project_cfg is not None else None)
        except NerdUserError:
            groups = []
        lines = counted_lines(groups) if groups else [
            "The experiment has no reaction groups yet; import samples with `nerd create samples` first."]
        return "\n".join(lines + ["Run `nerd run mut_count --missing` to count every sample without a result, "
                                  "or name --groups G,... or --samples S,..."])
    return {
        "timecourse": "Name time-axis groups with --groups G,..., or add --missing to fit every group without "
                      "a timecourse result.",
        "tempgrad": "Name groups with --groups G,... (timecourse or endpoint data) or reactions with "
                    "--set nmr_reactions=[...] (nmr data), with --set data_source=...",
        "nmr_kinetic_fit": "Name reactions with --set nmr_reactions=[nmr_...], or add --missing to fit every "
                           "reaction without a result.",
    }[step]


def build_step_config(request: StepRequest, *, project: ProjectLike = None) -> StepConfig:
    """Merge defaults, the config file and the overrides; check the result like a YAML config.

    Raises :class:`~nerd.errors.ConfigError` for a key the spec does not
    have (with a did-you-mean) and :class:`~nerd.errors.SelectionError`
    when nothing chooses what to work on (no config file and no
    selection); both carry a hint.
    """
    from nerd.configuration import ConfigValidationError, resolve_config, validate_config
    from nerd.project import ProjectConfig, ProjectContext
    from nerd.samples import is_sheet_path
    from nerd.utils.config import LoadedConfig, _normalize_paths, load_config

    step = step_name(request.step)
    cwd = Path(request.cwd).resolve() if request.cwd is not None else Path.cwd()
    flags = overrides(request, step)
    config_path: Optional[Path] = None
    if request.config is not None:
        config_path = (cwd / Path(request.config).expanduser()).resolve()
        if is_sheet_path(config_path):
            raise ConfigError("%s is a sample sheet; `nerd run` takes a step config." % config_path.name,
                              hint="Import the sheet with `nerd create samples %s`." % config_path.name)
        source = load_config(config_path)
        _not_a_step_config(config_path, step, source)
    else:
        source = LoadedConfig({}, cwd / ("nerd-run-%s.yaml" % step))
    # Override paths resolve against the working directory: a file there would hold them.
    data = _merge(source, _normalize_paths(flags, cwd / "nerd-run.yaml"))
    authored = _merge(source.hash_data, flags)
    built_label = config_path is None and not (data.get("run") or {}).get("label")
    if built_label:
        for target in (data, authored):
            target.setdefault("run", {})["label"] = step
    for target in (data, authored):
        if target.get(step) is None:
            target[step] = {}
    config = LoadedConfig(data, source.source_path)
    config.hash_data = authored
    if isinstance(project, ProjectConfig):
        project = project.root
    context = ProjectContext(project=Path(project) if project is not None else None)
    resolved, project_cfg = resolve_config(config, context=context, executor=request.executor)
    if project_cfg is None:
        # A step reads and writes a project's stores: say so before anything else.
        context.resolve_project(config_path=config.source_path, required=True)
    if config_path is None:
        block = resolved.get(step) or {}
        if not any(block.get(key) not in (None, False, "", [], {}) for key in SELECTION_KEYS[step]):
            raise SelectionError("nerd run %s needs a config file or a selection; it was given neither." % step,
                                 hint=_selection_hint(step, project_cfg))
    try:
        validate_config(resolved, workflow=step, check_inputs=False)
    except ConfigValidationError as exc:
        if request.sets:
            raise ConfigValidationError(
                str(exc), hint="Settings are keys of the %s block (run.KEY for the run block); "
                               "`nerd describe %s` lists every key." % (step, step)) from None
        raise
    return StepConfig(step, config, resolved, _sources(step, resolved, source, flags, project_cfg, built_label),
                      config_path, Path(project_cfg.root) if project_cfg is not None else None, request.executor)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def _built(request: Any, project: ProjectLike) -> StepConfig:
    return request if isinstance(request, StepConfig) else build_step_config(request, project=project)


def _project_arg(step_config: StepConfig, project: ProjectLike) -> Any:
    from nerd.project import ProjectConfig

    if isinstance(project, ProjectConfig):
        return project.root
    return project if project is not None else step_config.project_root


def run_step(request: Any, *, project: ProjectLike = None, person: Optional[str] = None,
             dry_run: bool = False, task_id: Optional[str] = None) -> RunOutcome:
    """Plan (``dry_run``: what would be selected and run; nothing written) or run a step here.

    ``request`` is a :class:`StepRequest` or a built :class:`StepConfig`.
    A mut_count run here needs a local executor; use :func:`submit_step`
    for any other. ``task_id`` names the task (default: a new ID).
    """
    from nerd.tasks import service

    built = _built(request, project)
    kwargs: Dict[str, Any] = {"dry_run": dry_run, "project": _project_arg(built, project)}
    if task_id is not None:
        kwargs["task_id"] = task_id
    if person is not None:
        kwargs["person"] = person
    return RunOutcome(built, service.run_task(built.step, built.config, **kwargs))


def plan_step(request: Any, *, project: ProjectLike = None, person: Optional[str] = None) -> RunOutcome:
    """:func:`run_step` with ``dry_run``: ``outcome.plan`` lists the units, skips and commands."""
    return run_step(request, project=project, person=person, dry_run=True)


def submit_step(request: Any, *, project: ProjectLike = None, person: Optional[str] = None,
                executor: Optional[str] = None, task_id: Optional[str] = None) -> RunOutcome:
    """Submit a step as a durable task on ``executor`` (else the request's, else ``run.executor``).

    ``task_id`` names the task (default: a new ID).
    """
    from nerd.tasks import service

    built = _built(request, project)
    kwargs: Dict[str, Any] = {"executor": executor or built.executor, "project": _project_arg(built, project)}
    if task_id is not None:
        kwargs["task_id"] = task_id
    if person is not None:
        kwargs["person"] = person
    return RunOutcome(built, service.submit_task(built.step, built.config, **kwargs))


__all__ = [
    "STEPS", "FLAG_KEYS", "SELECTION_KEYS", "CREATE_COMMANDS", "StepRequest", "StepConfig", "RunOutcome",
    "parse_value", "parse_set", "overrides", "step_name", "build_step_config", "run_step", "plan_step",
    "submit_step",
]
