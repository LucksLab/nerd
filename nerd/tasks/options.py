"""The config blocks the 0.3 tasks read.

Keys keep the spelling of :mod:`nerd.specs.workflows` where their meaning is
unchanged (``plugin``, ``tool``, ``params``, ``reaction_groups``,
``engine_options``, ``rounds``, ``min_points``, ...). Keys whose meaning
changed with the stores use the plan's words:

``force``
    Make new result versions even when identical ones exist. Replaces
    ``force_run`` and ``overwrite`` (both renamed): results are never
    overwritten, so the two meant the same thing.
``exclude``
    Samples to leave out. Each result lists them as uses with role
    ``excluded``. Replaces 0.2's ``drop`` flags and ``include_dropped_samples``:
    a sample you dropped in 0.2 is one you name here, and
    ``include_dropped_samples: true`` is simply not naming it.
``uses``
    The upstream result a subject uses instead of the most recent one:
    ``{sample: res_...}`` for timecourse, ``{reaction group, NMR reaction
    or sample: res_...}`` for tempgrad. Replaces ``fmod_run_id``.
``owner``
    Use only this person's upstream results (default: anyone's most recent).

These models live here rather than in the specs so the 0.2 workflows keep
validating exactly as before until A4c switches ``nerd run`` over; the
switch can move them into :data:`nerd.specs.WORKFLOW_SPECS`.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Literal, Mapping, Optional, Tuple, Type, Union

from pydantic import field_validator, model_validator
from pydantic_core import PydanticCustomError

from nerd.errors import ConfigError
from nerd.specs import model_errors
from nerd.specs.base import StrictModel, opt, suggest
from nerd.specs.workflows import RunOptions, ToolOptions

Names = Union[List[str], str]
Refs = Union[List[Union[int, str]], int, str]

_RG_RENAMED = {
    "rg_ids": "reaction_groups", "reaction_group_ids": "reaction_groups", "rg": "reaction_groups",
    "reaction_group": "reaction_groups", "rg_id": "reaction_groups", "reaction_group_id": "reaction_groups",
}
_FORCE_RENAMED = {"force_run": "force", "overwrite": "force"}

#: Workflow names (the config block) of the tasks, and the step each records.
WORKFLOW_STEPS: Dict[str, Optional[str]] = {
    "create": None,
    "mut_count": "mut_count",
    "probe_timecourse": "timecourse",
    "tempgrad_fit": "tempgrad",
    "nmr_kinetic_fit": "nmr_kinetic_fit",
}
#: Step names accepted for a workflow name.
ALIASES = {"timecourse": "probe_timecourse", "tempgrad": "tempgrad_fit"}


def _plain(message: str) -> PydanticCustomError:
    return PydanticCustomError("plain", message)


def as_list(value: Any) -> List[str]:
    """``x`` or ``[x, y]`` as a list of non-empty strings."""
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple, set)) else [value]
    return [str(item).strip() for item in items if str(item).strip()]


def workflow_name(name: str) -> str:
    """A workflow name from a workflow or step name; an unknown one is an error."""
    text = str(name or "").strip().lower()
    text = ALIASES.get(text, text)
    if text not in WORKFLOW_STEPS:
        known = sorted(WORKFLOW_STEPS) + sorted(ALIASES)
        raise ConfigError("No task for workflow %r.%s" % (name, suggest(text, known)),
                          hint="Tasks: %s." % ", ".join(sorted(WORKFLOW_STEPS)))
    return text


class TaskOptions(StrictModel):
    """Keys every task block accepts."""

    WORKFLOW: ClassVar[str] = ""
    RENAMED = dict(_FORCE_RENAMED)

    force: bool = opt(False, "Make new result versions even when identical results exist.")
    qc: Optional[Dict[str, Any]] = opt(None, "QC thresholds: check name -> {warn, fail} (see docs/cli/qc.md).")

    @field_validator("qc")
    @classmethod
    def _check_qc(cls, value: Any) -> Any:
        from nerd.qc import QCConfigError, validate_block

        try:
            validate_block(cls.WORKFLOW, value, "%s.qc" % cls.WORKFLOW)
        except QCConfigError as exc:
            raise _plain(str(exc)) from exc
        return value


# ---------------------------------------------------------------------------
# mut_count
# ---------------------------------------------------------------------------

class MutCountTaskOptions(TaskOptions):
    """Count mutations per sample; one result per sample (or derived sample)."""

    WORKFLOW = "mut_count"
    RENAMED = {
        **_FORCE_RENAMED, **_RG_RENAMED, "sample_names": "samples", "threads": "params.n_proc",
        "amplicon": "params.amplicon", "dms_mode": "params.dms_mode", "output_N7": "params.output_N7",
        "output_parsed_mutations": "params.output_parsed_mutations",
        "per_read_histograms": "params.per_read_histograms", "unpaired_mode": "params.unpaired_mode",
    }
    REMOVED = {"dry_run": "run the task with dry_run=True (nerd run --dry-run) to see the commands."}

    plugin: str = opt("shapemapper", "mut_count plugin.")
    tool: Optional[ToolOptions] = opt(None, "Which ShapeMapper binary or container to run.")
    params: Optional[Dict[str, Any]] = opt(None, "Plugin options (see the plugin's options).")
    samples: Optional[Names] = opt(None, "Samples (names or smp_ IDs) to count.")
    derived_samples: Optional[Names] = opt(None, "Derived samples (child names or IDs) to materialize and count.")
    reaction_groups: Optional[Refs] = opt(None, "Reaction groups (labels or grp_ IDs) whose samples to count.")
    exclude: Optional[Names] = opt(None, "Samples to leave out of the reaction groups named.")
    missing_only: bool = opt(False, "Only samples without a mut_count result yet (all samples when none are named).")
    owner: Optional[str] = opt(None, "With missing_only: count only this person's results as existing.")

    @model_validator(mode="after")
    def _something(self) -> "MutCountTaskOptions":
        if not (self.samples or self.derived_samples or self.reaction_groups or self.missing_only):
            raise _plain("mut_count needs samples, derived_samples, reaction_groups, or missing_only: true.")
        return self


# ---------------------------------------------------------------------------
# probe_timecourse
# ---------------------------------------------------------------------------

_ENGINE_OPTION_KEYS = {
    "initial_kdeg", "initial_log_kdeg", "kdeg_initial", "log_kdeg_initial", "constrained_kdeg",
    "constrained_log_kdeg", "global_profiled_bounds", "global_profiled_bounds_lo", "global_profiled_bounds_hi",
}


class TimecourseTaskOptions(TaskOptions):
    """Fit each time-axis reaction group's timecourse; one result per group."""

    WORKFLOW = "probe_timecourse"
    RENAMED = {**_FORCE_RENAMED, **_RG_RENAMED, "RT_protocol": "rt_protocol", "nt_ids": "sites"}
    REMOVED = {
        "include_dropped_samples": "0.3 has no drop flags. Name the samples to leave out in `exclude`; "
                                   "a sample not named there is fitted.",
        "fmod_run_id": "name the mut_count result a sample uses in `uses` (sample: res_...).",
    }

    engine: str = opt("python_baseline", "Timecourse engine.")
    engine_options: Optional[Dict[str, Any]] = opt(
        None, "Engine options; initialize_kdeg_arrhenius seeds kdeg from a tempgrad Arrhenius fit.")
    rounds: Optional[Names] = opt(None, "Rounds to run, in order (default round1_free, round2_global, "
                                        "round3_constrained).")
    reaction_groups: Optional[Refs] = opt(None, "Time-axis reaction groups (labels or grp_ IDs) to fit.")
    missing_only: bool = opt(False, "Only groups without a timecourse result yet (all groups when none are named).")
    valtype: Names = opt("modrate", "fmod value type(s) to fit.")
    sites: Optional[Union[int, List[int]]] = opt(None, "Only these sites.")
    outliers: Optional[Names] = opt(None, "Points to leave out, as [GROUP:]SAMPLE:SITE_BASE:VALTYPE.")
    rt_protocol: Optional[Names] = opt(None, "Only samples with these RT protocols; others are excluded.")
    done_by: Optional[Names] = opt(None, "Only samples done by these people; others are excluded.")
    min_points: int = opt(3, "Skip sites with fewer time points.")
    global_metadata: Optional[Dict[str, Any]] = opt(None, "Free-form notes stored with each fit.")
    exclude: Optional[Names] = opt(None, "Samples (names or IDs) to leave out of their groups.")
    uses: Optional[Dict[str, str]] = opt(None, "Sample -> the mut_count result ID it uses.")
    owner: Optional[str] = opt(None, "Use only this person's mut_count results.")

    @field_validator("global_metadata")
    @classmethod
    def _no_engine_options(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            moved = sorted(str(key) for key in value if str(key) in _ENGINE_OPTION_KEYS)
            if moved:
                raise _plain("probe_timecourse.global_metadata: %s" % " ".join(
                    "`global_metadata.%s` was renamed `engine_options.%s`." % (key, key) for key in moved))
        return value

    @model_validator(mode="after")
    def _something(self) -> "TimecourseTaskOptions":
        if not (self.reaction_groups or self.missing_only):
            raise _plain("probe_timecourse needs reaction_groups or missing_only: true.")
        return self


# ---------------------------------------------------------------------------
# tempgrad_fit
# ---------------------------------------------------------------------------

class TempgradFilters(StrictModel):
    """Which upstream results become series, when no groups or reactions are named."""

    RENAMED = {"buffer_id": "buffer", "construct_id": "construct", "nt_id": "sites", "valtype": "valtypes"}
    REMOVED = {
        "plugin": "every nmr_kinetic_fit result of a reaction is a candidate; choose one in `uses`.",
        "model": "every nmr_kinetic_fit result of a reaction is a candidate; choose one in `uses`.",
        "reaction_group": "name the groups in tempgrad_fit.reaction_groups.",
        "base": "name the sites in filters.sites.",
        "melt_threshold_c": "use temperature_min.",
    }

    reaction_type: Optional[str] = opt(None, "NMR: deg or add.")
    substrate: Optional[str] = opt(None, "NMR: the reactions' substrate (none for degradation).")
    buffer: Optional[str] = opt(None, "Buffer name, disp_name or buf_ ID.")
    construct: Optional[Names] = opt(None, "timecourse: construct disp_name(s), name(s) or con_ ID(s).")
    probe: Optional[str] = opt(None, "timecourse: probe name or prb_ ID.")
    probe_concentration: Optional[float] = opt(None, "timecourse: probe concentration.", units="M")
    rt_protocol: Optional[str] = opt(None, "timecourse: RT protocol.")
    done_by: Optional[Names] = opt(None, "timecourse: groups whose samples were done by these people.")
    valtypes: Optional[Names] = opt(None, "timecourse/endpoint: value type(s) (default modrate).")
    sites: Optional[Union[int, List[int]]] = opt(None, "timecourse/endpoint: only these sites.")
    fit_kind: str = opt("best", "timecourse: which round's kobs: best, or a round name.")
    min_points: Optional[int] = opt(None, "Fewest temperatures a curve needs to be fitted (default 3).")
    temperature_min: Optional[float] = opt(None, "Lowest temperature to use.", units="°C")
    temperature_max: Optional[float] = opt(None, "Highest temperature to use.", units="°C")


class TempgradFit(StrictModel):
    """One engine fit of a series."""

    mode: Literal["arrhenius", "two_state_melt"] = opt(meaning="Model family.")
    view: Optional[str] = opt(None, "endpoint: reactivity or rate.")
    engine: Optional[str] = opt(None, "Engine (default arrhenius_python or two_state_melt).")
    engine_options: Optional[Dict[str, Any]] = opt(None, "Engine options.")
    model: Optional[Literal["free_kadd", "global_kadd"]] = opt(None, "two_state_melt model.")


class TempgradTaskOptions(TaskOptions):
    """Fit temperature series; one result per series (one set of conditions)."""

    WORKFLOW = "tempgrad_fit"
    RENAMED = {**_FORCE_RENAMED, **_RG_RENAMED, "reactions": "nmr_reactions", "use_probe_tc": "data_source"}
    REMOVED = {
        "group_by": "every set of conditions is its own series; filters choose which.",
        "series": "series given in the config are not results of other steps; fit them with the engine directly.",
        "fit_name": "a series is identified by its key; use the result ID.",
        "seed_from_fit": "not supported by the 0.3 tasks yet.",
        "outliers": "not supported by tempgrad yet; leave the group or reaction out instead.",
        "temperature_unit": "temperatures are in °C.",
    }

    data_source: Literal["nmr", "timecourse", "probe_tc", "endpoint"] = opt(
        meaning="Where the points come from: nmr fits, timecourse fits (probe_tc), or endpoint samples.")
    mode: Optional[Literal["arrhenius", "two_state_melt"]] = opt(None, "Model family of the one fit.")
    engine: Optional[str] = opt(None, "Engine of the one fit.")
    engine_options: Optional[Dict[str, Any]] = opt(None, "Engine options of the one fit.")
    model: Optional[Literal["free_kadd", "global_kadd"]] = opt(None, "two_state_melt model of the one fit.")
    view: Optional[str] = opt(None, "endpoint: which view the one fit uses (reactivity or rate).")
    fits: Optional[List[TempgradFit]] = opt(None, "Several fits (instead of mode/engine/...).")
    reaction_groups: Optional[Refs] = opt(None, "timecourse: one time-axis group per temperature; "
                                                "endpoint: one temperature-axis group.")
    nmr_reactions: Optional[Names] = opt(None, "nmr: reactions (nmr_ IDs or kinetic data folders).")
    filters: Optional[TempgradFilters] = opt(None, "Choose the series when no groups or reactions are named.")
    exclude: Optional[Names] = opt(None, "endpoint: samples to leave out.")
    uses: Optional[Dict[str, str]] = opt(None, "Group, reaction or sample -> the result ID it uses.")
    owner: Optional[str] = opt(None, "Use only this person's upstream results.")
    metadata: Optional[Dict[str, Any]] = opt(None, "Free-form notes stored with the series.")

    @model_validator(mode="after")
    def _one_way(self) -> "TempgradTaskOptions":
        single = [key for key in ("mode", "engine", "engine_options", "model", "view") if getattr(self, key)]
        if self.fits and single:
            raise _plain("tempgrad_fit: give either fits or %s, not both." % ", ".join(single))
        return self

    def fit_specs(self) -> List[Dict[str, Any]]:
        if self.fits:
            return [{k: v for k, v in fit.model_dump().items() if v is not None} for fit in self.fits]
        if self.mode is None:
            return []
        spec = {"mode": self.mode, "engine": self.engine, "engine_options": self.engine_options,
                "model": self.model, "view": self.view}
        return [{k: v for k, v in spec.items() if v is not None}]

    @property
    def source(self) -> str:
        return "timecourse" if self.data_source == "probe_tc" else str(self.data_source)


# ---------------------------------------------------------------------------
# nmr_kinetic_fit
# ---------------------------------------------------------------------------

class NmrKineticFitTaskOptions(TaskOptions):
    """Fit NMR degradation or adduction traces; one result per reaction."""

    WORKFLOW = "nmr_kinetic_fit"
    RENAMED = {**_FORCE_RENAMED, "reaction_ids": "nmr_reactions", "reactions": "nmr_reactions",
               "select": "nmr_reactions"}
    REMOVED = {"fit_params": "no plugin read it; put plugin settings under plugin_options."}

    fit_type: Literal["degradation", "adduction"] = opt(meaning="degradation fits kdeg; adduction fits kadd.")
    plugin: Optional[str] = opt(None, "Fit plugin (default lmfit_deg or ode_lsq_ntp_add).")
    plugin_options: Optional[Dict[str, Any]] = opt(None, "Plugin options.")
    nmr_reactions: Optional[Names] = opt(None, "Reactions (nmr_ IDs or kinetic data folders); default all of the type.")
    species: Optional[Names] = opt(None, "Species to fit, e.g. dms or [ATP_C8].")
    substrates: Optional[Names] = opt(None, "Substrates to fit (adduction only).")
    trace_roles: Optional[Dict[str, str]] = opt(None, "Plugin trace role -> stored trace role.")
    model: Optional[str] = opt(None, "Model name recorded with each fit (default: the plugin name).")
    missing_only: bool = opt(False, "Only reactions without an nmr_kinetic_fit result yet.")
    owner: Optional[str] = opt(None, "With missing_only: count only this person's results as existing.")


# ---------------------------------------------------------------------------
# create
# ---------------------------------------------------------------------------

class CreateTaskOptions(TaskOptions):
    """The task keys of a create block; its sections are checked by nerd.inputs."""

    WORKFLOW = "create"
    model_config = dict(StrictModel.model_config, extra="allow")
    PASS_THROUGH = "Input sections (constructs, buffers, samples, ...), checked by create_inputs."

    check_files: bool = opt(True, "Check that local FASTQs exist.")


OPTION_MODELS: Dict[str, Type[TaskOptions]] = {
    "create": CreateTaskOptions,
    "mut_count": MutCountTaskOptions,
    "probe_timecourse": TimecourseTaskOptions,
    "tempgrad_fit": TempgradTaskOptions,
    "nmr_kinetic_fit": NmrKineticFitTaskOptions,
}


def block_of(cfg: Mapping[str, Any], workflow: str) -> Tuple[str, Dict[str, Any]]:
    """(the key it was under, the workflow's block) of a config."""
    keys = [workflow] + [alias for alias, name in ALIASES.items() if name == workflow]
    found = [key for key in keys if key in cfg]
    if not found:
        raise ConfigError("The config has no %s block." % workflow,
                          hint="Add a `%s:` block with the task's keys." % workflow)
    if len(found) > 1:
        raise ConfigError("The config has both %s blocks." % " and ".join(found), hint="Keep one.")
    block = cfg.get(found[0]) or {}
    if not isinstance(block, Mapping):
        raise ConfigError("%s must be a mapping." % found[0], hint="Indent the task's keys under `%s:`." % found[0])
    return found[0], dict(block)


def parse_options(workflow: str, cfg: Mapping[str, Any]) -> TaskOptions:
    """Validate a config's run block and task block; return the task's options."""
    workflow = workflow_name(workflow)
    if workflow == "create" and "create" not in cfg and "nmr_create" in cfg:
        key, block = "nmr_create", {}  # NMR reactions only; their task keys are the defaults
    else:
        key, block = block_of(cfg, workflow)
    problems = model_errors(RunOptions, cfg.get("run") or {}, "run") if cfg.get("run") is not None else []
    model = OPTION_MODELS[workflow]
    if workflow == "create":
        # Sections are checked by create_inputs; only the task keys are checked here.
        task_keys = {k: v for k, v in block.items() if k in model.model_fields or k in model.RENAMED}
        problems += model_errors(model, task_keys, key)
    else:
        problems += model_errors(model, block, key)
    if problems:
        raise ConfigError(problems[0] if len(problems) == 1 else "; ".join(problems))
    if workflow == "create":
        return model.model_validate({k: v for k, v in block.items() if k in model.model_fields})
    return model.model_validate(block)


__all__ = [
    "WORKFLOW_STEPS", "ALIASES", "TaskOptions", "MutCountTaskOptions", "TimecourseTaskOptions",
    "TempgradFilters", "TempgradFit", "TempgradTaskOptions", "NmrKineticFitTaskOptions", "CreateTaskOptions",
    "OPTION_MODELS", "as_list", "workflow_name", "block_of", "parse_options",
]
