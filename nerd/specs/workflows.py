"""The workflow specs: one entry per public workflow, the single source of truth.

The ``nerd run`` workflow argument, :data:`nerd.tasks.service.TASKS`,
config validation, ``nerd config init`` templates, ``nerd describe`` and
the generated reference docs are all derived from :data:`WORKFLOW_SPECS`.

Keys keep their 0.2 spelling where their meaning is unchanged (``plugin``,
``tool``, ``params``, ``reaction_groups``, ``engine_options``, ``rounds``,
``min_points``, ...). Keys whose meaning changed with the 0.3 stores use
the glossary's words, and the 0.2 spellings are errors naming them:

``force``
    Make new result versions even when identical ones exist. Replaces
    ``force_run`` and ``overwrite``: results are never overwritten, so the
    two meant the same thing.
``exclude``
    Samples to leave out. Each result lists them as uses with role
    ``excluded``. Replaces 0.2's ``drop`` workflow and
    ``include_dropped_samples``.
``uses``
    The upstream result a subject uses instead of the most recent one.
    Replaces ``fmod_run_id``.
``owner``
    Use only this person's upstream results (default: anyone's most recent).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Callable, ClassVar, Dict, List, Literal, Mapping, Optional, Tuple, Type, Union

from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from pydantic_core import PydanticCustomError

from nerd.errors import ConfigError

from .base import StrictModel, model_errors, opt, suggest


Names = Union[List[str], str]
Refs = Union[List[Union[int, str]], int, str]
SheetOrRecords = Union[str, Dict[str, Any], List[Dict[str, Any]]]

_RG_RENAMED = {
    "rg_ids": "reaction_groups", "reaction_group_ids": "reaction_groups",
    "rg": "reaction_groups", "reaction_group": "reaction_groups",
    "rg_id": "reaction_groups", "reaction_group_id": "reaction_groups",
}
_FORCE_RENAMED = {"force_run": "force", "overwrite": "force"}


def _plain(message: str) -> PydanticCustomError:
    return PydanticCustomError("plain", message)


def as_list(value: Any) -> List[str]:
    """``x`` or ``[x, y]`` as a list of non-empty strings."""
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple, set)) else [value]
    return [str(item).strip() for item in items if str(item).strip()]


class WorkflowOptions(StrictModel):
    """Keys every workflow block accepts."""

    WORKFLOW: ClassVar[str] = ""
    #: At least one of these keys must be set (and truthy), with this message.
    REQUIRE_ONE_OF: ClassVar[Tuple[Tuple[str, ...], str]] = ((), "")
    RENAMED = dict(_FORCE_RENAMED)

    force: bool = opt(False, "Make new result versions even when identical results exist (skip the cache).")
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

    @model_validator(mode="after")
    def _check_one_of(self) -> "WorkflowOptions":
        keys, message = self.REQUIRE_ONE_OF
        if keys and not any(getattr(self, key, None) for key in keys):
            raise _plain(message)
        return self


# ---------------------------------------------------------------------------
# run (the per-run block every config has)
# ---------------------------------------------------------------------------

class RunOptions(StrictModel):
    """The ``run`` block: the run label, output directory and executor."""

    #: Legacy keys left out of `nerd config init` templates (still accepted).
    TEMPLATE_HIDE: ClassVar[Tuple[str, ...]] = (
        "executor_profile", "backend", "env", "remote", "slurm", "ssh", "slurm_config",
        "executors", "partition", "account", "qos", "constraint",
    )

    label: str = opt(meaning="Per-run label; outputs go to <output_dir>/<label>/.",
                     example="analysis-01", template=True)
    output_dir: Optional[str] = opt(
        None, "Output directory (default: the experiment's outputs/, else nerd_output next to the config).")
    executor: Optional[str] = opt(None, "Executor profile name (from .nerd/experiment.toml or `executors`).")
    executor_profile: Optional[str] = opt(None, "Executor profile name used when `executor` is not set.")
    backend: Optional[str] = opt(None, "Legacy runner backend for in-process runs (local).")
    threads: Optional[int] = opt(None, "CPUs requested for the task.")
    mem_gb: Optional[Union[int, str]] = opt(None, "Memory requested for the task.", units="GB")
    time: Optional[str] = opt(None, "Wall-time limit, HH:MM:SS.")
    env: Optional[Dict[str, Any]] = opt(None, "Extra environment variables for the task command.")
    remote: Optional[Dict[str, Any]] = opt(None, "Legacy remote settings (ssh, slurm_config, remote_base_dir).")
    slurm: Optional[Dict[str, Any]] = opt(None, "Legacy Slurm settings.")
    ssh: Optional[Dict[str, Any]] = opt(None, "Legacy SSH settings.")
    slurm_config: Optional[Dict[str, Any]] = opt(None, "Legacy Slurm resources (cpus, memory, time).")
    executors: Optional[Dict[str, Any]] = opt(None, "Named executor profiles (prefer the top-level `executors`).")
    partition: Optional[str] = opt(None, "Slurm partition.")
    account: Optional[str] = opt(None, "Slurm account.")
    qos: Optional[str] = opt(None, "Slurm QOS.")
    constraint: Optional[str] = opt(None, "Slurm constraint.")


# ---------------------------------------------------------------------------
# create (and its nmr_create section)
# ---------------------------------------------------------------------------

class CreateOptions(WorkflowOptions):
    """Inputs to import into the experiment's inputs store: CSV sheets or inline
    records. Relative paths resolve against this config file; paths inside a
    sheet resolve against the sheet. Each row's keys are checked by the
    import (unknown keys are errors). Constructs, buffers, additives and
    probes resolve against the joined lab's registry, then nerd's built-in
    probes (dms, etoh)."""

    WORKFLOW = "create"
    REQUIRE_ONE_OF = (
        ("samples", "constructs", "buffers", "additives", "probes", "sequencing_runs", "reaction_groups",
         "derived_samples"),
        "create requires at least one of samples, constructs, buffers, additives, probes, sequencing_runs, "
        "reaction_groups or derived_samples.",
    )
    RENAMED = {
        **_FORCE_RENAMED, "sample": "samples", "construct": "constructs", "buffer": "buffers",
        "sequencing_run": "sequencing_runs", "additive": "additives", "probe": "probes",
    }

    samples: Optional[SheetOrRecords] = opt(
        None, "Sequencing samples and their probing reactions: a CSV sheet or inline records.",
        example="samples.csv", template=True)
    constructs: Optional[SheetOrRecords] = opt(
        None, "Constructs (name, disp_name, sequence, family, version, nt_info).")
    buffers: Optional[SheetOrRecords] = opt(None, "Buffers (name, disp_name, pH, composition, components).")
    additives: Optional[SheetOrRecords] = opt(None, "Additives (name, kind, default_unit).")
    probes: Optional[SheetOrRecords] = opt(None, "Probes (name, disp_name, solvent).")
    sequencing_runs: Optional[SheetOrRecords] = opt(
        None, "Sequencing runs (run_name, date, sequencer, run_manager).")
    reaction_groups: Optional[SheetOrRecords] = opt(
        None, "Reaction groups (label, varies, samples). Members are the samples that name the group in "
              "reaction_group, plus any the group names in samples (sample names or smp_ IDs, of this import "
              "or already imported).")
    derived_samples: Optional[SheetOrRecords] = opt(
        None, "Derived samples (subsampled or filtered children of a sample).")
    check_files: bool = opt(True, "Check that local FASTQs exist.")


class NmrCreateOptions(StrictModel):
    """NMR kinetic reactions to import, in a create config's ``nmr_create:``
    block. Each reaction is a mapping with reaction_type (deg or add),
    temperature, replicate, num_scans, time_per_read (min),
    total_kinetic_reads, total_kinetic_time (s), probe, probe_conc (M),
    probe_solvent, substrate, substrate_conc (M), buffer, nmr_machine and
    kinetic_data_dir, plus optional mnova_analysis_dir, raw_fid_dir,
    additives and trace_files (role -> path, or -> {path, species}). Its
    keys are checked by the import."""

    RENAMED = dict(_FORCE_RENAMED)

    reactions: Union[str, List[Dict[str, Any]]] = opt(
        meaning="The reactions to import: a list of mappings, or a CSV sheet.")

    @field_validator("reactions", mode="before")
    @classmethod
    def _one_reaction(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return [value]
        if isinstance(value, list) and not value:
            raise _plain("nmr_create.reactions must be a non-empty list.")
        return value


# ---------------------------------------------------------------------------
# mut_count
# ---------------------------------------------------------------------------

class ContainerOptions(StrictModel):
    """The ShapeMapper container image (``mut_count.tool.container``)."""

    RENAMED = {"reference": "image"}

    image: Optional[str] = opt(None, "OCI image reference (default: the pinned ShapeMapper 2.3 image).")
    digest: Optional[str] = opt(None, "Expected image digest, sha256:...")
    digest_policy: str = opt("required", "Whether a digest is required.")
    executable: str = opt("shapemapper", "Executable inside the container.")
    architectures: Optional[List[str]] = opt(None, "Supported host architectures (default x86_64, amd64).")
    runtimes: Optional[List[str]] = opt(None, "Runtimes to try, in order (default apptainer, singularity).")
    smoke_test: Optional[List[str]] = opt(None, "Arguments for the readiness check (default --version).")
    cache_dir: Optional[str] = opt(None, "Where the SIF is cached on the execution host.")
    sif: Optional[str] = opt(None, "An already-built SIF to use instead of pulling the image.")


class ToolOptions(StrictModel):
    """Which ShapeMapper to run (``mut_count.tool``)."""

    bin: Optional[str] = opt(None, "ShapeMapper executable; set it to run natively instead of in the container.")
    version: Optional[str] = opt(None, "ShapeMapper version recorded with the results.")
    execution: Optional[Literal["native", "custom", "container"]] = opt(
        None, "native/custom run `bin`; container runs the pinned image (default when `bin` is unset).")
    container: Optional[Union[bool, ContainerOptions]] = opt(
        None, "Container settings, or false to never use the container.")


class MutCountOptions(WorkflowOptions):
    """Count mutations per sample with a mut_count plugin (ShapeMapper); one
    result per sample (or derived sample)."""

    WORKFLOW = "mut_count"
    REQUIRE_ONE_OF = (
        ("samples", "derived_samples", "reaction_groups", "missing_only"),
        "mut_count requires samples, derived_samples, reaction_groups, or missing_only: true.",
    )
    RENAMED = {
        **_FORCE_RENAMED, **_RG_RENAMED, "sample_names": "samples", "threads": "params.n_proc",
        "amplicon": "params.amplicon", "dms_mode": "params.dms_mode", "output_N7": "params.output_N7",
        "output_parsed_mutations": "params.output_parsed_mutations",
        "per_read_histograms": "params.per_read_histograms", "unpaired_mode": "params.unpaired_mode",
    }
    REMOVED = {
        "dry_run": "use 'nerd run mut_count CONFIG --dry-run' to see the ShapeMapper commands "
                   "without running them.",
    }

    plugin: str = opt("shapemapper", "mut_count plugin.", example="shapemapper", template=True)
    tool: Optional[ToolOptions] = opt(None, "Which ShapeMapper binary or container to run.")
    params: Optional[Dict[str, Any]] = opt(None, "Plugin options (see the plugin's options below).")
    samples: Optional[Names] = opt(None, "Samples (names or smp_ IDs) to count.")
    derived_samples: Optional[Names] = opt(None, "Derived samples (child names or IDs) to materialize and count.")
    reaction_groups: Optional[Refs] = opt(
        None, "Reaction groups (labels or grp_ IDs) whose samples to count.", example=["group-label"],
        template=True)
    exclude: Optional[Names] = opt(None, "Samples to leave out of the reaction groups named.")
    missing_only: bool = opt(False, "Only samples without a mut_count result yet (all samples when none are named).")
    owner: Optional[str] = opt(None, "With missing_only: count only this person's results as existing.")


# ---------------------------------------------------------------------------
# timecourse
# ---------------------------------------------------------------------------

_ENGINE_OPTION_KEYS = {
    "initial_kdeg", "initial_log_kdeg", "kdeg_initial", "log_kdeg_initial", "constrained_kdeg",
    "constrained_log_kdeg", "global_profiled_bounds", "global_profiled_bounds_lo", "global_profiled_bounds_hi",
}


class TimecourseOptions(WorkflowOptions):
    """Fit each time-axis reaction group's timecourse in rounds (free, global,
    constrained); one result per group."""

    WORKFLOW = "timecourse"
    REQUIRE_ONE_OF = (("reaction_groups", "missing_only"),
                      "timecourse requires reaction_groups or missing_only: true.")
    RENAMED = {**_FORCE_RENAMED, **_RG_RENAMED, "RT_protocol": "rt_protocol", "nt_ids": "sites"}
    REMOVED = {
        "include_dropped_samples": "0.3 has no drop flags. Name the samples to leave out in `exclude`; "
                                   "a sample not named there is fitted.",
        "fmod_run_id": "name the mut_count result a sample uses in `uses` (sample: res_...).",
    }

    engine: str = opt("python_baseline", "Timecourse engine.", example="python_baseline", template=True)
    engine_options: Optional[Dict[str, Any]] = opt(
        None, "Engine options (see the engine's options below); initialize_kdeg_arrhenius seeds kdeg from a "
              "tempgrad Arrhenius fit.")
    rounds: Optional[Names] = opt(None, "Rounds to run, in order (default round1_free, round2_global, "
                                        "round3_constrained; round2_global_profiled is the profiled global round).")
    reaction_groups: Optional[Refs] = opt(None, "Time-axis reaction groups (labels or grp_ IDs) to fit.",
                                          example=["group-label"], template=True)
    missing_only: bool = opt(False, "Only groups without a timecourse result yet (all groups when none are named).")
    valtype: Names = opt("modrate", "fmod value type(s) to fit.", example="modrate", template=True)
    sites: Optional[Union[int, List[int]]] = opt(None, "Only these sites.")
    outliers: Optional[Names] = opt(None, "Points to leave out, as [GROUP:]SAMPLE:SITE_BASE:VALTYPE.")
    rt_protocol: Optional[Names] = opt(None, "Only samples with these RT protocols; others are excluded.")
    done_by: Optional[Names] = opt(None, "Only samples done by these people; others are excluded.")
    min_points: int = opt(3, "Skip sites with fewer time points.", example=3, template=True)
    global_metadata: Optional[Dict[str, Any]] = opt(
        None, "Free-form notes stored with each fit (analyst, notes). Engine settings go in engine_options.")
    exclude: Optional[Names] = opt(None, "Samples (names or IDs) to leave out of their groups.")
    uses: Optional[Dict[str, str]] = opt(None, "Sample -> the mut_count result ID it uses.")
    owner: Optional[str] = opt(None, "Use only this person's mut_count results.")
    kdeg_seed: Optional[str] = opt(
        None, "A result whose kdeg seeds each group's fit, recorded as a kdeg_seed use: a timecourse result "
              "(its global kdeg), an nmr_kinetic_fit degradation result (its k), or a tempgrad result with an "
              "Arrhenius fit (res_...[:target label], k at the group's temperature).")
    notes: Optional[Dict[str, Any]] = opt(
        None, "Words kept with the result's settings but not in its settings hash, so they never make a new "
              "version (a refit records why it dropped what it dropped here).")

    @field_validator("global_metadata")
    @classmethod
    def _no_engine_options(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            moved = sorted(str(key) for key in value if str(key) in _ENGINE_OPTION_KEYS)
            if moved:
                raise _plain("timecourse.global_metadata: %s" % " ".join(
                    "`global_metadata.%s` was renamed `engine_options.%s`." % (key, key) for key in moved))
        return value


# ---------------------------------------------------------------------------
# tempgrad
# ---------------------------------------------------------------------------

class TempgradFilters(StrictModel):
    """Which upstream results become series, when no groups or reactions are named."""

    RENAMED = {
        "buffer_id": "buffer", "construct_id": "construct", "nt_id": "sites", "valtype": "valtypes",
        "temperature_ge": "temperature_min", "temperature_le": "temperature_max",
        "probe_conc": "probe_concentration", "buffer_name": "buffer", "species": "substrate",
        "data_source": "tempgrad.data_source",
    }
    REMOVED = {
        "plugin": "every nmr_kinetic_fit result of a reaction is a candidate; choose one in `uses`.",
        "model": "every nmr_kinetic_fit result of a reaction is a candidate; choose one in `uses`.",
        "reaction_group": "name the groups in tempgrad.reaction_groups.",
        "rg_label": "name the groups in tempgrad.reaction_groups.",
        "base": "name the sites in filters.sites.",
        "melt_threshold_c": "use temperature_min.",
        "temperature_threshold_c": "use temperature_min.",
    }

    reaction_type: Optional[str] = opt(None, "nmr: deg or add.")
    substrate: Optional[str] = opt(None, "nmr: the reactions' substrate (none for degradation).")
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


class TempgradOptions(WorkflowOptions):
    """Fit Arrhenius or two-state melt models to rates across temperatures;
    one result per series (one set of conditions)."""

    WORKFLOW = "tempgrad"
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
        meaning="Where the points come from: nmr fits, timecourse fits (probe_tc is the same), or endpoint "
                "samples.", example="nmr", template=True)
    mode: Optional[Literal["arrhenius", "two_state_melt"]] = opt(
        None, "Model family of the one fit.", example="arrhenius", template=True)
    engine: Optional[str] = opt(
        None, "Engine of the one fit (default arrhenius_python for arrhenius, two_state_melt for two_state_melt).",
        example="arrhenius_python", template=True)
    engine_options: Optional[Dict[str, Any]] = opt(None, "Engine options of the one fit (see the engine's options "
                                                         "below).")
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
    def _one_way(self) -> "TempgradOptions":
        single = [key for key in ("mode", "engine", "engine_options", "model", "view") if getattr(self, key)]
        if self.fits and single:
            raise _plain("tempgrad: give either fits or %s, not both." % ", ".join(single))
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

class NmrKineticFitOptions(WorkflowOptions):
    """Fit NMR degradation or adduction traces; one result per reaction."""

    WORKFLOW = "nmr_kinetic_fit"
    RENAMED = {**_FORCE_RENAMED, "reaction_ids": "nmr_reactions", "reactions": "nmr_reactions",
               "select": "nmr_reactions"}
    REMOVED = {"fit_params": "no plugin read it; put plugin settings under plugin_options."}

    fit_type: Literal["degradation", "adduction"] = opt(
        meaning="degradation fits kdeg; adduction fits kadd.", example="degradation", template=True)
    plugin: Optional[str] = opt(
        None, "Fit plugin (default lmfit_deg for degradation, ode_lsq_ntp_add for adduction).",
        example="lmfit_deg", template=True)
    plugin_options: Optional[Dict[str, Any]] = opt(None, "Plugin options (see the plugin's options below).")
    nmr_reactions: Optional[Names] = opt(None, "Reactions (nmr_ IDs or kinetic data folders); default all of the type.")
    species: Optional[Names] = opt(None, "Species to fit, e.g. dms or [ATP_C8].", example="dms", template=True)
    substrates: Optional[Names] = opt(None, "Substrates to fit (adduction only).")
    trace_roles: Optional[Dict[str, str]] = opt(None, "Plugin trace role -> stored trace role, when they differ.")
    model: Optional[str] = opt(None, "Model name recorded with each fit (default: the plugin name).")
    missing_only: bool = opt(False, "Only reactions without an nmr_kinetic_fit result yet.")
    owner: Optional[str] = opt(None, "With missing_only: count only this person's results as existing.")


# ---------------------------------------------------------------------------
# Workflow and engine registry
# ---------------------------------------------------------------------------

class EngineSlot(BaseModel):
    """How a workflow picks its engine/plugin and where that engine's options live."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    key: str
    options_key: str
    family: str
    default: Optional[Callable[[Mapping[str, Any]], Optional[str]]] = None

    def selected(self, block: Mapping[str, Any]) -> Optional[str]:
        name = block.get(self.key)
        if name in (None, "") and self.default is not None:
            name = self.default(block)
        return str(name).strip().lower() if name not in (None, "") else None


class WorkflowSpec(BaseModel):
    """One public workflow."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str
    summary: str
    task: str  # "module:Class", imported lazily
    options: Type[WorkflowOptions]
    requires: Tuple[str, ...] = ()
    produces: Tuple[str, ...] = ()
    engine: Optional[EngineSlot] = None
    #: The step its results record (None: create writes inputs, not results).
    step: Optional[str] = None

    def load_task(self) -> type:
        module, _, attr = self.task.partition(":")
        return getattr(import_module(module), attr)

    @property
    def qc_checks(self) -> Dict[str, Any]:
        from nerd.qc import CHECKS

        return dict(CHECKS.get(self.name, {}))


ENGINE_FAMILIES: Dict[str, Tuple[str, str]] = {
    "mutcount": ("nerd.pipeline.plugins.mutcount", "available_mutcount_plugins"),
    "nmr_fit": ("nerd.pipeline.plugins.nmr_fit_kinetics", "available_plugins"),
    "timecourse": ("nerd.pipeline.plugins.timecourse", "available_timecourse_engines"),
    "tempgrad": ("nerd.pipeline.plugins.tempgrad", "available_tempgrad_engines"),
}


def engines(family: str) -> Dict[str, type]:
    module, function = ENGINE_FAMILIES[family]
    return dict(getattr(import_module(module), function)())


_NMR_DEFAULT_PLUGIN = {"degradation": "lmfit_deg", "adduction": "ode_lsq_ntp_add"}
_TEMPGRAD_DEFAULT_ENGINE = {"arrhenius": "arrhenius_python", "two_state_melt": "two_state_melt"}

WORKFLOW_SPECS: Dict[str, WorkflowSpec] = {spec.name: spec for spec in (
    WorkflowSpec(
        name="create",
        summary="Import constructs, buffers, samples, reaction groups and NMR reactions into the inputs store.",
        task="nerd.tasks.create:CreateTask", options=CreateOptions,
        produces=("samples", "reaction_groups", "nmr_reactions"),
    ),
    WorkflowSpec(
        name="mut_count", summary="Count mutations with ShapeMapper; one result per sample.",
        task="nerd.tasks.mut_count:MutCountTask", options=MutCountOptions, step="mut_count",
        requires=("samples",), produces=("mut_count results",),
        engine=EngineSlot(key="plugin", options_key="params", family="mutcount"),
    ),
    WorkflowSpec(
        name="timecourse", summary="Fit chemical probing timecourses; one result per reaction group.",
        task="nerd.tasks.timecourse:TimecourseTask", options=TimecourseOptions, step="timecourse",
        requires=("mut_count results",), produces=("timecourse results",),
        engine=EngineSlot(key="engine", options_key="engine_options", family="timecourse",
                          default=lambda block: "python_baseline"),
    ),
    WorkflowSpec(
        name="nmr_kinetic_fit", summary="Fit NMR degradation or adduction kinetics; one result per reaction.",
        task="nerd.tasks.nmr_kinetic_fit:NmrKineticFitTask", options=NmrKineticFitOptions, step="nmr_kinetic_fit",
        requires=("nmr_reactions",), produces=("nmr_kinetic_fit results",),
        engine=EngineSlot(key="plugin", options_key="plugin_options", family="nmr_fit",
                          default=lambda block: _NMR_DEFAULT_PLUGIN.get(
                              str(block.get("fit_type") or "").strip().lower())),
    ),
    WorkflowSpec(
        name="tempgrad",
        summary="Fit Arrhenius or two-state melt models across temperatures; one result per series.",
        task="nerd.tasks.tempgrad:TempgradTask", options=TempgradOptions, step="tempgrad",
        requires=("nmr_kinetic_fit results|timecourse results|mut_count results",),
        produces=("tempgrad results",),
        engine=EngineSlot(key="engine", options_key="engine_options", family="tempgrad",
                          default=lambda block: _TEMPGRAD_DEFAULT_ENGINE.get(
                              str(block.get("mode") or "").strip().lower())),
    ),
)}

WORKFLOWS: Tuple[str, ...] = tuple(WORKFLOW_SPECS)
#: Config sections that are not workflows but belong to one: a create config
#: may hold NMR reactions in ``nmr_create:``.
SECTION_MODELS: Dict[str, Type[StrictModel]] = {"nmr_create": NmrCreateOptions}
#: Other names a workflow answers to (as a ``nerd run`` argument).
ALIASES: Dict[str, str] = {"nmr_create": "create"}
#: 0.2 workflow names: the error each gives, as a workflow argument or a config block.
REMOVED_WORKFLOWS: Dict[str, str] = {
    "probe_timecourse": "`probe_timecourse` was renamed `timecourse`.",
    "tempgrad_fit": "`tempgrad_fit` was renamed `tempgrad`.",
    "drop": "`drop` was removed: 0.3 has no drop flags; name the samples to leave out in `exclude:` "
            "in the mut_count, timecourse or tempgrad block.",
}
#: Top-level config sections. ``qc`` at the root holds experiment-wide thresholds
#: inherited from .nerd/experiment.toml; in YAML, thresholds go in the workflow block.
ROOT_SECTIONS: Tuple[str, ...] = WORKFLOWS + tuple(SECTION_MODELS) + ("run", "executors", "containers", "qc")
#: The step each workflow records (create records none).
WORKFLOW_STEPS: Dict[str, Optional[str]] = {name: spec.step for name, spec in WORKFLOW_SPECS.items()}
OPTION_MODELS: Dict[str, Type[WorkflowOptions]] = {name: spec.options for name, spec in WORKFLOW_SPECS.items()}


def removed_workflow_error(name: str) -> ConfigError:
    """The error for a 0.2 workflow name, with a hint."""
    return ConfigError(REMOVED_WORKFLOWS[name],
                       hint="Workflows: %s. See CHANGELOG.md (0.3.0)." % ", ".join(WORKFLOWS))


def workflow_name(name: str) -> str:
    """A workflow name from a workflow name or alias; an unknown or 0.2 name is an error."""
    text = str(name or "").strip().lower()
    if text in REMOVED_WORKFLOWS:
        raise removed_workflow_error(text)
    text = ALIASES.get(text, text)
    if text not in WORKFLOW_SPECS:
        known = list(WORKFLOWS) + sorted(ALIASES)
        raise ConfigError("No workflow %r.%s" % (name, suggest(text, known)),
                          hint="Workflows: %s." % ", ".join(WORKFLOWS))
    return text


def check_root_sections(cfg: Mapping[str, Any]) -> None:
    """Raise for a 0.2 workflow block (``probe_timecourse:``, ``tempgrad_fit:``, ``drop:``)."""
    for key in cfg:
        if str(key) in REMOVED_WORKFLOWS:
            raise removed_workflow_error(str(key))


def block_of(cfg: Mapping[str, Any], workflow: str) -> Tuple[str, Dict[str, Any]]:
    """(the key it was under, the workflow's block) of a config."""
    if workflow not in cfg:
        raise ConfigError("The config has no %s block." % workflow,
                          hint="Add a `%s:` block with the workflow's keys." % workflow)
    block = cfg.get(workflow) or {}
    if not isinstance(block, Mapping):
        raise ConfigError("%s must be a mapping." % workflow, hint="Indent the keys under `%s:`." % workflow)
    return workflow, dict(block)


def parse_options(workflow: str, cfg: Mapping[str, Any]) -> WorkflowOptions:
    """Validate a config's run block and workflow block; return the workflow's options."""
    workflow = workflow_name(workflow)
    check_root_sections(cfg)
    problems = model_errors(RunOptions, cfg.get("run") or {}, "run") if cfg.get("run") is not None else []
    model = OPTION_MODELS[workflow]
    if workflow == "create":
        if "create" not in cfg and "nmr_create" not in cfg:
            raise ConfigError("The config has no create or nmr_create block.",
                              hint="Add a `create:` block (samples, constructs, ...) or an `nmr_create:` block "
                                   "with reactions.")
        if cfg.get("nmr_create") is not None:
            problems += model_errors(NmrCreateOptions, cfg.get("nmr_create"), "nmr_create")
        block = dict(cfg.get("create") or {}) if "create" in cfg else None
        if block is not None:
            problems += model_errors(model, block, "create")
    else:
        _, block = block_of(cfg, workflow)
        problems += model_errors(model, block, workflow)
    if problems:
        raise ConfigError(problems[0] if len(problems) == 1 else "; ".join(problems),
                          hint="Run 'nerd describe %s' to see every key." % workflow)
    if workflow == "create" and block is None:
        return model.model_construct(**{name: field.default for name, field in model.model_fields.items()})
    return model.model_validate(block)
