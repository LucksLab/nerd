"""The workflow specs: one entry per public workflow, the single source of truth.

``RunStep``, the ``nerd run`` workflow list, ``TASK_REGISTRY``, config
validation, ``nerd config init`` templates, ``nerd describe`` and the
generated reference docs are all derived from :data:`WORKFLOW_SPECS`.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Callable, ClassVar, Dict, List, Literal, Mapping, Optional, Tuple, Type, Union

from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from pydantic_core import PydanticCustomError

from .base import StrictModel, opt


TemperatureUnit = Literal["c", "k", "f", "celsius", "kelvin", "fahrenheit"]
ReactionGroups = Union[List[Union[int, str]], int, str]
Names = Union[List[str], str]
SheetOrRecords = Union[str, Dict[str, Any], List[Dict[str, Any]]]

_RG_RENAMED = {
    "rg_ids": "reaction_groups", "reaction_group_ids": "reaction_groups",
    "rg": "reaction_groups", "reaction_group": "reaction_groups",
    "rg_id": "reaction_groups", "reaction_group_id": "reaction_groups",
}


def _plain(message: str) -> PydanticCustomError:
    return PydanticCustomError("plain", message)


class WorkflowOptions(StrictModel):
    """Keys every workflow block accepts."""

    WORKFLOW: ClassVar[str] = ""
    #: At least one of these keys must be set (and truthy), with this message.
    REQUIRE_ONE_OF: ClassVar[Tuple[Tuple[str, ...], str]] = ((), "")

    force_run: bool = opt(False, "Run even when an identical config already completed (skip the cache).")
    overwrite: bool = opt(False, "Replace results this config already wrote; implies force_run.")
    qc: Optional[Dict[str, Any]] = opt(
        None, "QC thresholds: check name -> {warn, fail} (see docs/cli/qc.md).")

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
        None, "Output directory (default: the project's outputs/, else nerd_output next to the config).")
    executor: Optional[str] = opt(None, "Executor profile name (from .nerd/project.toml or `executors`).")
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
# create
# ---------------------------------------------------------------------------

class CreateOptions(WorkflowOptions):
    """Sheets (CSV paths) or inline records to import. Relative paths resolve
    against this config file; paths inside a sheet resolve against the sheet."""

    WORKFLOW = "create"
    REQUIRE_ONE_OF = (
        ("samples", "constructs", "buffers", "sequencing_runs", "derived_samples"),
        "create requires at least one of samples, constructs, buffers, sequencing_runs "
        "or derived_samples.",
    )
    RENAMED = {
        "sample": "samples", "construct": "constructs", "buffer": "buffers",
        "sequencing_run": "sequencing_runs",
    }

    samples: Optional[SheetOrRecords] = opt(
        None, "Sequencing samples and their probing reactions: a CSV sheet or inline records.",
        example="samples.csv", template=True)
    constructs: Optional[SheetOrRecords] = opt(
        None, "Constructs (family, name, version, sequence, disp_name, nt_info).")
    buffers: Optional[SheetOrRecords] = opt(None, "Buffers (name, disp_name, pH, composition).")
    sequencing_runs: Optional[SheetOrRecords] = opt(
        None, "Sequencing runs (run_name, date, sequencer, run_manager).")
    derived_samples: Optional[SheetOrRecords] = opt(
        None, "Derived samples (subsampled or filtered children of a parent sample).")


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
    """Count mutations per sample with a mut_count plugin (ShapeMapper)."""

    WORKFLOW = "mut_count"
    REQUIRE_ONE_OF = (
        ("samples", "derived_samples", "reaction_groups", "missing_only"),
        "mut_count requires samples, derived_samples, reaction_groups, or missing_only: true.",
    )
    RENAMED = {
        **_RG_RENAMED,
        "sample_names": "samples",
        "threads": "params.n_proc",
        "amplicon": "params.amplicon", "dms_mode": "params.dms_mode",
        "output_N7": "params.output_N7", "output_parsed_mutations": "params.output_parsed_mutations",
        "per_read_histograms": "params.per_read_histograms", "unpaired_mode": "params.unpaired_mode",
    }
    REMOVED = {
        "dry_run": "use 'nerd run mut_count CONFIG --dry-run' to see the ShapeMapper "
                   "commands without running them.",
    }

    plugin: str = opt(meaning="mut_count plugin.", example="shapemapper", template=True)
    tool: Optional[ToolOptions] = opt(None, "Which ShapeMapper binary or container to run.")
    params: Optional[Dict[str, Any]] = opt(None, "Plugin options (see the plugin's options below).")
    samples: Optional[List[str]] = opt(None, "Sample names to count.")
    derived_samples: Optional[List[str]] = opt(None, "Derived sample child_names to materialize and count.")
    reaction_groups: Optional[ReactionGroups] = opt(
        None, "Reaction groups (labels or ids) whose samples to count; several groups fan out "
        "into one task each.", example=["1"], template=True)
    missing_only: bool = opt(False, "Only samples without a mut_count run yet.")


# ---------------------------------------------------------------------------
# nmr_create
# ---------------------------------------------------------------------------

class TraceFile(StrictModel):
    """A trace file with the species it reports."""

    path: str = opt(meaning="Trace CSV path (relative to this config).")
    species: Optional[str] = opt(None, "Species the trace reports, e.g. ATP_C8.")


class NmrReaction(StrictModel):
    """One NMR kinetic experiment."""

    reaction_type: str = opt(meaning="deg (probe degradation) or add (adduction).", example="deg")
    temperature: float = opt(meaning="Reaction temperature.", units="°C", example=25.0)
    replicate: int = opt(meaning="Replicate number.", example=1)
    num_scans: int = opt(meaning="Scans per spectrum.", example=64)
    time_per_read: float = opt(meaning="Time per spectrum.", units="min", example=5.0)
    total_kinetic_reads: int = opt(meaning="Number of spectra.", example=96)
    total_kinetic_time: float = opt(meaning="Total kinetic time.", units="s", example=28800.0)
    probe: str = opt(meaning="Probe, e.g. dms.", example="dms")
    probe_conc: float = opt(meaning="Probe concentration.", units="M", example=0.01585)
    probe_solvent: str = opt(meaning="Probe solvent, e.g. etoh.", example="etoh")
    substrate: str = opt(meaning="Substrate (none for degradation).", example="none")
    substrate_conc: float = opt(meaning="Substrate concentration.", units="M", example=0.0)
    buffer: Optional[str] = opt(None, "Buffer name or disp_name (or set buffer_id).",
                                example="buffer-name", template=True)
    buffer_id: Optional[int] = opt(None, "Buffer id (instead of buffer).")
    nmr_machine: str = opt(meaning="Instrument name.", example="instrument-name")
    kinetic_data_dir: str = opt(meaning="Directory with the kinetic data.", example="data/reaction-01")
    mnova_analysis_dir: Optional[str] = opt(None, "MestReNova analysis directory.")
    raw_fid_dir: Optional[str] = opt(None, "Raw FID directory.")
    trace_files: Optional[Dict[str, Union[str, TraceFile]]] = opt(
        None, "Trace role -> CSV path, or -> {path, species}. Roles: decay_trace (deg); "
        "peak_trace and dms_trace (add).")

    @model_validator(mode="after")
    def _buffer(self) -> "NmrReaction":
        if self.buffer in (None, "") and self.buffer_id is None:
            raise _plain("an NMR reaction needs buffer or buffer_id.")
        return self


class NmrCreateOptions(WorkflowOptions):
    """Register NMR reactions and their trace files."""

    WORKFLOW = "nmr_create"

    reactions: List[NmrReaction] = opt(meaning="The reactions to register.", template=True)

    @field_validator("reactions", mode="before")
    @classmethod
    def _one_reaction(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return [value]
        if isinstance(value, list) and not value:
            raise _plain("nmr_create.reactions must be a non-empty list.")
        return value


# ---------------------------------------------------------------------------
# nmr_kinetic_fit
# ---------------------------------------------------------------------------

class NmrKineticFitOptions(WorkflowOptions):
    """Fit NMR degradation or adduction traces."""

    WORKFLOW = "nmr_kinetic_fit"
    RENAMED = {"reaction_ids": "nmr_reactions", "reactions": "nmr_reactions", "select": "nmr_reactions"}
    REMOVED = {
        "fit_params": "no plugin read it; put plugin settings under plugin_options.",
    }

    fit_type: Literal["degradation", "adduction"] = opt(
        meaning="degradation fits kdeg; adduction fits kadd.", example="degradation", template=True)
    plugin: Optional[str] = opt(
        None, "Fit plugin (default lmfit_deg for degradation, ode_lsq_ntp_add for adduction).",
        example="lmfit_deg", template=True)
    plugin_options: Optional[Dict[str, Any]] = opt(None, "Plugin options (see the plugin's options below).")
    nmr_reactions: Optional[Union[int, List[int]]] = opt(
        None, "NMR reaction ids to fit (default: every reaction of the fit type).")
    species: Optional[Names] = opt(None, "Species to fit, e.g. dms or [ATP_C8].", example="dms", template=True)
    substrates: Optional[Names] = opt(None, "Substrates to fit (adduction only).")
    trace_roles: Optional[Dict[str, str]] = opt(
        None, "Plugin trace role -> stored trace role, when they differ.")
    model: Optional[str] = opt(None, "Model name recorded with each fit (default: the plugin name).")


# ---------------------------------------------------------------------------
# drop
# ---------------------------------------------------------------------------

class DropOptions(WorkflowOptions):
    """Set or clear the to_drop flag on sequencing samples."""

    WORKFLOW = "drop"
    REQUIRE_ONE_OF = (("samples", "samples_file"), "drop requires samples or samples_file.")
    RENAMED = {
        "sample_name": "samples", "sample_names": "samples",
        "samples_yaml": "samples_file", "samples_config": "samples_file", "config": "samples_file",
        "config_path": "samples_file", "yaml": "samples_file",
    }

    samples: Optional[Names] = opt(None, "Sample names to flag.",
                                   example=["EKC.07.00.000_sample_001"], template=True)
    samples_file: Optional[Names] = opt(
        None, "YAML file(s) listing sample names (a list, or a mapping with samples).")
    to_drop: Union[bool, int] = opt(1, "Flag value to set: 1/true drops, 0/false restores.")
    on_missing: Literal["warn", "error", "ignore"] = opt(
        "warn", "What to do when a sample name is not in the database.", example="warn", template=True)
    replace_selection: bool = opt(False, "Also clear the flag on every sample not listed.")


# ---------------------------------------------------------------------------
# probe_timecourse
# ---------------------------------------------------------------------------

_ENGINE_OPTION_KEYS = {
    "initial_kdeg", "initial_log_kdeg", "kdeg_initial", "log_kdeg_initial",
    "constrained_kdeg", "constrained_log_kdeg", "global_profiled_bounds",
    "global_profiled_bounds_lo", "global_profiled_bounds_hi",
}


class ProbeTimecourseOptions(WorkflowOptions):
    """Fit fmod timecourses per reaction group in rounds (free, global, constrained)."""

    WORKFLOW = "probe_timecourse"
    REQUIRE_ONE_OF = (("reaction_groups", "missing_only"),
                      "probe_timecourse requires reaction_groups or missing_only: true.")
    RENAMED = {**_RG_RENAMED, "RT_protocol": "rt_protocol"}

    engine: str = opt("python_baseline", "Timecourse engine.", example="python_baseline", template=True)
    engine_options: Optional[Dict[str, Any]] = opt(None, "Engine options (see the engine's options below).")
    rounds: Optional[Names] = opt(
        None, "Rounds to run, in order (default round1_free, round2_global, round3_constrained; "
        "round2_global_profiled is the profiled global round).")
    reaction_groups: Optional[ReactionGroups] = opt(
        None, "Reaction groups (labels or ids) to fit; each becomes its own task when detached.",
        example=[1], template=True)
    missing_only: bool = opt(False, "Only groups without a probe_timecourse fit yet.")
    valtype: Names = opt("modrate", "fmod value type(s) to fit.", example="modrate", template=True)
    nt_ids: Optional[Union[int, List[int]]] = opt(None, "Only these nucleotide ids.")
    fmod_run_id: Optional[int] = opt(None, "Prefer this mut_count run's values.")
    include_dropped_samples: bool = opt(False, "Include samples flagged to_drop.")
    outliers: Optional[Names] = opt(None, "Points to exclude, as 'rg_id:sample_name:site_base:valtype'.")
    rt_protocol: Optional[Names] = opt(None, "Only reactions with these RT protocols.")
    done_by: Optional[Names] = opt(None, "Only reactions done by these people.")
    min_points: int = opt(3, "Skip sites with fewer time points.", example=3, template=True)
    global_metadata: Optional[Dict[str, Any]] = opt(
        None, "Free-form notes stored with each fit (analyst, notes). Engine settings go in engine_options.")

    @field_validator("global_metadata")
    @classmethod
    def _no_engine_options(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            moved = sorted(str(key) for key in value if str(key) in _ENGINE_OPTION_KEYS)
            if moved:
                raise _plain("probe_timecourse.global_metadata: %s" % " ".join(
                    "`global_metadata.%s` was renamed `engine_options.%s`." % (key, key)
                    for key in moved))
        return value


# ---------------------------------------------------------------------------
# tempgrad_fit
# ---------------------------------------------------------------------------

GROUP_BY_FIELDS = (
    "construct", "construct_name", "buffer", "buffer_name", "probe", "probe_concentration",
    "rt_protocol", "base", "valtype", "nt_id", "reaction_group",
)
GROUP_BY_RENAMED = {
    "construct_id": "construct", "construct_label": "construct_name", "buffer_id": "buffer",
    "buffer_label": "buffer_name", "probe_conc": "probe_concentration", "protocol": "rt_protocol",
    "nt_base": "base", "nt": "nt_id", "rg": "reaction_group", "rg_label": "reaction_group",
}


class TempgradFilters(StrictModel):
    """Which upstream fits become series. NMR sources use reaction_type, substrate,
    buffer, plugin and model; probe_tc sources use the rest."""

    RENAMED = {
        "temperature_ge": "temperature_min", "temperature_le": "temperature_max",
        "probe_conc": "probe_concentration", "rg_label": "reaction_group",
        "buffer_name": "buffer", "species": "substrate",
        "temperature_threshold_c": "melt_threshold_c", "data_source": "tempgrad_fit.data_source",
    }

    reaction_type: Optional[str] = opt(None, "NMR: deg or add.")
    substrate: Optional[str] = opt(None, "NMR: fit species or reaction substrate, e.g. dms or ATP.")
    plugin: Optional[str] = opt(None, "NMR: only fits from this plugin.")
    model: Optional[str] = opt(None, "NMR: only fits with this model name.")
    buffer: Optional[Names] = opt(None, "Buffer name(s) or disp_name(s).")
    buffer_id: Optional[Union[int, List[int]]] = opt(None, "probe_tc: buffer id(s) (instead of buffer).")
    construct: Optional[Names] = opt(None, "probe_tc: construct disp_name(s) or name(s).")
    construct_id: Optional[Union[int, List[int]]] = opt(None, "probe_tc: construct id(s) (instead of construct).")
    probe: Optional[str] = opt(None, "probe_tc: probe, e.g. dms.")
    probe_concentration: Optional[float] = opt(None, "probe_tc: probe concentration.", units="M")
    rt_protocol: Optional[str] = opt(None, "probe_tc: RT protocol.")
    reaction_group: Optional[Names] = opt(None, "probe_tc: reaction group label(s).")
    valtype: Optional[Names] = opt(None, "probe_tc: fmod value type(s) (default modrate).")
    base: Optional[Names] = opt(None, "probe_tc: nucleotide base(s), e.g. A.")
    nt_id: Optional[Union[int, List[int]]] = opt(None, "probe_tc: nucleotide id(s).")
    fit_kind: str = opt("best", "probe_tc: which timecourse fit to use: best, or a round name.")
    min_points: Optional[int] = opt(None, "probe_tc: minimum temperatures per series (3 arrhenius, 2 melt).")
    temperature_min: Optional[float] = opt(None, "probe_tc: lowest temperature to use.", units="°C")
    temperature_max: Optional[float] = opt(None, "probe_tc: highest temperature to use.", units="°C")
    melt_threshold_c: Optional[float] = opt(
        None, "two_state_melt: only temperatures above this (the melted regime).", units="°C")


class SeriesEntry(StrictModel):
    """A series given directly in the config (instead of read from the database)."""

    RENAMED = {"label": "series_id", "temperatures": "temperature_c", "temp_c": "temperature_c",
               "k_values": "rates"}
    REMOVED = {"errors": "use rate_errors (arrhenius) or response_errors (two_state_melt)."}

    series_id: Optional[str] = opt(None, "Series name (default series_<index>).")
    temperature_c: List[float] = opt(meaning="Temperatures (in temperature_unit).", units="°C")
    rates: Optional[List[float]] = opt(None, "Arrhenius: rate constants, one per temperature.", units="1/s")
    responses: Optional[List[float]] = opt(None, "two_state_melt: responses, one per temperature.")
    rate_errors: Optional[List[float]] = opt(None, "Arrhenius: rate errors (weights the fit).", units="1/s")
    response_errors: Optional[List[float]] = opt(None, "two_state_melt: response errors.")
    temperature_unit: Optional[TemperatureUnit] = opt(None, "Unit of temperature_c (default c).")
    metadata: Optional[Dict[str, Any]] = opt(None, "Free-form metadata stored with the series.")
    scope_kind: Optional[str] = opt(None, "Scope kind recorded with the fit.")
    scope_id: Optional[int] = opt(None, "Scope id recorded with the fit.")
    tg_id: Optional[int] = opt(None, "Temperature-gradient group id.")
    nt_id: Optional[int] = opt(None, "Nucleotide id.")
    rg_id: Optional[int] = opt(None, "Reaction group id.")


class TempgradFitOptions(WorkflowOptions):
    """Fit Arrhenius or two-state melt models to rates across temperatures."""

    WORKFLOW = "tempgrad_fit"
    RENAMED = {"use_probe_tc": "data_source (nmr or probe_tc)"}

    mode: Literal["arrhenius", "two_state_melt"] = opt(
        meaning="Model family.", example="arrhenius", template=True)
    engine: Optional[str] = opt(
        None, "Engine (default arrhenius_python for arrhenius, two_state_melt for two_state_melt).",
        example="arrhenius_python", template=True)
    data_source: Literal["nmr", "probe_tc", "manual"] = opt(
        "manual", "Where series come from: NMR fits, probe timecourse fits, or `series` only.",
        example="nmr", template=True)
    filters: Optional[TempgradFilters] = opt(None, "Which upstream fits become series.")
    engine_options: Optional[Dict[str, Any]] = opt(None, "Engine options (see the engine's options below).")
    metadata: Optional[Dict[str, Any]] = opt(None, "Free-form metadata stored with the fit.")
    group_by: Optional[Names] = opt(
        None, "probe_tc: fields that split sites into series (default construct, buffer, probe, "
        "probe_concentration, rt_protocol). Choices: %s." % ", ".join(GROUP_BY_FIELDS))
    series: Optional[List[SeriesEntry]] = opt(None, "Series given directly in the config.")
    model: Optional[Literal["free_kadd", "global_kadd"]] = opt(
        None, "two_state_melt model: free_kadd (default) or global_kadd.")
    fit_name: Optional[str] = opt(None, "Name stored with the fit (seed_from_fit refers to it).")
    outliers: Optional[Union[str, int, List[Any]]] = opt(
        None, "Points to exclude: rg ids, nt ids, or 'rg_id:nt_id' pairs.")
    seed_from_fit: Optional[str] = opt(None, "fit_name of an earlier fit whose parameters seed this one.")
    temperature_unit: Optional[TemperatureUnit] = opt(
        None, "Unit of temperatures in `series` (default c).")

    @field_validator("group_by")
    @classmethod
    def _group_by(cls, value: Any) -> Any:
        values = [value] if isinstance(value, str) else list(value or [])
        problems = []
        for item in values:
            name = str(item).strip().lower()
            if name in GROUP_BY_FIELDS:
                continue
            if name in GROUP_BY_RENAMED:
                problems.append("`%s` was renamed `%s`." % (name, GROUP_BY_RENAMED[name]))
            else:
                from .base import suggest
                problems.append("unknown field %r.%s Choices: %s." % (
                    name, suggest(name, GROUP_BY_FIELDS), ", ".join(GROUP_BY_FIELDS)))
        if problems:
            raise _plain("tempgrad_fit.group_by: %s" % " ".join(problems))
        return value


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
        name="create", summary="Ingest sequencing samples and reactions from a YAML config.",
        task="nerd.pipeline.tasks.create:CreateTask", options=CreateOptions,
        produces=("constructs", "buffers", "sequencing_runs", "samples", "reaction_groups"),
    ),
    WorkflowSpec(
        name="mut_count", summary="Count mutations with an external tool and import the profiles.",
        task="nerd.pipeline.tasks.mut_count:MutCountTask", options=MutCountOptions,
        requires=("samples",), produces=("fmod_values",),
        engine=EngineSlot(key="plugin", options_key="params", family="mutcount"),
    ),
    WorkflowSpec(
        name="nmr_create", summary="Ingest NMR reactions from a YAML config.",
        task="nerd.pipeline.tasks.nmr_create:NmrCreateTask", options=NmrCreateOptions,
        requires=("buffers",), produces=("nmr_reactions",),
    ),
    WorkflowSpec(
        name="nmr_kinetic_fit", summary="Fit NMR degradation or adduction kinetics.",
        task="nerd.pipeline.tasks.nmr_kinetic_fit:NmrKineticFitTask", options=NmrKineticFitOptions,
        requires=("nmr_reactions",), produces=("nmr_fits",),
        engine=EngineSlot(key="plugin", options_key="plugin_options", family="nmr_fit",
                          default=lambda block: _NMR_DEFAULT_PLUGIN.get(
                              str(block.get("fit_type") or "").strip().lower())),
    ),
    WorkflowSpec(
        name="drop", summary="Flag sequencing samples so later workflows skip them.",
        task="nerd.pipeline.tasks.drop:DropTask", options=DropOptions,
        requires=("samples",), produces=("sample_drop_flags",),
    ),
    WorkflowSpec(
        name="probe_timecourse", summary="Fit chemical probing timecourses for reaction groups.",
        task="nerd.pipeline.tasks.timecourse:ProbeTimecourseTask", options=ProbeTimecourseOptions,
        requires=("fmod_values",), produces=("probe_tc_fits",),
        engine=EngineSlot(key="engine", options_key="engine_options", family="timecourse",
                          default=lambda block: "python_baseline"),
    ),
    WorkflowSpec(
        name="tempgrad_fit", summary="Fit Arrhenius or two-state melt models to temperature gradients.",
        task="nerd.pipeline.tasks.tempgrad_fit:TempgradFitTask", options=TempgradFitOptions,
        requires=("nmr_fits|probe_tc_fits",), produces=("tempgrad_fits",),
        engine=EngineSlot(key="engine", options_key="engine_options", family="tempgrad",
                          default=lambda block: _TEMPGRAD_DEFAULT_ENGINE.get(
                              str(block.get("mode") or "").strip().lower())),
    ),
)}

WORKFLOWS: Tuple[str, ...] = tuple(WORKFLOW_SPECS)
#: Top-level config sections. ``qc`` at the root holds project-wide thresholds
#: inherited from .nerd/project.toml; in YAML, thresholds go in the workflow block.
ROOT_SECTIONS: Tuple[str, ...] = WORKFLOWS + ("run", "executors", "containers", "qc")
