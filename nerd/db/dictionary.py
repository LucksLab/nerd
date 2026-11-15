"""Data dictionary for the project database.

This module is the single source for two metadata tables:

* ``meta_dictionary``: one row per (table, column) with its meaning, units
  and, where the column is an enumeration, the allowed values (JSON list).
* ``meta_param_dictionary``: one row per (domain, param_name) for the tall
  ``*_fit_params`` tables, with meaning, units and log base.

``nerd.db.api.init_schema`` rewrites both tables from this module whenever its
content changes, and the ``record_*_fit_params`` writers use
:func:`param_units` to fill the ``units`` column when a caller gives none.

Conventions:

* ``units = None`` means the unit is unknown or not applicable (text values,
  identifiers, arbitrary-scale quantities).
* A natural-log value has ``log_base = 'e'`` and units written ``ln(<unit>)``,
  for example ``log_kobs`` in ``ln(1/s)``. The standard error of a logged
  value is on the same log scale and carries the same units and log base.
* Temperatures are in °C, times in s, concentrations in M and energies in
  kcal/mol (R = 1.987204e-3 kcal/mol/K).

Parameter domains:

* ``probe_tc``: probe time-course fits (``probe_tc_fit_params``), all rounds.
* ``tempgrad.<fit_kind>``: temperature-gradient fits (``tempgrad_fit_params``),
  keyed by ``tempgrad_fit_runs.fit_kind`` (``arrhenius``, ``two_state_melt``).
* ``nmr.<plugin>``: NMR kinetic fits (``nmr_fit_params``), keyed by
  ``nmr_fit_runs.plugin`` because ``k_value`` means a different rate per
  plugin.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, Iterator, Optional, Tuple

DIMENSIONLESS = "dimensionless"
PER_S = "1/s"
LN_PER_S = "ln(1/s)"
LN_DIMENSIONLESS = "ln(dimensionless)"
KCAL_PER_MOL = "kcal/mol"
CELSIUS = "°C"
KELVIN = "K"
MOLAR = "M"
SECONDS = "s"
PER_M_PER_S = "1/(M·s)"

_BOOL = ["0", "1"]

# (meaning, units, allowed_values)
ColumnSpec = Tuple[str, Optional[str], Optional[list]]

_ID = ("Row identifier.", None, None)
_CREATED = ("UTC timestamp when the row was written.", None, None)
_TASK = ("core_tasks.id of the task that wrote the row.", None, None)

TABLE_DICTIONARY: Dict[str, Dict[str, ColumnSpec]] = {
    "nerd_meta": {
        "key": ("Metadata key, such as schema_version or db_uuid.", None, None),
        "value": ("Metadata value as text.", None, None),
        "updated_at": ("UTC timestamp when the value was last written.", None, None),
    },
    "meta_dictionary": {
        "table_name": ("Described table.", None, None),
        "column_name": ("Described column.", None, None),
        "meaning": ("What the column holds.", None, None),
        "units": ("Units of the column, or NULL when unknown or not applicable.", None, None),
        "allowed_values": ("JSON list of allowed values for enumerated columns.", None, None),
    },
    "meta_param_dictionary": {
        "domain": ("Fit domain: probe_tc, tempgrad.<fit_kind> or nmr.<plugin>.", None, None),
        "param_name": ("Parameter name as written to the *_fit_params table.", None, None),
        "meaning": ("What the parameter holds.", None, None),
        "units": ("Units of the parameter, or NULL when unknown.", None, None),
        "log_base": ("'e' when the value is a natural log, otherwise NULL.", None, None),
    },
    "meta_buffers": {
        "id": _ID,
        "name": ("Buffer name.", None, None),
        "pH": ("Buffer pH.", None, None),
        "composition": ("Buffer composition as written in the sample sheet.", None, None),
        "disp_name": ("Display name.", None, None),
    },
    "meta_constructs": {
        "id": _ID,
        "family": ("Construct family.", None, None),
        "name": ("Construct name.", None, None),
        "version": ("Construct version.", None, None),
        "sequence": ("RNA sequence.", None, None),
        "disp_name": ("Display name.", None, None),
    },
    "meta_nucleotides": {
        "id": _ID,
        "construct_id": ("meta_constructs.id.", None, None),
        "site": ("Nucleotide position in the construct (1-based).", None, None),
        "base": ("Nucleotide base.", None, None),
        "base_region": ("Region label for the nucleotide.", None, None),
    },
    "sequencing_runs": {
        "id": _ID,
        "run_name": ("Sequencing run name.", None, None),
        "date": ("Sequencing run date.", None, None),
        "sequencer": ("Sequencer model.", None, None),
        "run_manager": ("Person who ran the sequencer.", None, None),
    },
    "sequencing_samples": {
        "id": _ID,
        "seqrun_id": ("sequencing_runs.id.", None, None),
        "sample_name": ("Sample name.", None, None),
        "fq_source": ("Where the FASTQ files live: 'local' or an executor profile name.", None, None),
        "fq_dir": ("Directory holding the FASTQ files.", None, None),
        "r1_file": ("Read-1 FASTQ file name.", None, None),
        "r2_file": ("Read-2 FASTQ file name.", None, None),
        "to_drop": ("1 when the sample is excluded from analysis.", None, _BOOL),
    },
    "sequencing_derived_samples": {
        "id": _ID,
        "parent_sample_id": ("sequencing_samples.id of the source sample.", None, None),
        "child_name": ("Name of the derived sample.", None, None),
        "kind": ("Kind of derivation.", None, None),
        "tool": ("Tool that produced the derived sample.", None, None),
        "cmd_template": ("Command template used.", None, None),
        "params_json": ("JSON parameters used.", None, None),
        "cache_key": ("Cache key for reuse.", None, None),
        "created_at": _CREATED,
    },
    "probe_reaction_groups": {
        "rg_id": ("Reaction group identifier.", None, None),
        "rg_label": ("Reaction group label.", None, None),
    },
    "probe_reactions": {
        "id": _ID,
        "rg_id": ("probe_reaction_groups.rg_id.", None, None),
        "s_id": ("sequencing_samples.id.", None, None),
        "construct_id": ("meta_constructs.id.", None, None),
        "buffer_id": ("meta_buffers.id.", None, None),
        "temperature": ("Reaction temperature.", CELSIUS, None),
        "replicate": ("Replicate number.", None, None),
        "reaction_time": ("Probe reaction time.", SECONDS, None),
        "probe_concentration": ("Probe concentration.", MOLAR, None),
        "probe": ("Chemical probe.", None, None),
        "rt_protocol": ("Reverse-transcription protocol.", None, None),
        "done_by": ("Person who ran the reaction.", None, None),
        "treated": ("1 for probe-treated, 0 for untreated control.", None, _BOOL),
    },
    "probe_tempgrad_groups": {
        "id": _ID,
        "tg_id": ("Temperature-gradient group identifier.", None, None),
        "rg_id": ("probe_reaction_groups.rg_id.", None, None),
        "buffer_id": ("meta_buffers.id.", None, None),
        "construct_id": ("meta_constructs.id.", None, None),
        "rt_protocol": ("Reverse-transcription protocol.", None, None),
        "probe": ("Chemical probe.", None, None),
        "probe_concentration": ("Probe concentration.", MOLAR, None),
        "temperature": ("Reaction temperature.", CELSIUS, None),
        "replicate": ("Replicate number.", None, None),
    },
    "probe_fmod_runs": {
        "id": _ID,
        "software_name": ("Mutation-counting software.", None, None),
        "software_version": ("Software version.", None, None),
        "run_args": ("Arguments passed to the software.", None, None),
        "run_datetime": ("When the software ran.", None, None),
        "output_dir": ("Output directory of the run.", None, None),
        "s_id": ("sequencing_samples.id.", None, None),
    },
    "probe_fmod_values": {
        "id": _ID,
        "nt_id": ("meta_nucleotides.id.", None, None),
        "fmod_run_id": ("probe_fmod_runs.id.", None, None),
        "rxn_id": ("probe_reactions.id.", None, None),
        "valtype": ("Value type, such as modrate or GAmodrate.", None, None),
        "fmod_val": ("Fraction modified at the nucleotide.", DIMENSIONLESS, None),
        "read_depth": ("Read depth at the nucleotide.", None, None),
        "outlier": ("1 when the value is flagged as an outlier.", None, _BOOL),
    },
    "probe_tc_fit_runs": {
        "id": _ID,
        "fit_kind": ("Fit round identifier.", None, None),
        "task_id": _TASK,
        "fmod_run_id": ("probe_fmod_runs.id, when the fit is tied to one run.", None, None),
        "rg_id": ("probe_reaction_groups.rg_id.", None, None),
        "nt_id": ("meta_nucleotides.id.", None, None),
        "valtype": ("Value type fitted.", None, None),
        "model": ("Fit model.", None, None),
        "created_at": _CREATED,
        "is_best": (
            "1 on the fit readers use for the site: newest task, then constrained > global > "
            "free, then newest run, among runs with a finite kobs.", None, _BOOL,
        ),
    },
    "probe_tc_fit_params": {
        "id": _ID,
        "fit_run_id": ("probe_tc_fit_runs.id.", None, None),
        "param_name": ("Parameter name; see meta_param_dictionary domain probe_tc.", None, None),
        "param_numeric": ("Numeric value.", None, None),
        "param_text": ("Text value.", None, None),
        "units": ("Units of the value.", None, None),
        "created_at": _CREATED,
    },
    "tempgrad_fit_runs": {
        "id": _ID,
        "fit_kind": ("Temperature-gradient fit mode.", None, ["arrhenius", "two_state_melt"]),
        "task_id": _TASK,
        "scope_kind": ("Kind of scope the fit covers.", None, None),
        "scope_id": ("Identifier of the scope.", None, None),
        "data_source": ("Where the input rates came from.", None, None),
        "target_label": ("Series label.", None, None),
        "rg_id": ("probe_reaction_groups.rg_id.", None, None),
        "tg_id": ("probe_tempgrad_groups.tg_id.", None, None),
        "nt_id": ("meta_nucleotides.id.", None, None),
        "created_at": _CREATED,
    },
    "tempgrad_fit_params": {
        "id": _ID,
        "fit_run_id": ("tempgrad_fit_runs.id.", None, None),
        "param_name": ("Parameter name; see meta_param_dictionary domain tempgrad.<fit_kind>.", None, None),
        "param_numeric": ("Numeric value.", None, None),
        "param_text": ("Text value.", None, None),
        "units": ("Units of the value.", None, None),
        "created_at": _CREATED,
    },
    "nmr_reactions": {
        "id": _ID,
        "reaction_type": ("NMR reaction type.", None, None),
        "temperature": ("Reaction temperature.", CELSIUS, None),
        "replicate": ("Replicate number.", None, None),
        "num_scans": ("Scans per read.", None, None),
        "time_per_read": ("Time per read.", None, None),
        "total_kinetic_reads": ("Number of kinetic reads.", None, None),
        "total_kinetic_time": ("Total kinetic time.", None, None),
        "probe": ("Chemical probe.", None, None),
        "probe_conc": ("Probe concentration (used as dms_conc by adduction fits).", MOLAR, None),
        "probe_solvent": ("Probe solvent.", None, None),
        "substrate": ("Substrate.", None, None),
        "substrate_conc": ("Substrate concentration.", None, None),
        "buffer_id": ("meta_buffers.id.", None, None),
        "nmr_machine": ("NMR instrument.", None, None),
        "kinetic_data_dir": ("Directory with the kinetic data.", None, None),
        "mnova_analysis_dir": ("Directory with the Mnova analysis.", None, None),
        "raw_fid_dir": ("Directory with the raw FIDs.", None, None),
    },
    "nmr_trace_files": {
        "id": _ID,
        "nmr_reaction_id": ("nmr_reactions.id.", None, None),
        "role": ("Role of the trace in the fit, such as decay_trace.", None, None),
        "path": ("Absolute path to the trace file.", None, None),
        "species": ("Species the trace follows.", None, None),
        "checksum": ("Checksum of the trace file.", None, None),
        "task_id": _TASK,
        "created_at": _CREATED,
    },
    "nmr_fit_runs": {
        "id": _ID,
        "task_id": _TASK,
        "nmr_reaction_id": ("nmr_reactions.id.", None, None),
        "plugin": ("NMR fit plugin.", None, ["lmfit_deg", "ode_lsq_ntp_add"]),
        "model": ("Fit model.", None, None),
        "species": ("Species fitted.", None, None),
        "params_json": ("JSON plugin options and fit parameters.", None, None),
        "status": ("Fit status.", None, ["running", "completed", "failed"]),
        "message": ("Status message.", None, None),
        "started_at": ("UTC start time.", None, None),
        "finished_at": ("UTC finish time.", None, None),
    },
    "nmr_fit_params": {
        "id": _ID,
        "fit_run_id": ("nmr_fit_runs.id.", None, None),
        "param_name": ("Parameter name; see meta_param_dictionary domain nmr.<plugin>.", None, None),
        "param_numeric": ("Numeric value.", None, None),
        "param_text": ("Text value.", None, None),
        "units": ("Units of the value.", None, None),
        "created_at": _CREATED,
    },
    "core_tasks": {
        "id": _ID,
        "parent_task_id": ("core_tasks.id of the parent task for a work unit.", None, None),
        "unit_key": ("Stable key of the work unit.", None, None),
        "unit_label": ("Label of the work unit.", None, None),
        "unit_index": ("Position of the work unit within its parent.", None, None),
        "task_name": ("Task type.", None, None),
        "scope_kind": ("Kind of scope the task covers.", None, None),
        "scope_id": ("Identifier of the scope.", None, None),
        "output_dir": ("Task output directory.", None, None),
        "label": ("Task label.", None, None),
        "backend": ("Execution backend.", None, None),
        "cache_key": ("Cache key for reuse.", None, None),
        "tool": ("External tool run by the task.", None, None),
        "tool_version": ("Version of the tool.", None, None),
        "config_hash": ("Hash of the task configuration.", None, None),
        "started_at": ("UTC start time.", None, None),
        "ended_at": ("UTC end time.", None, None),
        "state": ("Task state.", None, None),
        "message": ("Status message.", None, None),
    },
    "core_task_attempts": {
        "id": _ID,
        "task_id": ("core_tasks.id.", None, None),
        "try_index": ("Attempt number.", None, None),
        "command": ("Command run.", None, None),
        "resources_json": ("JSON resource request.", None, None),
        "exit_code": ("Process exit code.", None, None),
        "log_path": ("Path to the attempt log.", None, None),
        "stderr_tail": ("Tail of stderr.", None, None),
        "created_at": _CREATED,
    },
    "core_artifacts": {
        "id": _ID,
        "task_id": ("core_tasks.id.", None, None),
        "kind": ("Artifact kind.", None, None),
        "key": ("Artifact key.", None, None),
        "path": ("Artifact path.", None, None),
        "created_at": _CREATED,
    },
    "core_task_scope_members": {
        "id": _ID,
        "task_id": ("core_tasks.id.", None, None),
        "member_kind": ("Kind of scope member.", None, None),
        "member_id": ("Identifier of the member.", None, None),
        "member_label": ("Label of the member.", None, None),
        "extra_json": ("Extra JSON detail.", None, None),
    },
    "core_scheduler_attempts": {
        "id": _ID,
        "attempt_id": ("core_task_attempts.id.", None, None),
        "executor_profile": ("Executor profile name.", None, None),
        "executor_type": ("Executor type.", None, None),
        "state": ("Scheduler state of the attempt.", None, None),
        "scheduler_id": ("Identifier assigned by the scheduler.", None, None),
        "remote_workdir": ("Remote working directory.", None, None),
        "log_path": ("Path to the scheduler log.", None, None),
        "exit_code": ("Process exit code.", None, None),
        "signal": ("Signal that ended the process.", None, None),
        "error": ("Error message.", None, None),
        "submitted_at": ("UTC submit time.", None, None),
        "started_at": ("UTC start time.", None, None),
        "finished_at": ("UTC finish time.", None, None),
        "collected_at": ("UTC time the outputs were collected.", None, None),
        "job_spec_json": ("JSON job specification.", None, None),
        "config_path": ("Configuration file path.", None, None),
        "created_at": _CREATED,
        "updated_at": ("UTC time of the last update.", None, None),
    },
    "core_state_transitions": {
        "id": _ID,
        "entity_kind": ("Kind of entity whose state changed.", None, None),
        "entity_id": ("Identifier of the entity.", None, None),
        "from_state": ("Previous state.", None, None),
        "to_state": ("New state.", None, None),
        "message": ("Transition message.", None, None),
        "created_at": _CREATED,
    },
    "core_container_provenance": {
        "id": _ID,
        "task_id": ("core_tasks.id.", None, None),
        "oci_reference": ("OCI image reference.", None, None),
        "oci_digest": ("OCI image digest.", None, None),
        "sif_path": ("Path to the SIF image.", None, None),
        "sif_checksum": ("SIF checksum.", None, None),
        "runtime": ("Container runtime.", None, None),
        "runtime_version": ("Runtime version.", None, None),
        "tool_version": ("Version of the tool in the container.", None, None),
        "command": ("Command run in the container.", None, None),
        "execution_host": ("Host that ran the container.", None, None),
        "executor_profile": ("Executor profile name.", None, None),
        "executor_type": ("Executor type.", None, None),
        "recorded_at": ("UTC time the provenance was recorded.", None, None),
        "provenance_json": ("Full provenance record as JSON.", None, None),
    },
}

# (meaning, units, log_base)
ParamSpec = Tuple[str, Optional[str], Optional[str]]


def _with_err(name: str, meaning: str, units: Optional[str], log_base: Optional[str] = None) -> Dict[str, ParamSpec]:
    return {
        name: (meaning, units, log_base),
        name + "_err": ("Standard error of %s." % name, units, log_base),
    }


def _merge(*parts: Dict[str, ParamSpec]) -> Dict[str, ParamSpec]:
    merged: Dict[str, ParamSpec] = {}
    for part in parts:
        merged.update(part)
    return merged


_PROBE_TC: Dict[str, ParamSpec] = _merge(
    _with_err("kobs", "Observed probe reaction rate constant.", PER_S),
    _with_err("kdeg", "Probe degradation rate constant.", PER_S),
    _with_err("kappa", "kobs/kdeg.", DIMENSIONLESS),
    _with_err("fmod0", "Background fraction modified at time zero.", DIMENSIONLESS),
    _with_err("log_kobs", "Natural log of kobs.", LN_PER_S, "e"),
    _with_err("log_kdeg", "Natural log of kdeg.", LN_PER_S, "e"),
    _with_err("log_kappa", "Natural log of kappa.", LN_DIMENSIONLESS, "e"),
    _with_err("log_fmod0", "Natural log of fmod0.", LN_DIMENSIONLESS, "e"),
    {"diag:r2": ("Coefficient of determination of the fit.", DIMENSIONLESS, None)},
)

_ARRHENIUS: Dict[str, ParamSpec] = _merge(
    _with_err("slope", "Slope of ln(k) against 1/T (equals -Ea/R).", KELVIN),
    _with_err("intercept", "Intercept of ln(k) against 1/T (ln of the pre-exponential factor).", LN_PER_S, "e"),
    {
        "activation_energy_kcal_per_mol": ("Arrhenius activation energy Ea = -slope * R.", KCAL_PER_MOL, None),
        "activation_energy_err_kcal_per_mol": ("Standard error of the activation energy.", KCAL_PER_MOL, None),
        "activation_energy_sd_kcal_per_mol": ("Posterior standard deviation of the activation energy.", KCAL_PER_MOL, None),
        "activation_energy_q2_5_kcal_per_mol": ("2.5% posterior quantile of the activation energy.", KCAL_PER_MOL, None),
        "activation_energy_q97_5_kcal_per_mol": ("97.5% posterior quantile of the activation energy.", KCAL_PER_MOL, None),
        "fixed_activation_energy_kcal_per_mol": ("Activation energy of the shared global slope.", KCAL_PER_MOL, None),
        "diag:r2": ("Coefficient of determination of the fit.", DIMENSIONLESS, None),
    },
)

_TWO_STATE: Dict[str, ParamSpec] = _merge(
    _with_err("a", "Slope of the unfolded-state baseline, ln(k) against 1/T.", KELVIN),
    _with_err("b", "Intercept of the unfolded-state baseline.", LN_PER_S, "e"),
    _with_err("c", "Slope of the folded-state baseline, ln(k) against 1/T.", KELVIN),
    _with_err("d", "Intercept of the folded-state baseline.", LN_PER_S, "e"),
    _with_err("f", "Two-state unfolding enthalpy (van 't Hoff ΔH).", KCAL_PER_MOL),
    _with_err("g", "Melting temperature Tm.", CELSIUS),
)

_NMR_DEG: Dict[str, ParamSpec] = {
    "k_value": ("Degradation rate constant kdeg = 1/tau.", PER_S, None),
    "k_error": ("Standard error of k_value.", PER_S, None),
    "tau": ("Exponential decay time constant.", SECONDS, None),
    "decay_stderr": ("Standard error of tau.", SECONDS, None),
    "amplitude": ("Exponential amplitude (peak-integral scale).", None, None),
    "r2": ("Coefficient of determination of the fit.", DIMENSIONLESS, None),
    "chisq": ("Chi-square of the fit.", None, None),
    "aic": ("Akaike information criterion.", None, None),
    "bic": ("Bayesian information criterion.", None, None),
    "species": ("Species fitted.", None, None),
    "model": ("Fit model.", None, None),
}

_NMR_ADD: Dict[str, ParamSpec] = {
    "k_value": ("Second-order adduction rate constant k_add.", PER_M_PER_S, None),
    "k_error": ("Standard error of k_add.", PER_M_PER_S, None),
    "k_deg": ("Probe degradation rate constant fitted alongside k_add.", PER_S, None),
    "S_factor": ("Fixed scale factor applied to the probe trace.", DIMENSIONLESS, None),
    "r2": ("Coefficient of determination of the fit.", DIMENSIONLESS, None),
    "chisq": ("Reduced chi-square of the fit.", None, None),
    "success": ("1 when the optimizer reported success.", None, None),
    "message": ("Optimizer message.", None, None),
    "species": ("Species fitted.", None, None),
    "model": ("Fit model.", None, None),
}

PARAM_DICTIONARY: Dict[str, Dict[str, ParamSpec]] = {
    "probe_tc": _PROBE_TC,
    "tempgrad.arrhenius": _ARRHENIUS,
    "tempgrad.two_state_melt": _TWO_STATE,
    "nmr.lmfit_deg": _NMR_DEG,
    "nmr.ode_lsq_ntp_add": _NMR_ADD,
}


def param_units(domain: Optional[str], param_name: str) -> Optional[str]:
    """Return the dictionary units of ``param_name`` in ``domain``, or None."""
    if not domain:
        return None
    spec = PARAM_DICTIONARY.get(domain, {}).get(param_name)
    return spec[1] if spec else None


def table_rows() -> Iterator[Tuple[str, str, str, Optional[str], Optional[str]]]:
    """Rows for ``meta_dictionary``."""
    for table, columns in TABLE_DICTIONARY.items():
        for column, (meaning, units, allowed) in columns.items():
            yield table, column, meaning, units, json.dumps(allowed) if allowed else None


def param_rows() -> Iterator[Tuple[str, str, str, Optional[str], Optional[str]]]:
    """Rows for ``meta_param_dictionary``."""
    for domain, params in PARAM_DICTIONARY.items():
        for name, (meaning, units, log_base) in params.items():
            yield domain, name, meaning, units, log_base


def fingerprint() -> str:
    """Hash of the dictionary content, used to skip unchanged refreshes."""
    payload = json.dumps([list(table_rows()), list(param_rows())], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
