"""Data dictionary of a nerd store: ``meta_dictionary`` and ``meta_param_dictionary``.

Ported from ``nerd/db/dictionary.py`` for the 0.3 layout. ``open_store``
writes both tables when it creates a store and rewrites them when this
module changes (see :func:`fingerprint`).

Conventions are unchanged: ``units = None`` means unknown or not applicable;
a natural-log value has ``log_base = 'e'`` and units ``ln(<unit>)``;
temperatures are in °C, times in s, concentrations in M and energies in
kcal/mol. Where a column carries a fixed unit its name ends in it
(``temperature_c``, ``reaction_time_s``, ``probe_concentration_m``).

Parameter domains:

* ``timecourse``: ``timecourse_params`` (was ``probe_tc``).
* ``tempgrad.<fit_kind>``: ``tempgrad_params``, keyed by ``tempgrad_fits.fit_kind``.
* ``nmr.<plugin>``: ``nmr_params``, keyed by ``nmr_fits.plugin``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, Iterator, Optional, Tuple

from nerd.store import schema

DIMENSIONLESS = "dimensionless"
PER_S = "1/s"
LN_PER_S = "ln(1/s)"
LN_DIMENSIONLESS = "ln(dimensionless)"
KCAL_PER_MOL = "kcal/mol"
CELSIUS = "°C"
KELVIN = "K"
MOLAR = "M"
SECONDS = "s"
MINUTES = "min"
PER_M_PER_S = "1/(M·s)"

_BOOL = ["0", "1"]

# (meaning, units, allowed_values)
ColumnSpec = Tuple[str, Optional[str], Optional[list]]

_CREATED = ("UTC time the row was written.", None, None)
_ADDED_BY = ("people.id of the person who added the registry entry.", None, None)
# Local paths in the inputs store (nerd.inputs.paths).
_PROJECT_PATH = (": experiment:<path relative to the experiment root>, or absolute for data on another "
                 "drive or volume.")
_RESULT = ("results.id of the result the row belongs to.", None, None)
_FIT_INDEX = ("Number of the fit within its result (1, 2, ...).", None, None)
_SITE = ("Nucleotide position in the construct (nucleotides.site).", None, None)
_TASK = ("core_tasks.id of the task.", None, None)


def _tall_params(domain: str) -> Dict[str, ColumnSpec]:
    return {
        "result_id": _RESULT,
        "fit_index": _FIT_INDEX,
        "param_name": ("Parameter name; see meta_param_dictionary domain %s." % domain, None, None),
        "param_numeric": ("Numeric value.", None, None),
        "param_text": ("Text value.", None, None),
        "units": ("Units of the value.", None, None),
    }


def _additive_link(owner_table: str, owner_column: str) -> Dict[str, ColumnSpec]:
    return {
        owner_column: ("%s.id." % owner_table, None, None),
        "additive_id": ("additives.id.", None, None),
        "concentration": ("Additive concentration, in unit.", None, None),
        "unit": ("Unit of concentration, such as M or mM.", None, None),
    }


#: ``mut_count_metrics.name`` -> (units, meaning). The names do not depend on the
#: counting tool; a tool's parser records the ones its output reports (for
#: ShapeMapper 2, see nerd.pipeline.plugins.mutcount.outputs.alignment_metrics).
PAIRS = "pairs"
READS = "reads"
NUCLEOTIDES = "nt"
PERCENT = "%"
MUT_COUNT_METRICS: Dict[str, Tuple[str, str]] = {
    "read_pairs": (PAIRS, "Read pairs given to read merging (R1 and R2 together count once)."),
    "merged_pct": (PERCENT, "Percent of read pairs merged into one read."),
    "merged_mean_len": (NUCLEOTIDES, "Mean length of the merged reads (the mean insert)."),
    "too_short": (PAIRS, "Read pairs too short to merge."),
    "not_merged": (PAIRS, "Read pairs not merged for want of an unambiguous overlap (too_short not "
                          "included)."),
    "aligned_pct": (PERCENT, "Percent of reads aligned: merged reads and the mates of unmerged pairs, "
                             "as the aligner counts its overall alignment rate."),
    "aligned_once_pct": (PERCENT, "Percent of reads aligned exactly once (same reads as aligned_pct)."),
    "aligned_multi_pct": (PERCENT, "Percent of reads aligned more than once (same reads as aligned_pct)."),
    "not_aligned_pct": (PERCENT, "Percent of reads not aligned (same reads as aligned_pct)."),
    "counted_reads": (READS, "Reads the mutation counter counted."),
    "median_depth": (READS, "Median read depth over the construct's sites (modrate profile)."),
    "median_mutation_rate": (DIMENSIONLESS, "Median mutation rate over the construct's sites with a rate "
                                            "(modrate profile)."),
}

TABLE_DICTIONARY: Dict[str, Dict[str, ColumnSpec]] = {
    "nerd_meta": {
        "key": ("Metadata key: role, schema_version, nerd_version, experiment_id, owner, "
                "created_at, derived_fingerprint, sealed, sealed_at.", None, None),
        "value": ("Metadata value as text.", None, None),
        "updated_at": ("UTC time the value was last written.", None, None),
    },
    "meta_dictionary": {
        "table_name": ("Described table.", None, None),
        "column_name": ("Described column.", None, None),
        "meaning": ("What the column holds.", None, None),
        "units": ("Units of the column, or NULL when unknown or not applicable.", None, None),
        "allowed_values": ("JSON list of allowed values for enumerated columns.", None, None),
    },
    "meta_param_dictionary": {
        "domain": ("Fit domain: timecourse, tempgrad.<fit_kind> or nmr.<plugin>.", None, None),
        "param_name": ("Parameter name as written to a *_params table.", None, None),
        "meaning": ("What the parameter holds.", None, None),
        "units": ("Units of the parameter, or NULL when unknown.", None, None),
        "log_base": ("'e' when the value is a natural log, otherwise NULL.", None, None),
    },
    # --- registry copies ---
    "constructs": {
        "id": ("Construct ID: con_ + hash of the normalized sequence.", None, None),
        "family": ("Construct family, or NULL when the registry entry gives none.", None, None),
        "name": ("Construct name.", None, None),
        "version": ("Construct version, or NULL when the registry entry gives none.", None, None),
        "sequence": ("Sequence as entered (case marks primer flanks).", None, None),
        "disp_name": ("Display name.", None, None),
        "added_by": _ADDED_BY,
    },
    "nucleotides": {
        "construct_id": ("constructs.id.", None, None),
        "site": ("Nucleotide position in the construct.", None, None),
        "base": ("Nucleotide base.", None, None),
        "base_region": ("Region label; by default 0, 1, 2 for the 5' flank, target and 3' flank.", None, None),
    },
    "buffers": {
        "id": ("Buffer ID: buf_ + slug of the name.", None, None),
        "name": ("Buffer name.", None, None),
        "disp_name": ("Display name.", None, None),
        "pH": ("Buffer pH.", None, None),
        "composition": ("Buffer composition as free text, as written in the sample sheet.", None, None),
        "added_by": _ADDED_BY,
    },
    "buffer_components": {
        "buffer_id": ("buffers.id.", None, None),
        "name": ("Component name.", None, None),
        "position": ("Order of the component in the buffer (1, 2, ...).", None, None),
        "concentration": ("Component concentration, in unit.", None, None),
        "unit": ("Unit of concentration, such as M, mM or % (v/v).", None, None),
    },
    "additives": {
        "id": ("Additive ID: add_ + slug of the name.", None, None),
        "name": ("Additive name, such as ZTP or MgCl2.", None, None),
        "kind": ("Kind of additive.", None, list(schema.ADDITIVE_KINDS)),
        "default_unit": ("Unit used when a concentration is given without one.", None, None),
        "added_by": _ADDED_BY,
    },
    "probes": {
        "id": ("Probe ID: prb_ + slug of the name.", None, None),
        "name": ("Probe name, such as dms.", None, None),
        "disp_name": ("Display name.", None, None),
        "solvent": ("Usual solvent of the probe stock.", None, None),
        "added_by": _ADDED_BY,
    },
    "people": {
        "id": ("Person ID: ppl_ + NetID.", None, None),
        "netid": ("NetID.", None, None),
        "name": ("Full name.", None, None),
    },
    # --- inputs ---
    "sequencing_runs": {
        "id": ("Sequencing run ID (UUIDv7).", None, None),
        "run_name": ("Sequencing run name.", None, None),
        "date": ("Sequencing run date.", None, None),
        "sequencer": ("Sequencer model.", None, None),
        "run_manager": ("Person who ran the sequencer.", None, None),
        "created_at": _CREATED,
    },
    "samples": {
        "id": ("Sample ID (UUIDv7). One probing reaction and its FASTQ pair; unique per sequencing run "
               "and sample_name.", None, None),
        "sample_name": ("Sample name.", None, None),
        "sequencing_run_id": ("sequencing_runs.id.", None, None),
        "fq_source": ("Where the FASTQ files live: 'local', 'remote_hpc:<executor>' or 'sra'.", None, None),
        "fq_dir": ("Directory holding the FASTQ files: for a local source experiment:<path relative to the "
                   "experiment root> (absolute only for data on another drive or volume); for a remote one, "
                   "as written.", None, None),
        "r1_file": ("Read-1 FASTQ file name.", None, None),
        "r2_file": ("Read-2 FASTQ file name.", None, None),
        "construct_id": ("constructs.id.", None, None),
        "buffer_id": ("buffers.id.", None, None),
        "probe_id": ("probes.id.", None, None),
        "temperature_c": ("Reaction temperature.", CELSIUS, None),
        "probe_concentration_m": ("Probe concentration.", MOLAR, None),
        "reaction_time_s": ("Probe reaction time.", SECONDS, None),
        "treated": ("1 for probe-treated, 0 for untreated control.", None, _BOOL),
        "replicate": ("Replicate number.", None, None),
        "rt_protocol": ("Reverse-transcription protocol.", None, None),
        "done_by": ("Person who ran the reaction, as written; a people row exists when it names a NetID, "
                    "people.id or a registry name.", None, None),
        "created_at": _CREATED,
    },
    "sample_additives": _additive_link("samples", "sample_id"),
    "derived_samples": {
        "id": ("Derived sample ID (smp_ UUIDv7); a mut_count subject of kind derived_sample.", None, None),
        "parent_sample_id": ("samples.id of the source sample.", None, None),
        "child_name": ("Name of the derived sample.", None, None),
        "kind": ("Kind of derivation, such as subsample.", None, None),
        "tool": ("Tool that produces the derived sample.", None, None),
        "cmd_template": ("Command template used.", None, None),
        "params_json": ("JSON parameters used.", None, None),
        "cache_key": ("Cache key for reuse.", None, None),
        "created_at": _CREATED,
    },
    "reaction_groups": {
        "id": ("Reaction group ID (UUIDv7).", None, None),
        "label": ("Reaction group label.", None, None),
        "varies": (
            "The one condition that differs among the group's treated samples: time, temperature, "
            "probe_concentration, or additive:<additives.id>.", None,
            list(schema.VARIES) + [schema.VARIES_ADDITIVE_PREFIX + "<additive id>"],
        ),
        "construct_id": ("constructs.id every member shares (it never varies within a group).", None, None),
        "buffer_id": ("buffers.id every member shares (it never varies within a group).", None, None),
        "probe_id": ("probes.id shared by every treated member (untreated controls may differ).", None, None),
        "temperature_c": ("Reaction temperature shared by every member; NULL when it varies.", CELSIUS, None),
        "probe_concentration_m": (
            "Probe concentration shared by every treated member; NULL when it varies.", MOLAR, None),
        "reaction_time_s": ("Reaction time shared by every treated member; NULL when it varies.", SECONDS, None),
        "rt_protocol": ("Reverse-transcription protocol every member shares.", None, None),
        "created_at": _CREATED,
    },
    "reaction_group_members": {
        "group_id": ("reaction_groups.id.", None, None),
        "sample_id": ("samples.id of a member sample.", None, None),
    },
    "nmr_reactions": {
        "id": ("NMR reaction ID (UUIDv7).", None, None),
        "reaction_type": ("NMR reaction type, such as deg or add.", None, None),
        "temperature_c": ("Reaction temperature.", CELSIUS, None),
        "replicate": ("Replicate number.", None, None),
        "num_scans": ("Scans per read.", None, None),
        "time_per_read_min": ("Time per spectrum.", MINUTES, None),
        "total_kinetic_reads": ("Number of kinetic reads.", None, None),
        "total_kinetic_time_s": ("Total kinetic time.", SECONDS, None),
        "probe_id": ("probes.id.", None, None),
        "probe_concentration_m": ("Probe concentration (used as dms_conc by adduction fits).", MOLAR, None),
        "probe_solvent": ("Probe solvent.", None, None),
        "substrate": ("Substrate.", None, None),
        "substrate_concentration_m": ("Substrate concentration.", MOLAR, None),
        "buffer_id": ("buffers.id.", None, None),
        "nmr_machine": ("NMR instrument.", None, None),
        "kinetic_data_dir": ("Directory with the kinetic data" + _PROJECT_PATH, None, None),
        "mnova_analysis_dir": ("Directory with the Mnova analysis" + _PROJECT_PATH, None, None),
        "raw_fid_dir": ("Directory with the raw FIDs" + _PROJECT_PATH, None, None),
        "created_at": _CREATED,
    },
    "nmr_reaction_additives": _additive_link("nmr_reactions", "nmr_reaction_id"),
    "nmr_trace_files": {
        "nmr_reaction_id": ("nmr_reactions.id.", None, None),
        "role": ("Role of the trace in the fit, such as decay_trace.", None, None),
        "path": ("The trace file" + _PROJECT_PATH, None, None),
        "species": ("Species the trace follows.", None, None),
        "checksum": ("Checksum of the trace file.", None, None),
        "task_id": ("core_tasks.id of the task that registered the trace (not a foreign key).", None, None),
        "created_at": _CREATED,
    },
    # --- results ---
    "results": {
        "id": ("Result ID (UUIDv7).", None, None),
        "step": ("Step that made the result.", None, list(schema.STEPS)),
        "subject_kind": ("Kind of thing the result covers.", None, list(schema.SUBJECT_KINDS)),
        "subject_id": (
            "ID of the sample, derived sample, reaction group or NMR reaction, or the series key "
            "of a tempgrad result. Lives in the inputs store; not a foreign key.", None, None,
        ),
        "owner": ("people.id of the person who made the result.", None, None),
        "version": ("1, 2, ... within (owner, step, subject_kind, subject_id).", None, None),
        "settings_json": ("Step settings as canonical JSON (sorted keys, no whitespace).", None, None),
        "settings_hash": ("SHA-256 of settings_json without its notes key (D3).", None, None),
        "uses_hash": ("SHA-256 of the sorted result_uses rows as canonical JSON.", None, None),
        "task_id": ("core_tasks.id of the task that made the result (not a foreign key).", None, None),
        "status": ("Result status.", None, list(schema.RESULT_STATUSES)),
        "message": ("Status message, such as why the result failed.", None, None),
        "pick": ("The owner's review mark; NULL when unmarked.", None, list(schema.PICKS)),
        "picked_at": ("UTC time pick was last set.", None, None),
        "created_at": _CREATED,
    },
    "result_uses": {
        "result_id": _RESULT,
        "used_kind": ("Kind of thing the result uses.", None, list(schema.USED_KINDS)),
        "used_id": ("ID of the used result or input; may live in another store.", None, None),
        "role": (
            "What the used thing is for: '' (the subject), counts, point:<T> C, excluded, ...", None, None,
        ),
    },
    "result_qc": {
        "result_id": _RESULT,
        "check_name": ("QC check name; see docs/cli/qc.md.", None, None),
        "item": ("What was checked, such as a sample or round; '' for the whole result.", None, None),
        "status": ("Check outcome.", None, ["pass", "warn", "fail", "not_configured"]),
        "observed_numeric": ("Observed value, when numeric.", None, None),
        "observed_text": ("Observed value, when not numeric.", None, None),
        "comparator": ("Direction that passes: >= (higher is better) or <= (lower is better).", None, [">=", "<="]),
        "warn": ("Configured warn threshold.", None, None),
        "fail": ("Configured fail threshold.", None, None),
        "message": ("Check message.", None, None),
    },
    "mut_count_details": {
        "result_id": _RESULT,
        "software_name": ("Mutation-counting software.", None, None),
        "software_version": ("Software version.", None, None),
        "run_args": ("Arguments passed to the software.", None, None),
        "run_datetime": ("When the software ran.", None, None),
        "output_dir": ("Output directory of the software.", None, None),
    },
    "mut_count_values": {
        "result_id": _RESULT,
        "valtype": ("Value type, such as modrate or GAmodrate.", None, None),
        "site": _SITE,
        "fmod": ("Fraction modified at the nucleotide.", DIMENSIONLESS, None),
        "read_depth": ("Read depth at the nucleotide.", None, None),
        "outlier": ("1 when the value is flagged as an outlier.", None, _BOOL),
    },
    "mut_count_metrics": {
        "result_id": _RESULT,
        "name": ("Metric name, the same for every counting tool (see docs/guides/probe-mutcount.md). "
                 "Only the metrics the tool reported are recorded.", None, list(MUT_COUNT_METRICS)),
        "value": ("Metric value, in units.", None, None),
        "units": ("Units of the value: pairs, reads, nt, % or dimensionless.", None, None),
    },
    "timecourse_fits": {
        "result_id": _RESULT,
        "fit_index": _FIT_INDEX,
        "fit_kind": ("Fit round: round1_free, round2_global, round2_global_profiled, round3_constrained.",
                     None, None),
        "site": ("Nucleotide position; NULL for a group-level (global) fit.", None, None),
        "valtype": ("Value type fitted.", None, None),
        "model": ("Fit model.", None, None),
        "is_best": ("1 on the round chosen for this site and valtype within the result: the most "
                    "advanced round (constrained > global > free) with a finite kobs; 0 otherwise "
                    "and on group-level rows.", None, _BOOL),
        "created_at": _CREATED,
    },
    "timecourse_params": _tall_params("timecourse"),
    "tempgrad_fits": {
        "result_id": _RESULT,
        "fit_index": _FIT_INDEX,
        "fit_kind": ("Temperature-gradient fit mode.", None, ["arrhenius", "two_state_melt"]),
        "data_source": ("Where the input rates came from.", None, None),
        "target_label": ("Label of the fitted series within the result.", None, None),
        "site": ("Nucleotide position, for per-site series; else NULL.", None, None),
        "created_at": _CREATED,
    },
    "tempgrad_params": _tall_params("tempgrad.<fit_kind>"),
    "nmr_fits": {
        "result_id": _RESULT,
        "fit_index": _FIT_INDEX,
        "plugin": ("NMR fit plugin.", None, ["lmfit_deg", "ode_lsq_ntp_add"]),
        "model": ("Fit model.", None, None),
        "species": ("Species fitted.", None, None),
        "params_json": ("JSON plugin options and fit parameters.", None, None),
        "status": ("Fit status.", None, ["running", "completed", "failed"]),
        "message": ("Status message.", None, None),
        "started_at": ("UTC start time.", None, None),
        "finished_at": ("UTC finish time.", None, None),
    },
    "nmr_params": _tall_params("nmr.<plugin>"),
    # --- review ---
    "staged_exclusions": {
        "id": ("Staged drop ID (stg_, UUIDv7).", None, None),
        "owner": ("people.id of the person who staged the drop; only they refit with it.", None, None),
        "group_id": ("reaction_groups.id of the group whose next fit leaves it out.", None, None),
        "kind": ("What is dropped: a whole sample (a time point) or one point (sample, site, valtype).",
                 None, ["sample", "point"]),
        "sample_id": ("samples.id of the sample (the time point) dropped or holding the point.", None, None),
        "site": ("Site of a dropped point; NULL for a sample.", None, None),
        "valtype": ("Value type of a dropped point (modrate, ...); NULL for a sample.", None, None),
        "reason": ("Why it is dropped, in the person's words; the refit's settings keep it under notes.",
                   None, None),
        "created_at": _CREATED,
        "task_id": ("core_tasks.id of the refit using the drop; NULL while it waits for one. The drop is deleted "
                    "when that refit's result is usable, and waits again when it is not.", None, None),
    },
    "events": {
        "id": ("Event ID (evt_, UUIDv7, so IDs sort by time).", None, None),
        "owner": ("people.id of the person who acted.", None, None),
        "at": ("UTC time of the event.", None, None),
        "kind": ("What happened.", None, list(schema.EVENT_KINDS)),
        "subject_kind": ("Kind of the subject acted on (reaction_group, sample, ...).", None, None),
        "subject_id": ("ID of the subject acted on.", None, None),
        "result_id": ("results.id of the result acted on or made, if any.", None, None),
        "detail_json": ("JSON detail: the version, the reason, a refit's changes.", None, None),
    },
    # --- tasks ---
    "core_tasks": {
        "id": ("Task ID (UUIDv7).", None, None),
        "owner": ("people.id of the person who ran the task.", None, None),
        "parent_task_id": ("core_tasks.id of the parent task for a work unit.", None, None),
        "unit_key": ("Stable key of the work unit.", None, None),
        "unit_label": ("Label of the work unit.", None, None),
        "unit_index": ("Position of the work unit within its parent.", None, None),
        "task_name": ("Task type.", None, None),
        "scope_kind": ("Kind of scope the task covers.", None, None),
        "scope_id": ("ID of the scope.", None, None),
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
        "task_id": _TASK,
        "try_index": ("Attempt number within the task (1, 2, ...).", None, None),
        "command": ("Command run.", None, None),
        "resources_json": ("JSON resource request.", None, None),
        "exit_code": ("Process exit code.", None, None),
        "log_path": ("Path to the attempt log.", None, None),
        "stderr_tail": ("Tail of stderr.", None, None),
        "created_at": _CREATED,
    },
    "core_scheduler_attempts": {
        "task_id": _TASK,
        "try_index": ("core_task_attempts.try_index of the attempt.", None, None),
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
        "task_id": _TASK,
        "seq": ("Order of the transition within its task (1, 2, ...).", None, None),
        "entity_kind": ("What changed state.", None, ["task", "attempt"]),
        "try_index": ("Attempt number when entity_kind is attempt, else NULL.", None, None),
        "from_state": ("Previous state.", None, None),
        "to_state": ("New state.", None, None),
        "message": ("Transition message.", None, None),
        "created_at": _CREATED,
    },
    "core_artifacts": {
        "task_id": _TASK,
        "kind": ("Artifact kind.", None, None),
        "key": ("Artifact key; '' when the kind has one artifact per task.", None, None),
        "path": ("Artifact path.", None, None),
        "created_at": _CREATED,
    },
    "core_task_scope_members": {
        "task_id": _TASK,
        "member_kind": ("Kind of scope member.", None, None),
        "member_id": ("ID of the member, or its label when it has no ID.", None, None),
        "member_label": ("Label of the member.", None, None),
        "extra_json": ("Extra JSON detail.", None, None),
    },
    "core_container_provenance": {
        "task_id": _TASK,
        "oci_reference": ("OCI image reference the SIF came from; empty for a configured SIF "
                          "whose file name carries no digest.", None, None),
        "oci_digest": ("OCI image digest; null for a configured SIF whose file name carries none.",
                       None, None),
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


_TIMECOURSE: Dict[str, ParamSpec] = _merge(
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
    "timecourse": _TIMECOURSE,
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
            yield table, column, meaning, units, json.dumps(allowed, ensure_ascii=False) if allowed else None


def param_rows() -> Iterator[Tuple[str, str, str, Optional[str], Optional[str]]]:
    """Rows for ``meta_param_dictionary``."""
    for domain, params in PARAM_DICTIONARY.items():
        for name, (meaning, units, log_base) in params.items():
            yield domain, name, meaning, units, log_base


def fingerprint() -> str:
    """Hash of the dictionary content, so an unchanged store is not rewritten."""
    payload = json.dumps([list(table_rows()), list(param_rows())], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write(conn) -> None:
    """Replace both dictionary tables inside the caller's transaction."""
    conn.execute("DELETE FROM meta_dictionary")
    conn.executemany(
        "INSERT INTO meta_dictionary (table_name, column_name, meaning, units, allowed_values) "
        "VALUES (?, ?, ?, ?, ?)",
        list(table_rows()),
    )
    conn.execute("DELETE FROM meta_param_dictionary")
    conn.executemany(
        "INSERT INTO meta_param_dictionary (domain, param_name, meaning, units, log_base) "
        "VALUES (?, ?, ?, ?, ?)",
        list(param_rows()),
    )
