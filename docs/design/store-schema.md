# nerd stores: the 0.3 schema

Status: written 2026-12-05 for wave 4.5a, task A1; updated by A3 (results), A2 (inputs), A4a (reading), A4b (tasks) and A4c (the switch-over), whose schema changes and decisions are listed at the end. The code is in `nerd/store/`; `nerd/steps/` writes results files, `nerd/inputs/` the inputs file, `nerd/read/` reads them together, and `nerd/tasks/` runs the workflows over them. Since A4c (nerd 0.3.0) the whole pipeline uses these stores and the 0.2 database code is gone; A6 (save to lab) builds saved stores. This page is the reference: what each file holds, the rules for versions and picks, and where every 0.2 table and column goes. An experiment is the folder holding `.nerd/`; the code still calls it a project (`project_root`, `project_uuid`, `open_project_reader`).

## Files and roles

Every nerd store uses the same tables. `nerd_meta.role` says which of them the file may write; triggers installed when the file is created refuse every other write, with a message naming the table and the role.

| Role | File | Written by | May write |
|---|---|---|---|
| `inputs` | `<experiment>/.nerd/inputs.sqlite` | the experiment owner | meta, registry copies, inputs, tasks (the owner's `create` tasks) |
| `results` | `<experiment>/.nerd/results/<netid>.sqlite` | that person | meta, results, tasks |
| `saved` | `<lab>/saved/<netid>/<result_id>.sqlite` | `nerd lab save`, once | everything while it is built; nothing after `seal()` |

A `results` file leaves the registry and input tables empty and points at inputs by ID. A `saved` file holds one result, the inputs it uses, and the IDs of other saved results it uses.

`nerd_meta` keys:

| Key | Value |
|---|---|
| `role` | `inputs`, `results` or `saved` |
| `schema_version` | `1` (also in `PRAGMA user_version`). nerd 0.3.0 ships schema 1 as the baseline: no store was deployed before it, so the A2-A4 changes are part of version 1, not migrations. |
| `nerd_version` | the nerd release that last opened the file for writing |
| `experiment_id` | the experiment the file belongs to (for `saved`: the experiment the result came from) |
| `owner` | `people.id` of the file's writer (`ppl_<netid>`) |
| `created_at` | UTC creation time |
| `derived_fingerprint` | hash of the dictionaries and role guards in code; a write open rewrites them when it changes |
| `sealed`, `sealed_at` | `saved` only: `1` once sealed, and when |

## Opening a store

`nerd.store.connect.open_store(path, role, *, create=False, owner=None, project_uuid=None, read_only=False)` returns an `sqlite3.Connection` (rows are `sqlite3.Row`).

- **Dropbox safety:** `journal_mode=DELETE`, never WAL, so no `-wal`/`-shm` files sync half-written. New files are built under a temporary name and renamed into place. Foreign keys are on and the busy timeout is 5 s.
- **Read-only** opens use a `mode=ro` URI and `PRAGMA query_only`, and write nothing.
- **Identity:** a store carries `PRAGMA application_id = 0x6E657264` ("nerd"). A file without it is never opened for writing.
- **0.2 databases are refused** with one line: the file is a nerd 0.2 database, which nerd 0.3 does not read or migrate; create an experiment with `nerd experiment new` and re-import its samples. Detection opens the old file with `immutable=1`, so not even `-wal`/`-shm` files appear beside it.
- **Checks:** the role must match. A write open must come from the recorded owner, and a sealed saved store cannot be opened for writing. When `project_uuid` (the experiment ID) is given it must match.
- **Writers** also hold `nerd.store.lease.WriterLease(path)` (below), and wrap each write in `nerd.store.connect.transaction(conn)`. `with conn:` alone does not begin a transaction in Python's sqlite3, so a result header and its payload would commit separately.

## Writer lease

`<store>.lease` holds JSON with `host`, `pid`, `user`, `acquired_at` and `heartbeat`. While the lease is held, a background thread rewrites the heartbeat every 30 s. Another writer that finds the lease:

| Lease found | Outcome |
|---|---|
| its own (same host and pid) | shares it; nested `with` blocks work |
| a process on this host that is no longer running | takes it over with a warning |
| fresher than `stale_after` (default 300 s) | `LeaseError` naming the user, host, pid and when it was last seen |
| older than that | takes it over with a warning (`took_over` holds the old lease) |

A writer whose lease was taken over gets `LeaseError` at its next `refresh()` or `check()`. Readers never need a lease.

## IDs

All primary keys are TEXT IDs from `nerd.ids`, or composite keys made of such an ID plus a number local to it (`fit_index`, `try_index`, `seq`). No autoincrement number crosses a file boundary. Each ID column has a `CHECK (id GLOB '<prefix>_*')`.

| Kind | Prefix | How it is made | Table |
|---|---|---|---|
| construct | `con_` | first 16 hex digits of SHA-256 of the normalized sequence | `constructs` |
| buffer | `buf_` | slug of the name | `buffers` |
| additive | `add_` | slug of the name | `additives` |
| probe | `prb_` | slug of the name | `probes` |
| person | `ppl_` | slug of the NetID | `people`, every `owner` column |
| sequencing run | `seq_` | slug of the run_name (0.3.6 and older wrote a UUIDv7; those stay valid) | `sequencing_runs` |
| sample | `smp_` | UUIDv7 | `samples`, `derived_samples` |
| reaction group | `grp_` | UUIDv7 | `reaction_groups` |
| NMR reaction | `nmr_` | UUIDv7 | `nmr_reactions` |
| result | `res_` | UUIDv7 | `results` |
| task | `tsk_` | UUIDv7 | `core_tasks` |
| staged exclusion | `stg_` | UUIDv7 | `staged_exclusions` |
| event | `evt_` | UUIDv7 | `events` |

Columns that point into another file are not foreign keys, because SQLite cannot enforce a key across attached files: `results.subject_id`, `result_uses.used_id`, `results.task_id` and `nmr_trace_files.task_id`. `nerd db check` (A4) verifies them. References within a file are foreign keys.

## Tables by role

Writable by role: **I** = inputs, **R** = results, **S** = saved (until sealed).

### Meta (I, R, S)

| Table | Key | Holds |
|---|---|---|
| `nerd_meta` | `key` | facts about the file (above) |
| `meta_dictionary` | `table_name, column_name` | meaning, units and allowed values of every column |
| `meta_param_dictionary` | `domain, param_name` | meaning, units and log base of every fit parameter; domains `timecourse`, `tempgrad.<fit_kind>`, `nmr.<plugin>` |

### Registry copies (I, S)

The inputs file keeps a copy of every lab registry entry it uses, so an experiment is self-contained. `nerd.inputs.create_inputs` copies an entry the first time a sample or NMR reaction uses it, and never changes a copy afterwards. A lab entry that differs from the experiment's copy is a `registry_conflict` issue, not an update.

| Table | Key | Holds |
|---|---|---|
| `constructs` | `id` | family, name, version (both NULL when the registry entry gives none), sequence, disp_name, added_by |
| `nucleotides` | `construct_id, site` | base and base_region of each site |
| `buffers` | `id` | name, disp_name, pH, composition (free text), added_by |
| `buffer_components` | `buffer_id, name` | structured composition: position, concentration, unit |
| `additives` | `id` | name, kind (`ligand`, `metal`, `other`), default_unit, added_by |
| `probes` | `id` | name, disp_name, solvent, added_by |
| `people` | `id` | netid, name |

### Inputs (I, S)

| Table | Key | Holds |
|---|---|---|
| `sequencing_runs` | `id` | run_name, date, sequencer, run_manager |
| `samples` | `id`; unique `(sequencing_run_id, sample_name)` | one probing reaction and its FASTQ pair: sequencing_run_id, sample_name, fq_source, fq_dir, r1_file, r2_file, construct_id, buffer_id, probe_id, temperature_c, probe_concentration_m, reaction_time_s, treated, replicate, rt_protocol, done_by |
| `sample_additives` | `sample_id, additive_id` | concentration and unit of each additive in a sample |
| `derived_samples` | `id` | a subsampled or filtered child of a sample: parent_sample_id, child_name, kind, tool, cmd_template, params_json, cache_key |
| `reaction_groups` | `id` | label, `varies`, and the fixed conditions: construct_id, buffer_id, probe_id, temperature_c, probe_concentration_m, reaction_time_s, rt_protocol (NULL for the condition that varies) |
| `reaction_group_members` | `group_id, sample_id` | which samples are in each group; a sample may be in several |
| `nmr_reactions` | `id` | reaction_type, temperature_c, replicate, num_scans, time_per_read_min, total_kinetic_reads, total_kinetic_time_s, probe_id, probe_concentration_m, probe_solvent, substrate, substrate_concentration_m, buffer_id, nmr_machine, kinetic_data_dir, mnova_analysis_dir, raw_fid_dir |
| `nmr_reaction_additives` | `nmr_reaction_id, additive_id` | concentration and unit of each additive in an NMR reaction |
| `nmr_trace_files` | `nmr_reaction_id, role` | path, species, checksum, task_id |

**Local paths are relative to the experiment root.** A local `samples.fq_dir`, the three `nmr_reactions` directories and `nmr_trace_files.path` are stored as `experiment:<relative path>`, for example `experiment:../demo_data/probe_data`, written with `/`. The relative part may climb out of the experiment with `..`. Readers call `nerd.inputs.resolve_input_path(project_root, stored)`, where `project_root` is the experiment root (the folder holding `.nerd/`) as this computer sees it; the `mut_count` and `nmr_kinetic_fit` steps resolve with `Workspace.project`. An experiment in Dropbox then resolves on every labmate's computer, whatever their home folder. Data on another drive or volume than the experiment is stored absolute, with a `path_not_portable` warning at import. A remote `fq_dir` is stored as written.

`reaction_groups.varies` is one of `time`, `temperature`, `probe_concentration` or `additive:<additive id>` (`nerd.store.schema.is_valid_varies`). A2 validates that only that condition differs among the treated members (`nerd/inputs/groups.py`).

### Results (R, S)

| Table | Key | Holds |
|---|---|---|
| `results` | `id`; unique `(owner, step, subject_kind, subject_id, version)` | the header: step, subject, owner, version, settings_json, settings_hash, uses_hash, task_id, status, message, pick, picked_at, created_at |
| `result_uses` | `result_id, used_kind, used_id, role` | every input and result the result uses |
| `result_qc` | `result_id, check_name, item` | QC checks: status, observed value, comparator, warn and fail thresholds, message |
| `mut_count_details` | `result_id` | software_name, software_version, run_args, run_datetime, output_dir |
| `mut_count_values` | `result_id, valtype, site` | fmod, read_depth, outlier |
| `mut_count_metrics` | `result_id, name` | read and alignment metrics by tool-independent name (read_pairs, merged_pct, merged_mean_len, too_short, not_merged, aligned_pct, aligned_once_pct, aligned_multi_pct, not_aligned_pct, counted_reads, median_depth, median_mutation_rate): value, units. Only what the counting tool reported is recorded (S6, wave 4.5b). |
| `timecourse_fits` | `result_id, fit_index` | one fit per round and site (site NULL for a group-level fit): fit_kind, site, valtype, model, is_best (the round chosen for the site, A3) |
| `timecourse_params` | `result_id, fit_index, param_name` | tall parameters: param_numeric, param_text, units |
| `tempgrad_fits` | `result_id, fit_index` | per view and site of the series: its assembled points (fit_kind `data`), then each engine fit (fit_kind `arrhenius` or `two_state_melt`); data_source (the view), target_label, site |
| `tempgrad_params` | `result_id, fit_index, param_name` | tall parameters |
| `nmr_fits` | `result_id, fit_index` | one fit per plugin and species: plugin, model, species, params_json, status, message, started_at, finished_at |
| `nmr_params` | `result_id, fit_index, param_name` | tall parameters |
| `staged_exclusions` | `id` | a drop the owner staged for the next fit of a group (B3b): owner, group_id, kind (`sample` or `point`), sample_id, site and valtype (a point's), reason, created_at, task_id (the refit using it, NULL while it waits) |
| `events` | `id` | the review history, append-only (B3b): owner, at, kind (`accept`, `unaccept`, `reject`, `stage_drop`, `unstage_drop`, `refit`, `save`), subject_kind, subject_id, result_id, detail_json |

Deleting a `results` row deletes its uses and payload (`ON DELETE CASCADE`); `nerd.store.schema.PAYLOAD_TABLES` lists the payload tables. `staged_exclusions` and `events` are not payload and have no foreign key to `results`.

### Tasks (I, R, S)

A task lives in the file of the person who ran it; the owner's `create` tasks are in the inputs file.

| Table | Key | Holds |
|---|---|---|
| `core_tasks` | `id` | owner, parent_task_id, unit_key, unit_label, unit_index, task_name, scope_kind, scope_id, output_dir, label, backend, cache_key, tool, tool_version, config_hash, started_at, ended_at, state, message |
| `core_task_attempts` | `task_id, try_index` | command, resources_json, exit_code, log_path, stderr_tail |
| `core_scheduler_attempts` | `task_id, try_index` | executor_profile, executor_type, state, scheduler_id, remote_workdir, log_path, exit_code, signal, error, timestamps, job_spec_json, config_path |
| `core_state_transitions` | `task_id, seq` | entity_kind (`task` or `attempt`), try_index, from_state, to_state, message |
| `core_artifacts` | `task_id, kind, key` | path (`key` is `''` when a kind has one artifact) |
| `core_task_scope_members` | `task_id, member_kind, member_id` | member_label, extra_json (`member_id` is the member's ID, or its label when it has none) |
| `core_container_provenance` | `task_id` | OCI reference and digest, SIF path and checksum, runtime, command, host, executor, provenance_json |

## Results: versions, cache hits, uses and picks

`nerd.store.results`:

- `new_result(conn, *, step, subject_kind, subject_id, owner, settings, uses, task_id=None, force=False) -> (result_id, version, cached)`
- `set_status(conn, result_id, status, message=None)`
- `set_pick(conn, result_id, pick, *, by)`
- `get_result(conn, result_id)`
- `list_results(conn, *, step, subject_kind, subject_id, owner, status, pick)`
- `latest(conn, step, subject_kind, subject_id, owner=None, *, statuses=...)`

| Step | Subject kind | Subject ID |
|---|---|---|
| `mut_count` | `sample` or `derived_sample` | `smp_...` |
| `timecourse` | `reaction_group` | `grp_...` |
| `tempgrad` | `series` | a key the tempgrad step builds from the series definition (any non-empty text) |
| `nmr_kinetic_fit` | `nmr_reaction` | `nmr_...` |

- **Lineage** is `(owner, step, subject_kind, subject_id)`.
- **Hashes:** `settings_hash` is SHA-256 of the settings as canonical JSON (sorted keys, no whitespace; NaN and infinity refused). `uses_hash` is SHA-256 of the sorted `(kind, id, role)` triples in the same form, so the order of uses does not matter.
- **Cache hit:** an existing result with the same lineage and both hashes is returned with `cached=True`, whatever its status, except `failed`. Pending and running results count, so a second launch does not duplicate a running one.
- **Failed results** are retried in place: same ID and version, payload cleared, status back to `pending`, the new task_id recorded.
- **New version:** different settings or different uses make version max + 1 within the lineage. `force=True` makes a new version even when nothing changed (for example after a tool upgrade). Earlier versions are never rewritten, because they may already be saved to the lab.
- **Status** is one of `pending`, `running`, `completed`, `completed_with_warnings`, `failed`, `failed_qc`. A new result starts `pending`; the step writes its payload and then calls `set_status`.
- **Picks:** `pick` is `picked`, `rejected` or NULL, set only by the result's owner (`PickError` otherwise). Picks of a sealed saved store cannot change.
- **`latest()`** returns the highest version for one owner, or the newest result by anyone. By default it considers only `completed` and `completed_with_warnings` results.

`result_uses.role` conventions (part of the uses hash):

| Role | Meaning |
|---|---|
| `''` | the subject itself (a mut_count result uses its sample; an nmr_kinetic_fit result its reaction) |
| `counts` | a mut_count result a timecourse result fits |
| `point:<T> C` | a temperature point of a tempgrad series, such as `point:37 C` |
| `background:<T> C` | an untreated control subtracted from an endpoint tempgrad series (A3) |
| `excluded` | a sample left out on purpose (replaces `drop`) |

## Mapping from the 0.2 schema

Every 0.2 column, and where it lives now. A2 owns the input tables, A3 the result tables, and A4 the views. "Dropped" means the value is not stored, either because a new key replaces it or because it can be derived. No scientific value is dropped. `tests/test_store_schema.py` checks that this section names every 0.2 column.

### Registry

| 0.2 column | 0.3 home | Notes |
|---|---|---|
| `meta_constructs.id` | `constructs.id` | `nerd.ids.construct_id(sequence)`. Two 0.2 constructs with the same sequence become one entry. |
| `meta_constructs.family` | `constructs.family` | |
| `meta_constructs.name` | `constructs.name` | |
| `meta_constructs.version` | `constructs.version` | |
| `meta_constructs.sequence` | `constructs.sequence` | stored as entered; the ID uses the normalized form |
| `meta_constructs.disp_name` | `constructs.disp_name` | |
| `meta_nucleotides.id` | dropped | the key is `(construct_id, site)` |
| `meta_nucleotides.construct_id` | `nucleotides.construct_id` | a `con_` ID |
| `meta_nucleotides.site` | `nucleotides.site` | |
| `meta_nucleotides.base` | `nucleotides.base` | |
| `meta_nucleotides.base_region` | `nucleotides.base_region` | |
| `meta_buffers.id` | `buffers.id` | `nerd.ids.named_id("buffer", name)`. Two 0.2 buffers with one name but different pH or composition collide; A2 refuses the second with a `registry_conflict` issue. |
| `meta_buffers.name` | `buffers.name` | |
| `meta_buffers.pH` | `buffers.pH` | |
| `meta_buffers.composition` | `buffers.composition` | free text, kept as entered; A2 also parses it into `buffer_components` when every part reads as `<number> <unit> <name>` |
| `meta_buffers.disp_name` | `buffers.disp_name` | |

New registry tables with no 0.2 source: `buffer_components`, `additives` (0.2 had to encode a ligand as a separate buffer), `probes` (0.2 stored the probe as text on each reaction), `people`.

### Sequencing runs and samples

| 0.2 column | 0.3 home | Notes |
|---|---|---|
| `sequencing_runs.id` | `sequencing_runs.id` | a `seq_` UUIDv7 |
| `sequencing_runs.run_name` | `sequencing_runs.run_name` | |
| `sequencing_runs.date` | `sequencing_runs.date` | |
| `sequencing_runs.sequencer` | `sequencing_runs.sequencer` | |
| `sequencing_runs.run_manager` | `sequencing_runs.run_manager` | |
| `sequencing_samples.id` | `samples.id` | a `smp_` UUIDv7. A sample is one probing reaction and its FASTQ pair, so the 0.2 `sequencing_samples` row and its `probe_reactions` row become one `samples` row. |
| `sequencing_samples.seqrun_id` | `samples.sequencing_run_id` | |
| `sequencing_samples.sample_name` | `samples.sample_name` | |
| `sequencing_samples.fq_source` | `samples.fq_source` | |
| `sequencing_samples.fq_dir` | `samples.fq_dir` | `experiment:` + a path relative to the experiment root for a local source (resolved by the path rule first); as written for a remote one |
| `sequencing_samples.r1_file` | `samples.r1_file` | |
| `sequencing_samples.r2_file` | `samples.r2_file` | |
| `sequencing_samples.to_drop` | dropped | `drop` goes away; a result records the samples it leaves out as `result_uses` rows with role `excluded` (A3) |
| `sequencing_derived_samples.id` | `derived_samples.id` | a `smp_` UUIDv7; a mut_count subject of kind `derived_sample` |
| `sequencing_derived_samples.parent_sample_id` | `derived_samples.parent_sample_id` | |
| `sequencing_derived_samples.child_name` | `derived_samples.child_name` | |
| `sequencing_derived_samples.kind` | `derived_samples.kind` | |
| `sequencing_derived_samples.tool` | `derived_samples.tool` | |
| `sequencing_derived_samples.cmd_template` | `derived_samples.cmd_template` | |
| `sequencing_derived_samples.params_json` | `derived_samples.params_json` | |
| `sequencing_derived_samples.cache_key` | `derived_samples.cache_key` | |
| `sequencing_derived_samples.created_at` | `derived_samples.created_at` | |

### Probing reactions and reaction groups

| 0.2 column | 0.3 home | Notes |
|---|---|---|
| `probe_reaction_groups.rg_id` | `reaction_groups.id` | a `grp_` UUIDv7 |
| `probe_reaction_groups.rg_label` | `reaction_groups.label` | |
| `probe_reactions.id` | `samples.id` | merged with the sample (above). If 0.2 has several reactions for one sample, A2 keeps one `samples` row and one membership per group, and refuses reactions whose conditions differ. |
| `probe_reactions.rg_id` | `reaction_group_members.group_id` | membership is many-to-many |
| `probe_reactions.s_id` | `samples.id` | the same row |
| `probe_reactions.construct_id` | `samples.construct_id` | a `con_` ID |
| `probe_reactions.buffer_id` | `samples.buffer_id` | a `buf_` ID |
| `probe_reactions.temperature` | `samples.temperature_c` | °C |
| `probe_reactions.replicate` | `samples.replicate` | integer; A2 maps letters (a → 1) |
| `probe_reactions.reaction_time` | `samples.reaction_time_s` | s |
| `probe_reactions.probe_concentration` | `samples.probe_concentration_m` | M |
| `probe_reactions.probe` | `samples.probe_id` | a `prb_` ID (`named_id("probe", probe)`) |
| `probe_reactions.rt_protocol` | `samples.rt_protocol` | |
| `probe_reactions.done_by` | `samples.done_by` | kept as written; A2 adds a `people` row when it names a person |
| `probe_reactions.treated` | `samples.treated` | |
| `probe_tempgrad_groups.id` | dropped | 0.2 never wrote this table |
| `probe_tempgrad_groups.tg_id` | `results.subject_id` | a temperature series is the subject of a tempgrad result (`subject_kind = 'series'`); there is no series table |
| `probe_tempgrad_groups.rg_id` | `result_uses.used_id` | the series' points are the results the tempgrad result uses, role `point:<T> C` |
| `probe_tempgrad_groups.buffer_id` | `reaction_groups.buffer_id` | a copy of the groups' fixed conditions; read them from the groups the series uses |
| `probe_tempgrad_groups.construct_id` | `reaction_groups.construct_id` | as above |
| `probe_tempgrad_groups.rt_protocol` | `reaction_groups.rt_protocol` | as above |
| `probe_tempgrad_groups.probe` | `reaction_groups.probe_id` | as above |
| `probe_tempgrad_groups.probe_concentration` | `reaction_groups.probe_concentration_m` | as above |
| `probe_tempgrad_groups.temperature` | `reaction_groups.temperature_c` | as above |
| `probe_tempgrad_groups.replicate` | `samples.replicate` | as above, from the member samples |

New input tables with no 0.2 source: `sample_additives`, `nmr_reaction_additives`, and `reaction_groups.varies` with the fixed-condition columns (0.2 treated every group as a time course).

### mut_count (was probe_fmod_*)

| 0.2 column | 0.3 home | Notes |
|---|---|---|
| `probe_fmod_runs.id` | `results.id` | one mut_count result per sample, `step = 'mut_count'` |
| `probe_fmod_runs.s_id` | `results.subject_id` | `subject_kind = 'sample'` (or `derived_sample`), plus a `result_uses` row for the sample |
| `probe_fmod_runs.software_name` | `mut_count_details.software_name` | |
| `probe_fmod_runs.software_version` | `mut_count_details.software_version` | |
| `probe_fmod_runs.run_args` | `mut_count_details.run_args` | |
| `probe_fmod_runs.run_datetime` | `mut_count_details.run_datetime` | |
| `probe_fmod_runs.output_dir` | `mut_count_details.output_dir` | |
| `probe_fmod_values.id` | dropped | the key is `(result_id, valtype, site)` |
| `probe_fmod_values.nt_id` | `mut_count_values.site` | the construct is the sample's |
| `probe_fmod_values.fmod_run_id` | `mut_count_values.result_id` | |
| `probe_fmod_values.rxn_id` | dropped | the reaction is the sample, the result's subject |
| `probe_fmod_values.valtype` | `mut_count_values.valtype` | |
| `probe_fmod_values.fmod_val` | `mut_count_values.fmod` | dimensionless |
| `probe_fmod_values.read_depth` | `mut_count_values.read_depth` | |
| `probe_fmod_values.outlier` | `mut_count_values.outlier` | |

### timecourse (was probe_tc_*)

| 0.2 column | 0.3 home | Notes |
|---|---|---|
| `probe_tc_fit_runs.id` | `timecourse_fits.result_id` | with `fit_index`, the fit's key within its result |
| `probe_tc_fit_runs.fit_kind` | `timecourse_fits.fit_kind` | round names unchanged |
| `probe_tc_fit_runs.task_id` | `results.task_id` | one task per result, not per fit |
| `probe_tc_fit_runs.fmod_run_id` | `result_uses.used_id` | the mut_count results fitted, role `counts`; 0.2 never set this column |
| `probe_tc_fit_runs.rg_id` | `results.subject_id` | `subject_kind = 'reaction_group'` |
| `probe_tc_fit_runs.nt_id` | `timecourse_fits.site` | NULL for a group-level fit, as before |
| `probe_tc_fit_runs.valtype` | `timecourse_fits.valtype` | |
| `probe_tc_fit_runs.model` | `timecourse_fits.model` | |
| `probe_tc_fit_runs.created_at` | `timecourse_fits.created_at` | |
| `probe_tc_fit_runs.is_best` | `timecourse_fits.is_best` | set by the timecourse step when it records a result (A3): per site and valtype, the most advanced round with a finite kobs (constrained > global > free, as `nerd.db.best_fit` ranks them), ties going to the later fit. Across results, the default is the most recent result (`latest()`), which replaces the "newest task" part of the 0.2 rule. |
| `probe_tc_fit_params.id` | dropped | the key is `(result_id, fit_index, param_name)` |
| `probe_tc_fit_params.fit_run_id` | `timecourse_params.fit_index` | with `result_id` |
| `probe_tc_fit_params.param_name` | `timecourse_params.param_name` | dictionary domain `probe_tc` is now `timecourse` |
| `probe_tc_fit_params.param_numeric` | `timecourse_params.param_numeric` | |
| `probe_tc_fit_params.param_text` | `timecourse_params.param_text` | |
| `probe_tc_fit_params.units` | `timecourse_params.units` | |
| `probe_tc_fit_params.created_at` | dropped | the fit row has `created_at` |

### tempgrad

| 0.2 column | 0.3 home | Notes |
|---|---|---|
| `tempgrad_fit_runs.id` | `tempgrad_fits.result_id` | with `fit_index`; one tempgrad result per temperature series, one fit per series label (and site) inside it |
| `tempgrad_fit_runs.fit_kind` | `tempgrad_fits.fit_kind` | `arrhenius` or `two_state_melt`; new in A3, `data` rows hold the assembled points (`meta:points`) whether or not a fit ran |
| `tempgrad_fit_runs.task_id` | `results.task_id` | |
| `tempgrad_fit_runs.scope_kind` | `results.subject_kind` | `series` |
| `tempgrad_fit_runs.scope_id` | `results.subject_id` | the series key |
| `tempgrad_fit_runs.data_source` | `tempgrad_fits.data_source` | the view: `timecourse_kobs`, `endpoint_reactivity`, `endpoint_rate` or `nmr_k` (A3) |
| `tempgrad_fit_runs.target_label` | `tempgrad_fits.target_label` | `<view>\|<valtype>\|site<N>`, or `nmr_k\|<species>` (A3) |
| `tempgrad_fit_runs.rg_id` | `result_uses.used_id` | the timecourse, mut_count or nmr_kinetic_fit results used, role `point:<T> C` (endpoint controls `background:<T> C`) |
| `tempgrad_fit_runs.tg_id` | `results.subject_id` | |
| `tempgrad_fit_runs.nt_id` | `tempgrad_fits.site` | NULL for series without a site (NMR, config series) |
| `tempgrad_fit_runs.created_at` | `tempgrad_fits.created_at` | |
| `tempgrad_fit_params.id` | dropped | the key is `(result_id, fit_index, param_name)` |
| `tempgrad_fit_params.fit_run_id` | `tempgrad_params.fit_index` | with `result_id` |
| `tempgrad_fit_params.param_name` | `tempgrad_params.param_name` | `meta:` and `request:` rows continue as before |
| `tempgrad_fit_params.param_numeric` | `tempgrad_params.param_numeric` | |
| `tempgrad_fit_params.param_text` | `tempgrad_params.param_text` | |
| `tempgrad_fit_params.units` | `tempgrad_params.units` | |
| `tempgrad_fit_params.created_at` | dropped | the fit row has `created_at` |

The 0.2 view grouped tempgrad fits by `fit_name` (`request:fit_name`). In 0.3 `fit_name` is a setting, so a new name gives a new version within the same lineage, not a parallel lineage.

### NMR

| 0.2 column | 0.3 home | Notes |
|---|---|---|
| `nmr_reactions.id` | `nmr_reactions.id` | an `nmr_` UUIDv7 |
| `nmr_reactions.reaction_type` | `nmr_reactions.reaction_type` | |
| `nmr_reactions.temperature` | `nmr_reactions.temperature_c` | °C |
| `nmr_reactions.replicate` | `nmr_reactions.replicate` | |
| `nmr_reactions.num_scans` | `nmr_reactions.num_scans` | |
| `nmr_reactions.time_per_read` | `nmr_reactions.time_per_read_min` | min, as the 0.2 spec documents |
| `nmr_reactions.total_kinetic_reads` | `nmr_reactions.total_kinetic_reads` | |
| `nmr_reactions.total_kinetic_time` | `nmr_reactions.total_kinetic_time_s` | s |
| `nmr_reactions.probe` | `nmr_reactions.probe_id` | a `prb_` ID |
| `nmr_reactions.probe_conc` | `nmr_reactions.probe_concentration_m` | M |
| `nmr_reactions.probe_solvent` | `nmr_reactions.probe_solvent` | |
| `nmr_reactions.substrate` | `nmr_reactions.substrate` | |
| `nmr_reactions.substrate_conc` | `nmr_reactions.substrate_concentration_m` | M |
| `nmr_reactions.buffer_id` | `nmr_reactions.buffer_id` | a `buf_` ID |
| `nmr_reactions.nmr_machine` | `nmr_reactions.nmr_machine` | |
| `nmr_reactions.kinetic_data_dir` | `nmr_reactions.kinetic_data_dir` | still unique |
| `nmr_reactions.mnova_analysis_dir` | `nmr_reactions.mnova_analysis_dir` | |
| `nmr_reactions.raw_fid_dir` | `nmr_reactions.raw_fid_dir` | |
| `nmr_trace_files.id` | dropped | the key is `(nmr_reaction_id, role)` |
| `nmr_trace_files.nmr_reaction_id` | `nmr_trace_files.nmr_reaction_id` | |
| `nmr_trace_files.role` | `nmr_trace_files.role` | |
| `nmr_trace_files.path` | `nmr_trace_files.path` | |
| `nmr_trace_files.species` | `nmr_trace_files.species` | |
| `nmr_trace_files.checksum` | `nmr_trace_files.checksum` | |
| `nmr_trace_files.task_id` | `nmr_trace_files.task_id` | a `tsk_` ID, not a foreign key |
| `nmr_trace_files.created_at` | `nmr_trace_files.created_at` | |
| `nmr_fit_runs.id` | `nmr_fits.result_id` | with `fit_index`; one nmr_kinetic_fit result per reaction, one fit per plugin and species inside it |
| `nmr_fit_runs.task_id` | `results.task_id` | |
| `nmr_fit_runs.nmr_reaction_id` | `results.subject_id` | `subject_kind = 'nmr_reaction'`, plus a `result_uses` row |
| `nmr_fit_runs.plugin` | `nmr_fits.plugin` | |
| `nmr_fit_runs.model` | `nmr_fits.model` | |
| `nmr_fit_runs.species` | `nmr_fits.species` | |
| `nmr_fit_runs.params_json` | `nmr_fits.params_json` | the result's settings are also in `results.settings_json` |
| `nmr_fit_runs.status` | `nmr_fits.status` | per fit; the result's own status is `results.status` |
| `nmr_fit_runs.message` | `nmr_fits.message` | |
| `nmr_fit_runs.started_at` | `nmr_fits.started_at` | |
| `nmr_fit_runs.finished_at` | `nmr_fits.finished_at` | |
| `nmr_fit_params.id` | dropped | the key is `(result_id, fit_index, param_name)` |
| `nmr_fit_params.fit_run_id` | `nmr_params.fit_index` | with `result_id` |
| `nmr_fit_params.param_name` | `nmr_params.param_name` | |
| `nmr_fit_params.param_numeric` | `nmr_params.param_numeric` | |
| `nmr_fit_params.param_text` | `nmr_params.param_text` | |
| `nmr_fit_params.units` | `nmr_params.units` | |
| `nmr_fit_params.created_at` | dropped | the fit row has `created_at` |

### Tasks

| 0.2 column | 0.3 home | Notes |
|---|---|---|
| `core_tasks.id` | `core_tasks.id` | a `tsk_` UUIDv7. New column `owner` (a `people.id`). |
| `core_tasks.parent_task_id` | `core_tasks.parent_task_id` | |
| `core_tasks.unit_key` | `core_tasks.unit_key` | |
| `core_tasks.unit_label` | `core_tasks.unit_label` | |
| `core_tasks.unit_index` | `core_tasks.unit_index` | |
| `core_tasks.task_name` | `core_tasks.task_name` | |
| `core_tasks.scope_kind` | `core_tasks.scope_kind` | |
| `core_tasks.scope_id` | `core_tasks.scope_id` | TEXT: an ID or a label |
| `core_tasks.output_dir` | `core_tasks.output_dir` | |
| `core_tasks.label` | `core_tasks.label` | |
| `core_tasks.backend` | `core_tasks.backend` | |
| `core_tasks.cache_key` | `core_tasks.cache_key` | result-level caching is `results.settings_hash` and `uses_hash` |
| `core_tasks.tool` | `core_tasks.tool` | |
| `core_tasks.tool_version` | `core_tasks.tool_version` | |
| `core_tasks.config_hash` | `core_tasks.config_hash` | |
| `core_tasks.started_at` | `core_tasks.started_at` | |
| `core_tasks.ended_at` | `core_tasks.ended_at` | |
| `core_tasks.state` | `core_tasks.state` | |
| `core_tasks.message` | `core_tasks.message` | |
| `core_task_attempts.id` | dropped | the key is `(task_id, try_index)` |
| `core_task_attempts.task_id` | `core_task_attempts.task_id` | |
| `core_task_attempts.try_index` | `core_task_attempts.try_index` | |
| `core_task_attempts.command` | `core_task_attempts.command` | |
| `core_task_attempts.resources_json` | `core_task_attempts.resources_json` | |
| `core_task_attempts.exit_code` | `core_task_attempts.exit_code` | |
| `core_task_attempts.log_path` | `core_task_attempts.log_path` | |
| `core_task_attempts.stderr_tail` | `core_task_attempts.stderr_tail` | |
| `core_task_attempts.created_at` | `core_task_attempts.created_at` | |
| `core_scheduler_attempts.id` | dropped | the scheduler addresses an attempt by `(task_id, try_index)` |
| `core_scheduler_attempts.attempt_id` | `core_scheduler_attempts.try_index` | with `task_id`; one scheduler row per attempt, as before |
| `core_scheduler_attempts.executor_profile` | `core_scheduler_attempts.executor_profile` | |
| `core_scheduler_attempts.executor_type` | `core_scheduler_attempts.executor_type` | |
| `core_scheduler_attempts.state` | `core_scheduler_attempts.state` | |
| `core_scheduler_attempts.scheduler_id` | `core_scheduler_attempts.scheduler_id` | |
| `core_scheduler_attempts.remote_workdir` | `core_scheduler_attempts.remote_workdir` | |
| `core_scheduler_attempts.log_path` | `core_scheduler_attempts.log_path` | |
| `core_scheduler_attempts.exit_code` | `core_scheduler_attempts.exit_code` | |
| `core_scheduler_attempts.signal` | `core_scheduler_attempts.signal` | |
| `core_scheduler_attempts.error` | `core_scheduler_attempts.error` | |
| `core_scheduler_attempts.submitted_at` | `core_scheduler_attempts.submitted_at` | |
| `core_scheduler_attempts.started_at` | `core_scheduler_attempts.started_at` | |
| `core_scheduler_attempts.finished_at` | `core_scheduler_attempts.finished_at` | |
| `core_scheduler_attempts.collected_at` | `core_scheduler_attempts.collected_at` | |
| `core_scheduler_attempts.job_spec_json` | `core_scheduler_attempts.job_spec_json` | |
| `core_scheduler_attempts.config_path` | `core_scheduler_attempts.config_path` | |
| `core_scheduler_attempts.created_at` | `core_scheduler_attempts.created_at` | |
| `core_scheduler_attempts.updated_at` | `core_scheduler_attempts.updated_at` | |
| `core_state_transitions.id` | `core_state_transitions.seq` | with `task_id`; `seq` counts 1, 2, ... within the task (`MAX(seq) + 1`) |
| `core_state_transitions.entity_kind` | `core_state_transitions.entity_kind` | `task` or `attempt` |
| `core_state_transitions.entity_id` | `core_state_transitions.task_id` | plus `try_index` for an attempt (0.2 used the scheduler attempt's integer id) |
| `core_state_transitions.from_state` | `core_state_transitions.from_state` | |
| `core_state_transitions.to_state` | `core_state_transitions.to_state` | |
| `core_state_transitions.message` | `core_state_transitions.message` | |
| `core_state_transitions.created_at` | `core_state_transitions.created_at` | |
| `core_artifacts.id` | dropped | the key is `(task_id, kind, key)` |
| `core_artifacts.task_id` | `core_artifacts.task_id` | |
| `core_artifacts.kind` | `core_artifacts.kind` | |
| `core_artifacts.key` | `core_artifacts.key` | `''` instead of NULL, because it is part of the key |
| `core_artifacts.path` | `core_artifacts.path` | |
| `core_artifacts.created_at` | `core_artifacts.created_at` | |
| `core_task_scope_members.id` | dropped | the key is `(task_id, member_kind, member_id)` |
| `core_task_scope_members.task_id` | `core_task_scope_members.task_id` | |
| `core_task_scope_members.member_kind` | `core_task_scope_members.member_kind` | |
| `core_task_scope_members.member_id` | `core_task_scope_members.member_id` | TEXT: the member's ID, or its label when it has none |
| `core_task_scope_members.member_label` | `core_task_scope_members.member_label` | |
| `core_task_scope_members.extra_json` | `core_task_scope_members.extra_json` | |
| `core_container_provenance.id` | dropped | `task_id` is the key |
| `core_container_provenance.task_id` | `core_container_provenance.task_id` | |
| `core_container_provenance.oci_reference` | `core_container_provenance.oci_reference` | |
| `core_container_provenance.oci_digest` | `core_container_provenance.oci_digest` | |
| `core_container_provenance.sif_path` | `core_container_provenance.sif_path` | |
| `core_container_provenance.sif_checksum` | `core_container_provenance.sif_checksum` | |
| `core_container_provenance.runtime` | `core_container_provenance.runtime` | |
| `core_container_provenance.runtime_version` | `core_container_provenance.runtime_version` | |
| `core_container_provenance.tool_version` | `core_container_provenance.tool_version` | |
| `core_container_provenance.command` | `core_container_provenance.command` | |
| `core_container_provenance.execution_host` | `core_container_provenance.execution_host` | |
| `core_container_provenance.executor_profile` | `core_container_provenance.executor_profile` | |
| `core_container_provenance.executor_type` | `core_container_provenance.executor_type` | |
| `core_container_provenance.recorded_at` | `core_container_provenance.recorded_at` | |
| `core_container_provenance.provenance_json` | `core_container_provenance.provenance_json` | |

### Metadata and dictionaries

| 0.2 column | 0.3 home | Notes |
|---|---|---|
| `nerd_meta.key` | `nerd_meta.key` | keys change (below) |
| `nerd_meta.value` | `nerd_meta.value` | |
| `nerd_meta.updated_at` | `nerd_meta.updated_at` | |
| `meta_dictionary.table_name` | `meta_dictionary.table_name` | rows rewritten from `nerd/store/dictionary.py` |
| `meta_dictionary.column_name` | `meta_dictionary.column_name` | |
| `meta_dictionary.meaning` | `meta_dictionary.meaning` | |
| `meta_dictionary.units` | `meta_dictionary.units` | |
| `meta_dictionary.allowed_values` | `meta_dictionary.allowed_values` | |
| `meta_param_dictionary.domain` | `meta_param_dictionary.domain` | `probe_tc` is now `timecourse` |
| `meta_param_dictionary.param_name` | `meta_param_dictionary.param_name` | |
| `meta_param_dictionary.meaning` | `meta_param_dictionary.meaning` | |
| `meta_param_dictionary.units` | `meta_param_dictionary.units` | |
| `meta_param_dictionary.log_base` | `meta_param_dictionary.log_base` | |

`nerd_meta` keys:

| 0.2 key | 0.3 |
|---|---|
| `schema_version` | `schema_version`, restarting at 1 for the new layout |
| `nerd_version` | `nerd_version` |
| `db_uuid` | dropped; a store is identified by `experiment_id`, `role` and `owner` (and a saved store by its result ID) |
| `created_at` | `created_at` |
| `project_id`, `project_name` | `experiment_id`; the experiment's name lives in `.nerd/experiment.toml` |
| `owner` | `owner`, now a `people.id` |
| `derived_fingerprint` | `derived_fingerprint` (dictionaries and role guards) |
| none | `role`; for saved stores `sealed` and `sealed_at` |

### Views and triggers (A4)

The 0.2 views are rebuilt by A4 as `UNION ALL` across the attached stores, each row carrying `owner`, `version` and `result_id`. They are TEMP views on a reader's connection, never stored in a file (see "A4a: reading across files"):

| 0.2 view | 0.3 view | Built from |
|---|---|---|
| `v_probe_site_rates` | `v_timecourse_rates` (old name kept) | `results` (timecourse), `timecourse_fits`, `timecourse_params`, `reaction_groups`, `nucleotides`, `constructs`, `buffers`, `probes` |
| `v_probe_modrates` | `v_mut_count` (old name kept) | `results` (mut_count), `mut_count_values`, `mut_count_details`, `samples`, `reaction_group_members`, `reaction_groups`, `nucleotides` |
| `v_nmr_rates` | `v_nmr_rates` | `results` (nmr_kinetic_fit), `nmr_fits`, `nmr_params`, `nmr_reactions`, `buffers`, `probes` |
| `v_tempgrad_fits` | `v_tempgrad_fits`, `v_tempgrad_points` | `results` (tempgrad), `tempgrad_fits`, `tempgrad_params` |

The 0.2 best-fit triggers (`trg_probe_tc_best_*`) go with `is_best`. The only triggers in a store are the role guards (`nerd_guard_*`) and the seal (`nerd_seal_*`).

## Decisions made in A1

1. **Owners are people IDs.** Every `owner` column and `nerd_meta.owner` holds `ppl_<netid>`, as in the design fixtures. The API accepts a NetID (`ekc`) or an ID (`ppl_ekc`) and normalizes it (`nerd.store.schema.person_id`).
2. **Enumerations that may grow are checked in Python, not by SQL `CHECK`.** These are step, subject kind, used kind, result status and `varies`. Adding a value then needs no table rebuild in every person's file. They are listed in `meta_dictionary.allowed_values`. SQL `CHECK` is used only where the values are fixed: ID prefixes, `pick`, `version >= 1`, the 0/1 flags, `additives.kind` and `core_state_transitions.entity_kind`.
3. **Cross-file references are not foreign keys** (listed under IDs). `results.task_id` is not one either, so a saved file may omit the task. References within a file are foreign keys, and `seal()` runs `PRAGMA foreign_key_check` first, so a sealed file never lacks a row it refers to.
4. **A sample merges `sequencing_samples` and `probe_reactions`.** Group membership is many-to-many (`reaction_group_members`), so a shared control can sit in several groups.
5. **Reaction groups store their fixed conditions as nullable columns** next to `varies`. Additive concentrations stay on the samples, which are the source of truth.
6. **Derived samples keep their own table** with `smp_` IDs. A mut_count result on one has `subject_kind = 'derived_sample'`.
7. **A temperature series has no table.** A tempgrad result's subject is `('series', <key>)`, and its points are its uses. A3 chooses how the key is built; the fixtures use `construct|buffer|probe|range`, for example `4U_wt|pH6.5_A|dms|10-80C`. `probe_tempgrad_groups`, which 0.2 never wrote, is dropped. *Settled in A3:* see "The series key" below.
8. **Payload rows are keyed `(result_id, fit_index)`.** One result holds many fits: rounds × sites for timecourse, series for tempgrad, plugin × species for NMR. This mirrors the 0.2 fit-run plus tall-params layout, so A3's port is mechanical.
9. **`is_best` is dropped.** The within-result round choice moves into the views (A4); across results the default is the most recent. *Revised in A3:* the timecourse step stores the round choice in `timecourse_fits.is_best` when it records a result, so a saved result keeps the choice it was made with (see "Decisions made in A3").
10. **Failed results are retried in place, and `force=True` versions an unchanged re-run.** Every other status, including pending and running, is a cache hit.
11. **`latest()` defaults to usable results** (`completed`, `completed_with_warnings`). Ties on `created_at` (same millisecond) fall back to insertion order within the file, because UUIDv7s are random within a millisecond.
12. **Units are in the NMR column names:** `time_per_read_min`, `total_kinetic_time_s`, `substrate_concentration_m`. The units come from the 0.2 spec reference (`docs/reference/nmr_create.md`) and the demo (60 reads × 10 min = 36000 s).
13. **`application_id` marks a store.** Files without it are never opened for writing, and 0.2 detection uses `immutable=1`.
14. **Columns added beyond the brief:** `results.message` (why a result failed), `results.picked_at`, `core_tasks.owner` (tasks keep their owner when files are read together) and `created_at` on input rows. `created_at` is dropped from the tall params rows (the fit row has it).
15. **The dictionaries are ported, not imported.** `nerd/store/dictionary.py` is standalone, and its param dictionary renames the domain `probe_tc` to `timecourse`. A test pins it to `nerd/db/dictionary.py` until the cutover deletes the old one.
16. **Timestamps** are ISO 8601 UTC with milliseconds and `Z` (`2026-12-05T10:00:00.123Z`), from SQL defaults or `nerd.store.schema.utc_now()`.
17. **Write opens check ownership.** Only the recorded owner may open a store for writing; anyone may read it.
18. **The lease identity is host plus pid.** A dead pid on the same host is taken over at once. Defaults are 300 s to stale and a 30 s heartbeat.

## Decisions made in A3

A3 adds `nerd/steps/`: one module per step (`mut_count`, `timecourse`, `tempgrad`, `nmr_kinetic_fit`), shared selection and recording code (`common`), and how a step opens an experiment's stores (`stores`). The old pipeline is unchanged.

1. **Schema change: `timecourse_fits.is_best`** (`INTEGER NOT NULL DEFAULT 0`, 0 or 1). It is the only schema change in A3. The timecourse step sets it when it records a result: per site and valtype, among the per-site fits with a finite `kobs`, the most advanced round (constrained > global or global_profiled > free), ties going to the later fit. Group-level rows are always 0. Storing it keeps the round a result was made with, also in a saved file, instead of leaving each reader to recompute it (this revises A1 decision 9). Across results the default is the most recent result.
2. **Every round gets a group-level row.** As in 0.2's `update_probe_tc_best`, a round without global parameters or QC metrics gets a group-level row holding its `status` and `note`, so a reader can say why a site's best fit stopped before the constrained round.
3. **The series key.** `results.subject_id` of a tempgrad result is built by `nerd.steps.tempgrad.series_key`: fields joined by `|` (a `|` inside a value becomes `/`), numbers with up to 6 significant digits.

   ```
   timecourse|<construct>|<buffer id>|<probe id>@<conc>M|<rt protocol>|<additives>|rep<r>[+<r>...]|<T1>,<T2>,...C
   endpoint|<construct>|<buffer id>|<probe id>@<conc>M|<rt protocol>|<additives>|t<time>s|rep...|<temps>C
   nmr|<reaction type>|<substrate>@<conc>M|<buffer id>|<probe id>@<conc>M|<additives>|rep...|<temps>C
   ```

   The construct is `<display name>=<construct id>` (readable, and unique), additives are `<additive id>@<conc><unit>` joined by `+` (`-` for none), and the temperatures are the distinct temperatures in ascending order. For example `timecourse|4U_wt=con_0123456789abcdef|buf_schwalbe-bistris|prb_dms@0.0158527M|MRT|-|rep1|25,37,45C`. The same conditions over another set of temperatures are another series. Every point must share the conditions, or select stops naming the field that differs. The fits (mode, view, engine) are settings, not part of the key, so refitting a series is a new version of the same series.
4. **Three tempgrad sources.** `timecourse`: one timecourse result per time-axis group, each site's `is_best` kobs (or one named round). `endpoint`: the mut_count results of one temperature-axis group, stored as two views, reactivity f and rate `-ln(1 - f) / t` at the group's time; the untreated control at the same temperature (else the group's only control temperature) is subtracted from f first, and controls at other temperatures only are an error. `nmr`: one nmr_kinetic_fit result per reaction. Each point defaults to the most recent completed result from anyone and can be overridden by result ID.
5. **Assembled data is always stored; fits run only when asked.** Each view and site gets a `tempgrad_fits` row with `fit_kind = 'data'` and its points (values and the results they came from) in `meta:points`. A fit is listed explicitly (`mode`, `view`, `engine`, `engine_options`, `model`); endpoint series may have none, timecourse and NMR series need one, as 0.2 needed a mode. Points whose value is not finite and positive are stored but not fitted, and a site with fewer than `min_points` usable temperatures is dropped from the fit (`series_dropped` QC).
6. **Engine contracts.** Arrhenius gets y = k with `weights` = sigma of ln k (`log_kobs_err`, or `k_error / k` for NMR) only when every point has one; otherwise it runs unweighted, so points are never dropped silently. The two-state melt gets y = ln(value), with sigma in `metadata.log_kobs_err`.
7. **Exclusion replaces `drop`.** A timecourse or endpoint tempgrad result lists each sample it leaves out as a use with role `excluded`, so excluding a sample is a new version, not a flag on the sample.
8. **Writers hold the lease only around a write transaction** (`nerd.steps.stores.ResultsWriter.write`). Selecting and running engines take no lease, so a detached worker and the CLI on one computer conflict only for the length of one transaction.
9. **Reading everyone's results.** `ResultsFiles` lists `.nerd/results/*.sqlite` again on each lookup and reads only files named after their owner (`<netid>.sqlite`); Dropbox conflicted copies are skipped with a warning. Across files "most recent" is by `created_at`, ties going to the larger result ID.
10. **Claims.** `nerd.steps.common.claim` writes pending headers before the engine runs, so a second launch is a cache hit; `record` with the same `task_id` fills the claimed result instead of versioning it.
11. **Settings.** mut_count stores the plugin, version and options with defaults filled in, without `n_proc` (it does not change the counts). Engine options are stored as given, without null values.

## Schema changes in A2

Both touch only the registry and input tables of the inputs role, and the schema version stays 1: no inputs file has been written by a release yet.

1. **`constructs.family` and `constructs.version` are nullable** (were `NOT NULL`). A lab entry made with `nerd lab add construct` has a name, display name and sequence only, and the experiment copy must not invent the other two. The dictionary says NULL means the registry entry gives none.
2. **`samples` is unique on `(sequencing_run_id, sample_name)`** (was `(sequencing_run_id, sample_name, fq_source, fq_dir)`). A sample is identified by its sequencing run and name, so the same name with a moved FASTQ folder is the same sample with a changed value, which `create_inputs` reports, not a second sample.

`nerd/store/dictionary.py` was updated to match, and its meanings for `reaction_groups.construct_id`, `buffer_id`, `probe_id` and `rt_protocol` now say what A2 enforces: construct, buffer and RT protocol never vary within a group, and `probe_id` is the treated members' probe.

## Decisions made in A2

1. **`create_inputs` validates everything, then writes in one transaction.** It reads every row, checks local FASTQs, nt_info and NMR trace files, resolves references and checks groups before it opens the store for writing. It then takes the writer lease, plans again inside `BEGIN IMMEDIATE` and writes everything, or nothing if any check fails. A dry run stops after the first plan. A re-import that changes nothing does not open the store for writing at all.
2. **Issues, not exceptions.** Every problem is an `Issue` (severity, code, message, hint, section, rows, file, field, value, kind, name, fix). Issues about the same thing are merged, for example one `not_in_registry` per missing construct listing every row that uses it. Only a wrong owner (`RoleError`), a held lease, or a `lab` argument that is not a lab raises.
3. **References resolve by ID, name or disp_name** (case-insensitive, then the slug of the name) against the import's own definitions, the experiment's copies and the joined lab. An unknown name is `not_in_registry` with `fix = {"action": "add_to_registry", "kind": ..., "name": ...}`. A name two entries share is `ambiguous_reference`.
4. **Definitions in an import go to the lab.** Constructs, buffers, additives and probes defined in a create YAML are added through `nerd.settings.registry.add_entry`, after every check passes and before the store transaction. With no lab joined they stay in the experiment with a `no_lab` warning, and a later import with a lab joined adds them. A definition that differs from the lab entry is a `registry_conflict`. One that only adds descriptive fields the lab entry lacks (a construct's family or version, a buffer's display name or composition, an additive's default unit, a probe's display name or solvent) warns `registry_incomplete`, and the experiment keeps the fuller copy.
5. **Lab entries carry what the store needs.** A construct defined with `nt_info` is written to the lab with compact `sites` (`-19..-1,1..36,61..85`) and `regions` strings when its numbering is not the default from the sequence's case. A lab construct whose numbering cannot be worked out (IUPAC codes, more than three case runs) cannot be copied. Buffers are written with structured `components` and the free-text `composition`. Additives may carry `default_unit`, which fills a bare number in an `additives` cell.
6. **A sample is its sequencing run plus its name.** Importing the same rows again is a no-op. A changed value on an existing sample is a `sample_changed` issue, never an overwrite, because results may already use it. A sample may join a further group; leaving one is refused. Two rows for one sample are one sample when they agree (old sheets list a shared control once per group) and `duplicate_sample` when they do not. Sequencing runs (by run name), groups (by label) and NMR reactions (by `kinetic_data_dir`) follow the same rule.
7. **`varies` is declared or inferred.** A group's `varies` comes from `reaction_groups:` entries or the samples' `varies` column. Without one it is inferred as the single condition that differs among the treated members. Zero or several is `varies_needed`. A declared condition that does not differ only warns (`varies_constant`). Untreated controls may differ from the treated members in probe, probe concentration and the varied condition. Construct, buffer and RT protocol never vary. A group whose member row has an error of its own is checked once that row is fixed, so one bad cell is reported once.
8. **Additives are compared in mol/L and stored as written.** `sample_additives` and `nmr_reaction_additives` keep the concentration and unit as typed (`50`, `uM`). An additive a sample does not list counts as 0, so `ZTP:0mM` and no ZTP are the same condition. Units are M, mM, uM (also µM) and nM.
9. **Paths are stored relative to the experiment root.** A local `fq_dir`, `kinetic_data_dir`, `mnova_analysis_dir`, `raw_fid_dir` and trace file path resolve against the file they are written in (the path rule). Files are checked there, and the path is then stored as `os.path.relpath(resolved, project_root)` with the prefix `experiment:` (see "Local paths are relative to the experiment root" above). `create_inputs(project_root=...)` defaults to the folder holding the store's `.nerd/`. Sample and reaction identity compare the stored form, so a labmate importing the same config from their copy of the folder changes nothing. When the data is on another drive or volume than the experiment (a different `st_dev`, or a Windows drive `relpath` cannot cross), the path is stored absolute with a `path_not_portable` warning naming it. Trace files are stored with a `sha256:` checksum. A trace that changed since import warns `trace_changed`; a new trace role is added to an existing reaction.
10. **People rows.** The store gets a `people` row (`ppl_<netid>`) for the owner, for every `added_by` of a registry copy, and for every `done_by` that resolves to a NetID. A `done_by` resolves when it is a `ppl_` ID, or matches, case-insensitively, the NetID or name of the owner, a lab registry person or a person the experiment already has. A name two people share resolves to nobody. The name comes from the lab registry, else (for the owner) from the user config, else stays NULL. `samples.done_by` is kept as written, so readers join on `people.id = done_by OR people.netid = lower(done_by) OR lower(people.name) = lower(done_by)`. A people row is never changed once written.
11. **Replicates are integers.** A letter maps a → 1, b → 2; reaction times stay floats.
12. **Not in A2:** `derived_samples` (refused with `not_supported`; `nerd run create` still imports them) and a `core_tasks` row for the import. The CLI, wizard and web UI present `InputsReport`; `nerd run create` and `nerd run nmr_create` are unchanged.

## A4a: reading across files

A4a adds `nerd/read/`, the read side of an experiment: one read-only connection over every store, the views, the default selection, the status matrix, the exports, the reference check, and the schema and summary data. It is a package of its own, beside `nerd/store/` (one file at a time) and `nerd/steps/` (writing results), because it is the only code that reads many files at once. The CLI, web UI and `nerd query` are unchanged; A4c switches them to it. **No schema change:** no table, column, index or trigger changed, and the schema version stays 1.

### Opening an experiment

`nerd.read.open_project_reader(project_root, *, owners=None, attach_limit=None, merge_dir=None)` returns a `ProjectReader`, a `sqlite3.Connection` (rows are `sqlite3.Row`) over `.nerd/inputs.sqlite` and every results file. `owners` (NetIDs or people IDs) reads only those people's results.

- **Which files.** A results file is read when it is a results store of the experiment named after its owner (A3's rule). Other `*.sqlite` files in `.nerd/results/` (sync conflict copies, stray copies, another experiment's files) are skipped and listed in `reader.skipped` with the reason. `nerd.read.files` repeats the rule instead of importing `nerd.steps`, which loads the fitting engines (over a second); a test pins the two to the same answer.
- **Attached.** The connection's main database is in memory, and each store is attached with `mode=ro` as `inputs`, `results_<netid>` or (saved stores) `saved_<n>`. This is used when the files fit the connection's ATTACH limit (`SQLITE_LIMIT_ATTACHED`, read at run time; 10 unless SQLite was built otherwise).
- **Merged.** With more files than that, every store's rows are copied into one temporary database: in memory, or a file in `merge_dir` that is deleted on close. Registry, input and task rows keep the first copy by primary key, with the inputs store first. Results rows are all copied, and a result ID in two results files is an error naming the file. Stores are copied by attaching one at a time, or through their own connection when the limit is 0. `attach_limit=` lowers the limit; the tests force the merged path with 2 and 0 and compare every public view with the attached path.
- **Read-only.** Stores are opened `mode=ro`, so a reader takes no lock that writes a journal. The views are built first, then `PRAGMA query_only = ON` refuses every write, TEMP ones included. The tests compare each file's size, mtime and bytes before and after, and look for `-journal` and `-wal` files.
- **Saved stores (A6).** Describe each with `nerd.read.files.store_file(path, "saved")` and pass them with the experiment's files to `nerd.read.open_reader(files, ...)`. A saved store is an inputs source (after the inputs store) and a results source whose rows have `source = 'saved'`. When a result is in both a results file and a saved store, the default selection takes the working copy. In merged mode saved results go to their own attached in-memory schema, so they keep their `source`.

### Views

Every view is TEMP, because SQLite lets only TEMP views refer to attached schemas. They are rebuilt on each connection from a `Layout` (the schemas holding inputs, results and tasks), so the attached and merged paths share one definition. Column names carry units (`_c`, `_s`, `_m`, `_per_s`, `ln_`, `_kcal_per_mol`, `_k`). `nerd.read.views.VIEW_DICTIONARY` gives the meaning and units of every column, and `nerd.read.describe_schema()` lists them.

| View | Rows |
|---|---|
| store table names (`samples`, `results`, `timecourse_params`, ...) | One view per store table across files. Results tables are `UNION ALL`; registry, input and task tables keep the first copy per primary key. `meta_dictionary` comes from the inputs store. `nerd_meta` has no view; the TEMP table `nerd_files` lists the files and their schemas. |
| `v_samples` | Samples and derived samples with conditions and names, additives (`name:conc unit`, joined by `;`), group labels and `done_by_person` (A2's rule). |
| `v_reaction_groups` | Groups with their fixed conditions, `varies`, member counts, replicates, and additives when the treated members share them. |
| `v_results` | Every result header from every file: `subject_label`, lineage (`latest_version`, `n_results` on the subject), `is_latest`, `n_uses`, `n_used_by`, `qc_warn`, `qc_fail`, `source`. |
| `v_result_uses` | Every use, with the used result's step, owner, version, status and subject, a label, and `resolved`. |
| `v_mut_count` | Per-nucleotide `fmod`, `read_depth` and `outlier`, with the sample's conditions. |
| `v_timecourse_rates` | Each site's best fit (`timecourse_fits.is_best`): `best_fit_kind`, `best_round`, `reached_constrained`, `round_note`, and rates as `*_per_s` and `ln_*`. kdeg is shared as in 0.2: the site's own, else its round's group-level row, else the result's last group-level row with a kdeg error. |
| `v_tempgrad_fits` | One row per Arrhenius or two-state curve: `ea_kcal_per_mol`, `slope_k`, `intercept_ln_per_s`, `dh_kcal_per_mol`, `tm_c` (each with `_err`), `r2`, the series key and source, the construct and the temperatures. |
| `v_tempgrad_points` | The assembled points (`meta:points`), one row per temperature, with `value_units` and the result each point came from. |
| `v_nmr_rates` | One row per NMR fit: `k_value`, `k_error`, `k_units`, `kdeg_per_s`, `r2`, `fit_status`, and the reaction's conditions. |
| `v_probe_modrates`, `v_probe_site_rates` | The 0.2 names. `v_probe_modrates` is `v_mut_count` with one row per group membership (`rg_id`, `rg_label`). `v_probe_site_rates` is `v_timecourse_rates` with the 0.2 column names. Both use `probe_conc_m`. |

Each value view has two forms. `v_<name>` keeps the default selection; `v_<name>_all` keeps every version and status. Every row carries `result_id`, `owner`, `version`, `status`, `pick`, `created_at`, `task_id` and `source`.

Renames from 0.2:

- `fit_run_id` and `fmod_run_id` become `result_id` (plus `fit_index` where a result holds several fits).
- `nt_id` and `rxn_id` are gone: nucleotides are keyed by `(construct_id, site)`, and a sample is its reaction.
- `to_drop` is gone: exclusion is a use with role `excluded`.
- `rate_parameterization` is gone: 0.3 stores no legacy rows.
- In `v_nmr_rates`, `status` is now the result's status; the fit's own is `fit_status`. `probe_conc_m` is `probe_concentration_m` in the new views.
- In `v_tempgrad_fits`, `scope_kind`, `scope_id`, `rg_id` and `tg_id` become `series_key`. The points are in `v_tempgrad_points`.

### The default selection

For each (step, subject), a read uses the most recent usable result (`completed` or `completed_with_warnings`) across everyone. This is A3's rule, as `ResultsFiles.latest` applies it: each person's newest result (by `created_at`, then version), then the newest of those across people (by `created_at`, ties going to the larger result ID). The tests check that the reader and `ResultsFiles.latest` choose the same result for every subject, with and without an owner. Exports, the status matrix and the query helpers use it.

`nerd.read.Selection.of(owner=, version=, result_id=, task_id=, include_all_versions=, statuses=)` changes it. The filters apply before "most recent" is decided, so `owner="smf"` gives smf's newest result even when someone else's is newer. One owner's results are ranked by version first, as A3 does. `result_id` alone means any status. `select_rows(conn, view, selection, where=, params=, order_by=, **filters)` reads a value view under a selection; `selected_results` and `latest_result` read the headers.

### Status, exports, check, schema

- `status_matrix(conn, selection=None, *, groups=None, **filters)` returns plain data; `to_dict()` is ready for JSON. Reaction groups have mut_count, timecourse and tempgrad cells, and NMR reactions have nmr_kinetic_fit and tempgrad cells. A cell is `done`, `partial`, `running`, `failed`, `not_run` or `n/a`, with counts, owners, the owners of the selected results, each owner's highest version, QC (`pass`, `warn` or `fail`) and the newest selected result.
  - Timecourse cells add the round reached (C, G or F) and the sites per round, and say whether they are `stale`: the counts they used are no longer each sample's most recent.
  - A group's tempgrad series are the series whose uses reach the group: a timecourse result of the group, or a mut_count result of a sample in a temperature-axis group.
  - `render_status(matrix, console=None)` prints it with rich.
- **Exports.** `mut_count_rows`, `timecourse_rows` (also named `probe_timecourse_rows`), `tempgrad_rows` and `nmr_rows`, plus `export_csv(conn, name, output, **options)` and `EXPORTS`. The 0.2 columns keep their names and order, with new columns added at the end: `owner`, `version` and `result_id`, and `rg_label` in the timecourse export, which can now cover several groups at one temperature and replicate. Each export takes exactly one selector: names, `all_*=True`, or `task_id`.
- **`check_references(project_root)`** reads every file read-only and reports each reference that resolves in none of them, as structured `ReferenceIssue`s (severity, code, message, hint, file, table, column, row, ref_kind, ref_id):
  - errors: `dangling_use`, `dangling_subject`, `dangling_task` (`results.task_id`, `nmr_trace_files.task_id`) and `duplicate_result`;
  - warnings: `unknown_person` (`done_by`, `added_by`);
  - info: `skipped_file`.
- **Schema and summary.** `describe_schema(conn=None)` covers the store tables (from `nerd/store/dictionary.py`), the public views and the fit parameters; it needs no experiment. `summarize(conn)` counts inputs, results by step, status, owner and pick, the default selection per step, fits and tasks across every file.

### Decisions made in A4a

1. **Views are generated per results file.** Each value view is one `UNION ALL` arm per results file, joining the payload to its own header through the file's own indexes, with the default selection as a filter inside each arm. Inputs are joined through the store-table views.
2. **No SQL math functions** (SQLite may be built without them). `nerd.read.complete_rates` fills the linear and log forms of the timecourse rates from each other, without 0.2's legacy branch.
3. **The round constants** (`ROUNDS`, `ROUND_LETTERS`) are defined in `nerd.read.views`, so reading needs no fitting engine; a test pins them to `nerd.pipeline.plugins.timecourse`.
4. **The task that wrote a claim records its `core_tasks` row** in the same results file. A claim whose task row is missing is a `dangling_task` error; the test experiment writes the row as the task layer will.

## A4b: the task layer

A4b adds `nerd/tasks/`, the task layer over the stores. It also adds `nerd/scheduler/records.py` and `nerd/scheduler/lifecycle.py`, the detached-task lifecycle written against a records interface, and `nerd/inputs/derived.py`. Nothing uses the new layer yet. `nerd run`, `nerd task`, the web UI and the 0.2 tasks are unchanged until A4c switches them.

### Decisions made in A4b

1. **No schema change.** A1's `core_*` tables hold everything, with these conventions:
   - A task's `core_tasks` row is in the same file as the results it claims: the results file of the person who ran it. The owner's create tasks are in the inputs store. A batch parent claims nothing; each unit task claims and records its own results.
   - A task that runs inside a nerd process (create, timecourse, tempgrad, nmr_kinetic_fit, and synchronous mut_count) has one scheduler attempt. That attempt has `executor_profile = executor_type = 'controller'`, `scheduler_id = '<host>:<pid>'`, and `job_spec_json.workdir` set to the run directory. It goes `running` → `completed`, or `validation_failed` when the task raises.
   - `core_tasks.state` is `cached` when every unit was a cache hit. `cached` is not a `TaskState` member, but it counts as ended (`ended_at` is set). A batch rollup counts it as completed.
   - `core_tasks.backend` is the executor profile name. `output_dir` is the output root, as in 0.2. `config_hash` is the 64-character hash of the config as written, including the experiment defaults it uses. `cache_key` is NULL, because caching is per result (`results.settings_hash` and `uses_hash`).
   - `core_artifacts` kinds: `run_dir`, `qc_json`, `report_html` and `job_script` (synchronous mut_count).
   - `core_task_scope_members` lists every subject a task selected. A subject it left out has `extra_json = {"skipped": "<why>"}`.
   - `job_spec_json.provenance.controller_host` names the computer that submitted a job. The stale-claim check below uses it to know whether a local job's pid can be checked.
2. **One task, many results.** A task selects (no lease), claims one pending result per unit (one write transaction per unit), runs its engine or job (no lease), and records each unit into its own claim. Its run directory `<output>/<label>/<workflow>/<workflow>_<time>__cfg-<hash>` holds the config snapshot (`.nerd-submitted-config.yaml`), the unit plan (`.nerd-units.json`), work files, `qc.json` and `report.html`. A unit whose identical result exists is a cache hit and does not run. A pending result of a live task counts as one too, and the summary notes that another task is still making it.
3. **Both record backends behind one interface.** `nerd.scheduler.records.TaskRecords` is the protocol the lifecycle needs. `LegacyTaskRecords` wraps a 0.2 database. `nerd.tasks.records.StoreTaskRecords` writes a store, taking the writer lease for each write transaction and nothing else. An attempt's key is `"<task_id>/<try_index>"`. The lifecycle (reconcile, collect, cancel, retry, logs, wait, watch, list) is 0.2's, with two changes. A local job whose process is gone without a result file fails the task (0.2 left it `unknown`). A controller attempt whose process is gone on this computer fails it too. A `TaskHandler` records collected outputs (`collect`), releases the claims of a task that ends without collection (`abandon`), and claims a task's failed results again before a retry (`prepare_retry`).
4. **Stale claims are failed, so they are retried in place.** `nerd.tasks.reap_stale_claims(ws)` marks a pending or running result `failed` with the message `Stale claim: <why>` in these cases: its task is not in the file; its task has ended; its task's attempt failed, was cancelled or was refused; its controller process on this computer is gone; or its local job started from this computer is gone without a result file. With `check_scheduler=True` it also asks Slurm, through `reconcile`, about tasks whose jobs run there. It fails the dead task too. Every task calls it, offline, before it selects. Claims with no `task_id` (from code calling the steps directly) and processes on other computers are left alone. The lifecycle already releases a Slurm task's claims when `reconcile` (task list, show, wait) sees its job fail or get cancelled.
5. **Config keys.** The task blocks are checked by models in `nerd/tasks/options.py`, not the specs, so the 0.2 workflows validate as before. Keys whose meaning is unchanged keep their spec spelling. The others are:
   - `force` replaces `force_run` and `overwrite` (renamed: results are never overwritten).
   - `exclude` replaces 0.2's `drop` flags and `include_dropped_samples` (removed). A sample you dropped in 0.2 is one you name in `exclude`, and `include_dropped_samples: true` is simply not naming it. Each result lists an excluded sample as a use with role `excluded`. `done_by` and `rt_protocol` (timecourse) exclude every member whose value is not listed; a group left with no sample is skipped.
   - `uses` replaces `fmod_run_id`. It maps a sample (timecourse), or a group, reaction or sample (tempgrad), to a result ID.
   - `owner` limits upstream results, or `missing_only`'s check, to one person.
   - tempgrad's `group_by`, `series`, `fit_name`, `seed_from_fit`, `outliers` and `temperature_unit` are removed. Every set of conditions is its own series, and the filters choose which. `data_source: probe_tc` is accepted for `timecourse`. A degradation reaction's substrate is `none`, so the demo's `substrate: dms` filter matches nothing.
6. **Derived samples.** `nerd.inputs.import_derived_samples(store, rows, owner=, project_uuid=)` checks `derived_samples` rows (`child_name`, `parent_sample`, optional `sequencing_run`, `kind` `subsample` or `filter_singlehit`, `tool`, `cmd_template`, `params`). It writes the new ones in one transaction under the lease. A re-import is a no-op. A changed definition is an error (`changed`), as for samples. `create_inputs` still refuses the section, and its hint now names the new function. The create task runs both: it dry-runs the samples and the derived samples together (a derived sample may name a sample of the same config), then writes. mut_count's `derived_samples:` selects them (`nerd.steps.mut_count.select_derived_mut_count`), and the materializers, moved to `nerd.tasks.derived`, make their FASTQs inside the job. `cmd_template` placeholders are filled in unquoted, as in 0.2, so a path with spaces needs quotes in the template.
7. **The Arrhenius kdeg seed.** `probe_timecourse.engine_options.initialize_kdeg_arrhenius` names a tempgrad Arrhenius fit. It may be `res_...`, `res_...:<target label>`, or a target label such as `nmr_k|dms` (the most recent usable result with that fit). The task sets each group's `initial_log_kdeg` and `initial_kdeg` from `ln k = slope / T_K + intercept` at the group's temperature. It records the seeding result as a use with the new role `kdeg_seed`, so a refit seed makes a new timecourse version. The step itself still refuses the key.
8. **Task-level QC is 0.2's.** create: `group_time_points` and `group_untreated_controls` per touched group, and `fastq_missing_or_empty`. mut_count: `untreated_to_treated_rate_ratio` per touched group (each member's most recent usable result from anyone, median untreated modrate over median treated modrate) and `samples_skipped`. timecourse: `engine_failures`. nmr_kinetic_fit: `fit_failures` and `missing_trace_failures`. Per-result checks stay in `result_qc`.
9. **Where jobs run.** A synchronous mut_count runs its job in the run directory and needs a local executor. A detached mut_count submits one job, or, when its selection spans two or more reaction groups, one job per group under a batch task. Each sample is counted once, in the first group that names it. Every other task runs inside nerd, also when detached. Staging, `remote_hpc:<alias>` FASTQs read in place on the `ssh_slurm` profile `<alias>`, SRA refusal, container preparation and provenance, and the retry cleanup of `artifacts/` and `shapemapper_temp/` are 0.2's.
10. **Create is owner-only.** Anyone else gets `Only the experiment owner (<netid>) can import inputs`. Its status is `completed` when it wrote rows, `cached` when nothing was new, and `failed` with the import's issues as failures. Warnings become summary warnings.

## A4c: the switch-over

A4c switches the CLI, the web UI and the demo to the stores, deletes the 0.2 code, and releases nerd 0.3.0. **No schema change:** the schema version stays 1, because no store was deployed before 0.3.0.

### Decisions made in A4c

1. **No migration.** A 0.2 project (`.nerd/nerd.sqlite`, or the database `[paths].database` names) is refused with one line and a hint to create an experiment and re-import (`refuse_legacy_project`); so is a 0.2 `.nerd/project.toml` with no `.nerd/experiment.toml`. `nerd db migrate` prints the same refusal. `--db`, `nerd db path` and `nerd db reaction-groups` are gone. `nerd experiment new` and `nerd init` create the owner's empty inputs store; a results file is created on its owner's first write.
2. **Workflow names.** The canonical workflows are `create`, `mut_count`, `timecourse`, `nmr_kinetic_fit` and `tempgrad`, declared with their option models in `nerd/specs/workflows.py` (A4b's `nerd/tasks/options.py` moved there), so validation, `describe`, templates, the JSON schemas and `docs/reference/` share one source again. `nmr_create` is an alias of `create` (`ALIASES`). `probe_timecourse`, `tempgrad_fit` and `drop` are errors naming what replaces them (`REMOVED_WORKFLOWS`): exit 2 as a `nerd run` argument, exit 1 as a YAML block. A4b's key mapping is kept, and `filters.rg_label` joins the removed tempgrad keys.
3. **Who runs.** A person is their NetID from `nerd setup`, else the OS login (as `nerd init` already did for the owner). `nerd task` lists and manages the tasks in your own results file, and the owner's create tasks in the inputs store.
4. **CLI output.** `nerd run --json`, `nerd task show|list --json` and `nerd status --json` are schema 2.0 (string task IDs, `store_path`, an owner per task). `cached` exits 0. A task ID argument must start with `tsk_` (exit 2 otherwise). `nerd export probe_timecourse` is refused with the new name. `nerd db info` describes each store file (role, owner, experiment, schema and nerd versions, size and row counts) without opening it for writing. `nerd db check` exits 1 when `check_references` finds an error.
5. **Built-in probes.** `nerd.settings.registry.BUILTIN_PROBES` holds `prb_dms` (DMS, solvent etoh) and `prb_etoh` (EtOH). The import resolves them after the joined lab (`nerd.inputs.registry.with_builtins`), so a lab's entry with the same ID wins and an experiment with no lab can still import. They are not written into a lab on import; `nerd lab init` writes them into a new lab, with `added_by: nerd`. A config may still define them; matching definitions are not "kept in this experiment only".
6. **`config validate` and the create dry run.** `validate_config` dry-runs the inputs import for a create config. References that only a real import can settle (`not_in_registry`, `unknown_sequencing_run`, `unknown_sample`) are warnings there, because the earlier configs of a set may not be imported yet.
7. **Web UI.** A minimal port, since 0.4 redesigns it. The page keeps 0.2's integer IDs by handing it small integer handles for the string IDs (`nerd.webui.analysis.Handles`); a nucleotide is its site number. Every read opens an experiment reader for the request. `webui edit` browses read-only (input correction is an open question below), and every write outside create mode is refused. `POST /api/import` runs the create task on the configs the last Generate wrote, in order, stopping at the first that does not complete.
8. **QC files.** `nerd.qc.write_run_files` no longer records artifacts; the task layer records `qc_json` and `report_html` in the store, and `load_qc_file(path, task_id)` reads a task's `qc.json`, ignoring one a later task overwrote.

## Schema changes in 4.5b

The schema version stays 1: 0.3.0 is not released.

1. **`mut_count_metrics(result_id, name, value, units)`** (S6, results role, a payload table). A mut_count result's read and alignment metrics, under names that do not depend on the counting tool (`nerd.store.dictionary.MUT_COUNT_METRICS`). `nerd.steps.mut_count.record_mut_count` fills it from the tool's log (`nerd.pipeline.plugins.mutcount.outputs.alignment_metrics`) and the imported modrate profile (`median_depth`, `median_mutation_rate`). A metric the tool does not report is absent, never zero; ShapeMapper 2's log has no `counted_reads`.
2. **Tables added since a store was made are created on its next write.** `open_store` (writing) creates any table of the schema the file lacks, with its indexes and append-only triggers (`schema.create_missing_tables`), before it reinstalls the dictionaries and role guards (an inputs store guards the results tables too), so a results or inputs file made by an earlier 0.3 development build keeps working. Until then a reader counts a table the file lacks as empty: `Layout.missing` lists the (schema, table) pairs, and the attached and merged readers leave those files out of that table's view (B3b), so someone else's older results file does not stop the experiment from opening.
3. **`staged_exclusions` and `events`** (B3b, results role, not payload): the drops a person staged for a group's next fit, and the append-only review history. One contiguous block in `nerd/store/schema.py`, after `nmr_params`; see [B3b: the review loop](#b3b-the-review-loop).

A change that alters a column of an existing table still needs a schema version.

## B3b: the review loop

B3b adds what the web UI's review loop needs (ui-handoff-v7 §3 S1–S5, S7, S8): two results tables, a settings rule, two timecourse QC metrics, packaged review thresholds, and the services and routes over them (`nerd/store/review.py`, `nerd/read/progress.py`, `nerd/services/review.py`, `nerd/services/progress.py`, `nerd/services/payloads.py`, `nerd/api/routes/review.py`).

The schema version stays 1; the two tables are item 3 of [Schema changes in 4.5b](#schema-changes-in-45b), and a store made before them gets them as item 2 says.

### Tables

- **`staged_exclusions`** (`stg_` IDs) holds the drops a person staged for the next fit of a reaction group: `owner`, `group_id`, `kind` (`sample` or `point`), `sample_id`, `site` and `valtype` (set for a point, NULL for a sample; a CHECK enforces it), `reason`, `created_at` and `task_id`. A row is the owner's working state, not a result: it is in the owner's results file and has no foreign key into the inputs store (like every results-to-inputs reference). `task_id` is NULL while the drop waits; a refit sets it to its task, and when that task ends the row is deleted if the result is usable and set back to NULL if not. Staging the same drop twice returns the existing row (`created: false`); a drop a running refit uses cannot be unstaged.
- **`events`** (`evt_` IDs) is the review history: `owner`, `at`, `kind`, `subject_kind`, `subject_id`, `result_id` and `detail_json`. The kinds are `accept`, `unaccept`, `reject`, `stage_drop`, `unstage_drop`, `refit` and `save` (reserved for A6; nothing writes it yet). The table is append-only: the triggers `nerd_append_events_update` and `nerd_append_events_delete` abort an UPDATE or DELETE. A verdict's event is written in the same transaction as its pick; a refit's event is written with the deletion of the staged rows it used.

Both tables are in the RESULTS group, so the reader unions them across results files (`temp.staged_exclusions`, `temp.events`) like every other results table.

### Notes are not hashed

`results.settings_hash` is the SHA-256 of `settings_json` without its `notes` key (`nerd.store.results.UNHASHED_SETTINGS`). `settings_json` still stores the notes. A timecourse block's `notes:` (a mapping) is copied there; a refit writes `{refit_of, drops, kdeg_seed}`. Two runs that differ only in their notes are a cache hit of each other.

### Timecourse metrics and the kdeg seed

- The global rounds (`round2_global` and `round2_global_profiled`) record `n_sites_total` (the sites the group selected) and `chi2_red` in the group-level fit's QC metrics, next to `n_sites` (the sites the global fit kept). `chi2_red` is the global fit's SSE per degree of freedom over the free round's pooled SSE per degree of freedom on the same kept sites. The fits are unweighted, so it is a relative reduced chi-squared: about 1 when one shared k_deg fits as well as one per site. `nerd.steps.timecourse.group_kdeg(conn, result_id)` reads a result's group-level k_deg with these metrics.
- `timecourse.kdeg_seed` names a result whose k_deg seeds the global fit: a timecourse result (its group-level k_deg), an `nmr_kinetic_fit` result (its degradation k), or a tempgrad Arrhenius fit (`res_...` or `res_...:<target label>`, evaluated at the group's temperature, as `initialize_kdeg_arrhenius` does). It must be a usable result of the same experiment. The task records it as a use with role `kdeg_seed` and writes `initial_kdeg_source` as `<timecourse|nmr|arrhenius>:<label>`. Setting both `kdeg_seed` and `initialize_kdeg_arrhenius` is an error.

### Verdicts and the current version

- The *current version* of a lineage (owner, step, subject) is its highest usable version (`completed` or `completed_with_warnings`) whose pick is not `rejected`. A result is **accepted** when it is the current version and its pick is `picked`, or when it is a `mut_count` result that is current, `completed`, and has no QC check at warn or fail (`accepted_via: "qc"`). A current version that is neither is **fresh**. None of this is stored; `nerd.read.progress` computes it from `pick` and `status`.
- Accept sets `pick = 'picked'`, unaccept clears it, and reject sets `rejected`, each with an event. Only the result's owner may give a verdict (403 otherwise, as `nerd results pick`). Accepting a version that is not current, or a result that is pending or running, is a conflict (409); accepting a failed result is an error. Rejecting the current version makes the version before it current again, so it can be accepted.
- Progress states per subject and step are `none`, `ran`, `accepted`, `running`, `excluded` (the chosen timecourse of the group excludes the sample) and `na`; an aggregate adds `partial`. The tree (`/experiments/{e}/tree`) and `nerd status` both use `nerd.read.status.progress_for`, so they agree.

### Refit and history

- **Refit starts a run, as `POST /run` does.** `POST /experiments/{e}/groups/{g}/refit` builds a timecourse block from the base version (the given `result_id`, else your current version, else the newest usable one by anyone): its settings, its `counts` uses, its excluded samples plus the staged sample drops, its outliers plus each staged point as `SAMPLE_ID:SITE_BASE:VALTYPE`, and its seed (or the chosen `kdeg_seed`). It starts that block with `nerd.services.launch.start` (label `refit-<group label>`): the group is the run's subject, the drops its `exclude`, `outliers` and `uses`, and the base version's other settings travel in `RunRequest.values`, a step block merged after `set` (it reaches `StepRequest.values`). The answer is the task ID, as soon as the task is recorded. The drops it uses are marked with the task (`staged_exclusions.task_id`). When the task ends, a thread of the server settles it (`nerd.services.review.finish_refit`): a usable result (a cache hit counts; the task's unit plan names it) deletes the drops and writes the `refit` event, anything else sets them waiting again. A server that stopped first leaves the marks; the person's next stage, unstage or refit settles them, once the task has ended (a dead server's task is failed by the next task's stale-claim check). While a refit of the group runs, another is refused (409).
- **History.** `/experiments/{e}/history` lists every results file's events and one `run` entry per top-level task (`core_tasks` without a parent), newest first. The run entries are **derived at read time**, not written as events: the task row already records who ran what and when, and a second copy could disagree with it. A run entry has `derived: true` and its task ID as its ID. The cursor is `"<at>|<id>"`.

### Review QC thresholds (D4)

Five checks are review-only: `nerd.qc.REVIEW_CHECKS` (`timecourse.residual_outlier_sd`, `kdeg_ci95_rel`, `global_sites_fraction`, `global_chi2_red`, `kdeg_reference_fold`). No task observes them, so they never change a result's status; the review payloads judge them. They ship with packaged warn levels (`nerd.qc.DEFAULTS`: 3.0, 0.3, 0.5, 1.5, 2.0), which `nerd lab init` writes into the lab's `[qc]` with a comment per check. `Settings.qc_levels(workflow, check)` resolves them flag → experiment → lab → packaged default and returns the source, which the API shows. `residual_outlier_sd` is a placeholder until Edric supplies the lab's value.

## Open questions for later tasks

- **Registry IDs are slugs of the name.** `nerd/ids.py` makes buffer, additive and probe IDs from the name (`buf_schwalbe-bistris`), not from a hash of the normalized fields as the A1 plan text says. Two buffers with one name but different pH or composition get the same ID. A2 refuses the second with a `registry_conflict` and asks for another name; A5's `nerd lab add` does the same.
- **Paths in a saved file.** A saved store sits in the lab's `saved/` folder, not in the experiment, so its `experiment:` paths need the source experiment's root (or a re-rooting when A6 copies the inputs).
- **Correcting an imported sample.** A changed value is refused, with no update path. A correction command that versions the sample, or that refuses when a result uses it, is open.
- **Replicate is not a group condition.** Replicates of one time course may share a group or have their own; nothing checks which.
- **Leases and detached tasks.** A detached worker and the CLI on one computer are different pids, so they conflict while both hold the lease. *A3:* the steps take the lease only around each write transaction. If writes still collide, the lease could become per-host.
- **Which fit to apply to endpoint data** (open on the science side). A3 stores both views and fits only what a config names.
- **Stale claims** (A4). A pending or running result left by a task that died is a cache hit for every later launch. The task system should mark such results failed, so they are retried in place. *Settled in A4b* (decision 4), except that a launch does not ask Slurm. A dead Slurm job's claims are released when its task is reconciled (`nerd task list` or `show`), or by `reap_stale_claims(ws, check_scheduler=True)`.
- **A batch's report.** Each unit task of a fanned-out mut_count writes its own `qc.json` and `report.html`; the batch parent has none. A4c left this as it is: `nerd task show` on the parent lists each unit's checks.
- **What a saved file copies** beyond the result and its inputs: tasks, container provenance and QC rows (A6).
- **`nerd_version`** read 0.2.0 until the release bump. *Settled in A4c:* the release is 0.3.0.
- **A result in a results file and a saved store** (A6). The default selection takes the working copy, but the `_all` views and `v_results` list both copies, each with its `source`. Whether they should show one copy is open.
- **A result ID in two results files** can only come from a damaged experiment. The attached reader shows both copies, the merged reader refuses to open, and `check_references` reports `duplicate_result`.
- **Stale tempgrad series** (A4a). The status matrix marks a timecourse whose counts are no longer the most recent. A tempgrad series whose points are no longer the most recent results is not marked yet.
