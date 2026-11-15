# Task output and JSON contract

`nerd run`, `nerd task show`, `nerd task list`, `nerd task wait`, and task
lifecycle commands support `--json`. In JSON mode, standard output contains one
JSON document and no progress text. File logs remain complete; interactive
progress and diagnostics use standard error when enabled.

## Task summary schema (v1.1)

Every run or single-task lifecycle result uses these top-level fields, in this
order: `schema_version`, `status`, `workflow`, `task_id`, `source_task_id`,
`label`, `plugin`, `engine`, `version`, `started_at`, `ended_at`,
`duration_seconds`, `timings`, `counts`, `metrics`, `warnings`, `failures`,
`checks`, `artifacts`, `log_path`, `database_path`, and `next_actions`.

Version 1.1 added `checks` and the `completed_with_warnings` and `failed_qc`
statuses (see [QC checks](qc.md)).

- Times are ISO-8601 strings; elapsed values are seconds measured with a
  monotonic clock for a live run or derived from persisted scheduler timestamps.
- `counts` contains integer aggregates. The common keys are `attempted`,
  `succeeded`, `failed`, and `skipped`; workflow-specific evidence-backed keys
  are included alongside them.
- `metrics` contains JSON-native scalar, list, or object values. It never
  contains exception objects or database rows.
- `warnings` and `failures` contain objects with `code`, `message`, optional
  `item`, and JSON-native `details`.
- `checks` contain QC results: `name`, `status` (`pass`, `warn`, `fail` or
  `not_configured`), `observed`, `threshold` (the configured `warn`/`fail`
  levels, or `null`), `comparator` (`>=` higher passes, `<=` lower passes),
  `item` (what was checked, such as `rg 70_3 · round1_free`) and `message`.
- `artifacts` contain `kind`, `path`, optional `label`, and optional `exists`.
  Every finished run lists its `qc_json` and `report_html` files.
- A cached result has `status: "cached"` and identifies the completed source in
  `source_task_id` when known.

## Statuses and exit codes

| Status | Meaning | Exit code |
|---|---|---|
| `completed` | Every item succeeded; no QC check warned or failed. | 0 |
| `cached` | Nothing ran: an identical config with identical inputs already finished. | 0 |
| `submitted`, `queued`, `running`, `awaiting_collection` | Detached task in progress. | 0 |
| `completed_with_warnings` | Every item succeeded, but a QC check is at its `warn` level. | 3 |
| `partial_success` | Some items failed (for example one reaction group or NMR reaction). | 2 |
| `failed_qc` | A QC check is at its `fail` level. Results stay in the database for inspection; the run is never a cache hit. | 1 |
| `failed`, `cancelled` | The run did not produce results. | 1 |

Exit code 2 also means a usage error (for example `nerd run create` without a
config). `nerd run`, `nerd task show`, `nerd task wait`, `nerd task collect`
and `nerd task watch` all use this table. A cached run reports `cached` even
when its source finished `completed_with_warnings`; `metrics.source_status`
names the source's status.

`completed` and `completed_with_warnings` count as done for the cache, for
`task list` progress, for batch rollups and for exports. A batch whose units
mix these two rolls up to `completed_with_warnings`; any failed or
`failed_qc` unit makes it `partial_success`.

## Cache identity

A run is reused only when both its configuration and its inputs are unchanged.
The cache key is hash(config + input fingerprint), where the fingerprint
covers the rows the workflow reads:

| Workflow | Fingerprint |
|---|---|
| `create` | sheet contents as loaded, `nt_info` file bytes, local FASTQ paths and sizes |
| `nmr_create` | the configured reactions and the bytes of every trace file |
| `drop` | the sample names as loaded (including a referenced samples file) |
| `mut_count` | the selected `sequencing_samples` rows, FASTQ paths and sizes, and the construct's nucleotides |
| `nmr_kinetic_fit` | the selected `nmr_reactions` rows and the bytes of their trace files |
| `probe_timecourse` | the groups' `probe_fmod_values` (ids, run ids, values), reaction times, treated flags and drop flags, plus the Arrhenius seed fit ids when used |
| `tempgrad_fit` | the series exactly as they would be fitted (temperatures, rates, weights and source metadata) |

FASTQ files are identified by path and size, not content, so a sync tool that
touches modification times does not rerun ShapeMapper. `missing_only`
selections are fingerprinted without the "missing" filter, so an identical
rerun after a successful run is still a cache hit. QC thresholds are not part
of the cache identity. Run directories keep the config-only hash
(`<label>/<workflow>/<workflow>__cfg-<hash7>`); the `config_hash` column of
`core_tasks` holds the first seven characters of the full cache key.

## Fields

Fields may be `null` when the selected engine, scheduler, or historical record
does not expose the value. Within schema version 1.x, field meanings are stable;
new optional workflow metrics may be added. A future incompatible change will
increment the major schema version.

`task list --json` returns an object with `schema_version` and a `tasks` array of
compact task records rather than one task summary. Batch-capable records include
`completed_units` and `total_units`; both are zero for ordinary single-job tasks.

## Examples

```bash
nerd run mut_count configs/mut_count.yaml --json > summary.json
nerd run mut_count configs/mut_count.yaml --detach --profile quest --json
nerd task show 42 --db results/nerd.sqlite --json
nerd task wait 42 --collect --db results/nerd.sqlite --json
```

Human output is now a concise completion summary for synchronous scientific
runs. Existing durable-task human fields remain available for scripts written
against the Phase 1/2 interface. Use `--json` for a versioned machine contract.

Known evidence gaps are reported conservatively. In particular, the current
derived-sample upsert helper does not distinguish create from update, so the
create workflow reports `derived_samples_processed` rather than guessing. The
create counts no longer include `*_unchanged`, `*_failed` or
`unresolved_references`: they were always 0, because an unresolved reference
or a failed row aborts the import.
