# Task output and JSON contract

`nerd run`, `nerd task show`, `nerd task list`, `nerd task wait`, the other
task lifecycle commands and `nerd status` support `--json`. In JSON mode,
standard output contains one JSON document and no progress text. File logs
remain complete; interactive progress and diagnostics use standard error when
enabled.

## Task summary schema (2.0)

Every run or single-task lifecycle result uses these top-level fields, in this
order: `schema_version`, `status`, `workflow`, `task_id`, `source_task_id`,
`label`, `plugin`, `engine`, `version`, `started_at`, `ended_at`,
`duration_seconds`, `timings`, `counts`, `metrics`, `warnings`, `failures`,
`checks`, `artifacts`, `log_path`, `store_path`, and `next_actions`.

Version 2.0 (nerd 0.3) changed three things from 1.1: task IDs are strings
that start with `tsk_` (`"task_id": "tsk_01a248bb81fa..."`), `store_path`
replaces `database_path`, and `task list` records carry an `owner`.

- `task_id` is set for every run, a cached one included. For a cached run,
  `source_task_id` names the task that recorded the reused results (when one
  task recorded them all), and a `cached` warning says how to force a rerun;
  otherwise it is `null`.
- `store_path` is the store the task recorded in: the experiment's inputs store
  for `create`, your results file (`.nerd/results/<netid>.sqlite`) otherwise.
- Times are ISO-8601 strings in UTC, as the stores write them
  (`2026-12-05T10:00:00.123Z`); elapsed values are seconds measured with a
  monotonic clock for a live run or derived from the task's recorded
  timestamps.
- `counts` contains integer aggregates. The common keys are `attempted`,
  `succeeded`, `failed`, `skipped` and `cached`; workflow-specific keys are
  included alongside them.
- `metrics` contains JSON-native scalar, list, or object values. It never
  contains exception objects or database rows. For the analysis workflows,
  `metrics.results` lists one entry per subject: `subject_kind`,
  `subject_id`, `label`, `result_id`, `version`, `status`, `cached` and
  `message`. For `create`, `metrics.inputs` holds the import report.
- `warnings` and `failures` contain objects with `code`, `message`, optional
  `item`, and JSON-native `details`.
- `checks` contain QC results: `name`, `status` (`pass`, `warn`, `fail` or
  `not_configured`), `observed`, `threshold` (the configured `warn`/`fail`
  levels, or `null`), `comparator` (`>=` higher passes, `<=` lower passes),
  `item` (what was checked, such as `rg 70_3 · round1_free`) and `message`.
- `artifacts` contain `kind`, `path`, optional `label`, and optional `exists`.
  Every finished run lists its `qc_json` and `report_html` files.
- `next_actions` holds commands to run next, such as `nerd task show tsk_...`.

## Statuses and exit codes

| Status | Meaning | Exit code |
|---|---|---|
| `completed` | Every item succeeded; no QC check warned or failed. | 0 |
| `cached` | Nothing ran: every subject already has your identical result. | 0 |
| `submitted`, `pending`, `running`, `awaiting_collection`, `collecting`, `cancel_requested` | Detached task in progress. | 0 |
| `completed_with_warnings` | Every item succeeded, but a QC check is at its `warn` level. | 3 |
| `partial_success` | Some items failed (for example one reaction group or NMR reaction). | 2 |
| `failed_qc` | A QC check is at its `fail` level. Results stay in your results file for inspection. | 1 |
| `failed`, `cancelled` | The run did not produce results. | 1 |

Exit code 1 also means a user error (bad config, missing path, empty
selection). Exit code 2 also means a usage error: for example `nerd run
create` without a config, a 0.2 workflow name such as `nerd run
probe_timecourse`, or a task ID without the `tsk_` prefix. `nerd run`,
`nerd task show`, `nerd task wait`, `nerd task collect` and `nerd task watch`
all use this table.

`completed` and `completed_with_warnings` count as done for `task list`
progress, for batch rollups, for `nerd status` and for exports. A batch whose
units mix these two rolls up to `completed_with_warnings`; any failed or
`failed_qc` unit makes it `partial_success`.

## Cache identity

The cache works per result, not per run. A result is the output of one step
on one subject (a sample, reaction group, NMR reaction or temperature series).
Recording it again is a cache hit when you already have a result for the same
subject with:

- the same **settings**: the workflow's options for that subject, with
  defaults filled in (so `{}` and `{amplicon: true}` are the same mut_count
  settings); and
- the same **uses**: the inputs and upstream results it reads, such as the
  mut_count result of each sample a timecourse fits, or the timecourse
  result behind each tempgrad point, and the samples it excludes.

A cache hit records nothing new and reports the existing result
(`"cached": true` in `metrics.results`). When every subject is a cache hit,
the run's status is `cached`. Different settings or uses make a new version
of the result; `force: true` in the workflow block makes a new version even
when nothing changed. A `failed` result is retried in place; any other result,
`failed_qc` included, is a cache hit until something changes or you set
`force: true`.

The cache is per person: someone else's identical result does not make your
run a cache hit, though reads use the most recent result from anyone. QC
thresholds are not part of the cache identity, and neither is `n_proc`.

Run directories are named by the config hash and the start time:
`outputs/<label>/<workflow>/<workflow>_<YYYYMMDD_HHMMSS_micro>__cfg-<hash7>/`.

## Fields

Fields may be `null` when the selected engine, scheduler, or record does not
expose the value. Within schema version 2.x, field meanings are stable; new
optional workflow metrics may be added. A future incompatible change will
increment the major schema version.

`task list --json` returns an object with `schema_version` and a `tasks` array
of compact task records rather than one task summary: `task_id`, `workflow`,
`label`, `status`, `owner`, `attempt`, `executor`, `scheduler_id`,
`started_at`, `ended_at`, `completed_units` and `total_units`. Unit counts are
zero for ordinary single-job tasks.

`nerd status --json` writes the status matrix with `schema_version` 2.0 (see
[Stores, status and queries](db-and-query.md)).

## Examples

```bash
nerd run mut_count configs/mut_count.yaml --json > summary.json
nerd run mut_count configs/mut_count.yaml --detach --profile quest --json
nerd task show tsk_01a248bb81fa707c9fdc4f322c70a1ff --json
nerd task wait tsk_01a248bb81fa707c9fdc4f322c70a1ff --collect --json
```

Human output is a concise completion summary. Use `--json` for a versioned
machine contract.
