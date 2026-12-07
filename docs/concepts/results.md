# Results and versions

Every analysis in nerd produces **results**, and nerd never overwrites one.
This page explains what a result is, when a run makes a new one, which one
is read, and how you mark the one you trust.

## A result is one step on one subject

| Step | Subject | Holds |
|---|---|---|
| `mut_count` | a sample (or derived sample) | per-site mutation rates and read depths |
| `timecourse` | a reaction group that varies time | per-site fits for each round, one marked best |
| `nmr_kinetic_fit` | an NMR reaction | the rate constant and its fit |
| `tempgrad` | a temperature series | the assembled points and each Arrhenius or melt fit |

A result records its **settings** (the step's options, with defaults filled
in), its **uses** (the inputs and upstream results it read: the count of each
sample a timecourse fits, the timecourse behind each tempgrad point, and the
samples it left out), its QC checks, its status, its owner, and the task
that made it. `nerd results show RES_ID` prints all of it.

So every number traces back: a k<sub>obs</sub> to the timecourse result that
fit it, to the mut_count result of each sample, to the FASTQs and the
construct.

## Versions and the cache

Running a step again on a subject:

- with the **same settings and the same uses** is a **cache hit**: nothing
  new is recorded and the existing result is reported (the run's status is
  `cached` when every subject hit);
- with **other settings or other uses** makes a **new version**;
- with `--force` (`force: true`) makes a new version anyway.

Where a job runs is not part of a result's identity: your SSH alias,
`/scratch` folders, allocation and `n_proc` change nothing, and neither do QC
thresholds. A `failed` result is retried in place. The cache is per person:
a labmate's identical result does not make your run a cache hit.

When an upstream result changes (a sample is counted again), results built on
the old one are not refit on their own. `nerd status` marks them **stale**
(`*`) until you run the step again.

## Which result is read

Reads (the next step, `nerd status`, the `v_*` views, exports) take, for each
subject, **the most recent usable result** (`completed` or
`completed_with_warnings`) **from anyone**. Narrow that when you need to:

- `uses:` (or `--uses SUBJECT=RES_ID`) pins one subject to one result;
- `owner:` uses only one person's results;
- `nerd export --task-id` reads one run's results.

## Accepting a result

A **pick** is your mark on one of your own results: `picked` (Accept in the
web app), `rejected`, or none. The **current version** of a lineage (owner,
step, subject) is its highest usable version that is not rejected, so a new
version needs a new verdict, and rejecting it makes the one before current
again. A result is **accepted** when its current version is picked (a
`completed` mut_count result counts without a pick). The web app's Interpret
view and series fits use accepted results; `nerd status` shows each cell's
review state.

## Status and QC

Every run reports named QC checks, so `completed` means the results can be
trusted, not only that the code finished. A check with no threshold only
reports its value. One at its `warn` level makes the result
`completed_with_warnings`; one at its `fail` level makes it `failed_qc`,
which is kept but skipped by reads. Thresholds come from the lab, the
experiment or the config, like other settings.

## Tasks

A **task** is one run of a step. A task run with `--detach` is submitted to
an executor (Quest) and finishes in stages: `submitted`, `running`,
`awaiting_collection` when the job ends, then `completed` only after nerd
collects the output and checks that every expected file is there. Missing
output makes the attempt `validation_failed`, even when Slurm reported
success. `retry` makes a new attempt of the same task and keeps the old one.

**Reference:** [Stores, status and queries](../cli/db-and-query.md),
[QC checks](../cli/qc.md),
[Task output and exit codes](../cli/output-contract.md), [task](../cli/task.md).
