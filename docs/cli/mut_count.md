# `nerd run mut_count`

`nerd run mut_count` orchestrates mutation counting on sequencing samples (e.g., FASTQ files). It stages FASTQs, runs the configured plugin (ShapeMapper), and records per-nucleotide mutation rates into `probe_fmod_values`.

Full key reference: [reference/mut_count.md](../reference/mut_count.md) (generated from the spec).

```
nerd run mut_count PATH/TO/config.yaml
nerd run mut_count PATH/TO/config.yaml --dry-run
```

The project database (`.nerd/nerd.sqlite`, found from the config's location) is used unless `--db` is given.

`--dry-run` validates the config, resolves the selection and prints the
reaction groups, the samples and the exact ShapeMapper command for each
sample (relative paths are inside the run directory). It creates no task
row and no run directory. It replaces the old `dry_run` config key, which is
now an error.

---


## Discover groups and run samples without results

List all available reaction-group IDs and labels, with total sample counts and
counts of eligible samples without recorded mutation-count runs:

```bash
nerd db reaction-groups --db /path/to/nerd.sqlite
```

Use listed IDs or labels in `mut_count.reaction_groups`.
To select all samples with no existing row in `probe_fmod_runs`, use:

```yaml
mut_count:
  plugin: shapemapper
  missing_only: true
  params:
    n_proc: 8
```

Run this configuration with `nerd run mut_count config.yaml`. Database and
execution settings follow the normal project/configuration rules. With no explicit
sample or group selection, pending samples are automatically scheduled as one
independent job per reaction group. Samples without a reaction group run in a
separate ungrouped job; groups with no pending samples are omitted. Samples marked
for dropping are excluded. Existing runs from any mutation-count plugin count as
already processed. If `samples` or `reaction_groups` is also supplied,
`missing_only` filters that selection instead of selecting the entire database.

## Configuration Layout

```yaml
run:
  label: mutcount_demo
  threads: 8

mut_count:
  plugin: shapemapper
  reaction_groups: ["37_1"]        # labels or ids; or list sample names under samples
  params:
    n_proc: 8                      # --nproc
    amplicon: true
    dms_mode: true
```

Samples must already be in the database (imported with `create`).
`samples` lists sample names; `reaction_groups` selects every sample of
those groups (several groups fan out into one task each with `--detach`).

### Key Fields

| Field | Description |
|-------|-------------|
| `plugin` | Registered mutation-count plugin (`shapemapper`). |
| `tool` | Which ShapeMapper to run: `bin`/`version`, or the pinned `container`. |
| `params` | ShapeMapper options: `amplicon`, `dms_mode`, `output_N7`, `output_parsed_mutations`, `per_read_histograms`, `unpaired_mode`, `n_proc`. |
| `samples` | Sample names to count. |
| `reaction_groups` | Reaction groups (labels or ids) whose samples to count. |
| `missing_only` | Only samples without a mut_count run yet. |

ShapeMapper options go only under `params`: the same keys at the top level
(and `threads`, now `params.n_proc`) are errors that name the replacement.

Derived samples can be specified through `derived_samples` when you need to subsample or filter hits before counting mutations.

---

## Workflow Summary

1. Resolve sequencing runs, constructs, buffers, and builds FASTA targets.
2. Stage FASTQs (locally or remotely) and run the plugin command.
3. Parse the resulting mutation profiles and insert them into `probe_fmod_values`/`probe_fmod_runs`.

Probing reactions (rg labels) are linked automatically when `reaction_groups` is supplied.

---

## Outputs

- Entries in `probe_fmod_runs` (run metadata, software version, arguments).
- Mutation rates in `probe_fmod_values` (per nt_id, reaction, valtype).
- Optional per-read histograms and staging artifacts under `<output_dir>/<label>/mut_count_latest/`.

---

## Examples

```bash
# Count the demo's three melted reaction groups
nerd run mut_count 04_run_mutcounts/mutcount_1.yaml

# Show the selection and ShapeMapper commands without running them
nerd run mut_count 04_run_mutcounts/mutcount_1.yaml --dry-run
```

After `mut_count`, you can proceed to `probe_timecourse` or Arrhenius tasks using the inserted mutation rates.

## Count mutations using one read

Select either read from a sample's FASTQ pair with `params.unpaired_mode`:

```yaml
mut_count:
  plugin: shapemapper
  reaction_groups: [1]
  params:
    unpaired_mode: R1  # R1 or R2
    n_proc: 8
```

ShapeMapper receives `--modified --U <selected FASTQ>` instead of
`--R1 <R1 FASTQ> --R2 <R2 FASTQ>`. Omit `unpaired_mode` (or set it to
`null`) to keep paired-read counting. Values other than `R1`, `R2`, or
`null` are rejected. Sample metadata remains unchanged. Derived-sample
preparation still uses both parent reads; mutation counting uses the selected
derived read.

## Replace previous results

Set `mut_count.overwrite: true` to force a rerun and replace previous mutation-rate
values for each selected sample, across plugins and read modes. Old values are
removed only after all available replacement profiles for that sample have been
validated and imported. Other samples are unaffected. Old run metadata is retained
when referenced by existing time-course fits; those fits are not recalculated.
Rerun `probe_timecourse` with overwrite enabled to update downstream fits.
`force_run: true` alone bypasses caching without replacing previous results.
