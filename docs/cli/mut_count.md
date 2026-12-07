# `nerd run mut_count`

`nerd run mut_count` orchestrates mutation counting on sequencing samples (e.g., FASTQ files). It stages FASTQs, runs the configured plugin (ShapeMapper), and records one mut_count result per sample, holding its per-site mutation rates, in your results file (`.nerd/results/<netid>.sqlite`).

Full key reference: [reference/mut_count.md](../reference/mut_count.md) (generated from the spec).

```
nerd run mut_count PATH/TO/config.yaml
nerd run mut_count PATH/TO/config.yaml --dry-run
nerd run mut_count --missing --dry-run      # no config: the flags and your defaults are the config
nerd run mut_count --groups 70_3,75_3 --set params.n_proc=8
```

Flags set keys of the `mut_count:` block on top of the config (see
[`nerd run`](run.md)). Step by step: [Count mutations](../howto/mut-count.md).
`nerd run mut_count` with neither a config nor a selection stops and lists
the counted and uncounted reaction groups.

The experiment is the one that contains the config (or `--experiment DIR`).

`--dry-run` validates the config, resolves the selection and prints the
reaction groups, the samples and the exact ShapeMapper command for each
sample (relative paths are inside the run directory). It writes no task
record and no run directory.

---


## Discover groups and run samples without results

`nerd status` lists every reaction group with how many of its samples have a
mut_count result (`0/7`, `7/7`); `nerd query "SELECT * FROM v_reaction_groups"`
lists the groups with their conditions and sample counts.

Use the group labels in `mut_count.reaction_groups`. To count every sample
that has no mut_count result yet, use:

```yaml
mut_count:
  plugin: shapemapper
  missing_only: true
  params:
    n_proc: 8
```

Run this configuration with `nerd run mut_count config.yaml`, or skip the
file: `nerd run mut_count --missing` (with ShapeMapper's options from
`nerd defaults show mut_count`). With no
explicit sample or group selection, `missing_only` considers every sample in
the experiment. A sample already has a result when anyone has a usable mut_count
result for it, or a running task is making one; with `owner: NETID`, only
that person's results count. Results from any plugin count. If `samples` or
`reaction_groups` is also supplied, `missing_only` filters that selection.
With `--detach`, the samples fan out into one independent job per reaction
group.

## Configuration Layout

```yaml
run:
  label: mutcount_demo
  threads: 8

mut_count:
  plugin: shapemapper
  reaction_groups: ["37_1"]        # labels or grp_ IDs; or list sample names under samples
  exclude: [037-fourU-WT-37c-a-9-p]  # leave these samples of the groups out
  params:
    n_proc: 8                      # --nproc
    amplicon: true
    dms_mode: true
```

Samples must already be in the experiment's inputs store (imported with
`create`). `samples` lists sample names or `smp_` IDs; `reaction_groups`
selects every sample of those groups (several groups fan out into one job
each with `--detach`). Quote labels such as `"37_1"`: YAML reads `37_1` as
the number 371.

Every key is in the generated [mut_count reference](../reference/mut_count.md).
`samples` and `derived_samples` name samples to count; `tool` says which
ShapeMapper runs (see [ShapeMapper in a container](settings-files.md#shapemapper-in-a-container));
`params` holds ShapeMapper's own options (`amplicon`, `dms_mode`,
`output_N7`, `per_read_histograms`, `unpaired_mode`, `n_proc`, ...), and only
there.

---

## Workflow Summary

1. Resolve each sample's sequencing run and construct, and build the FASTA target.
2. Stage FASTQs (locally or remotely) and run the plugin command.
3. Parse the resulting mutation profiles and record one result per sample.

---

## Outputs

- One mut_count result per sample in your results file: run details (software version, arguments) and the mutation rates per site and valtype (`modrate`, and `GAmodrate` when ShapeMapper wrote one), with read depths.
- `v_mut_count` shows each sample's most recent usable result; `nerd export mut_count` writes the same values as CSV.
- Optional per-read histograms and staging artifacts, `qc.json` and `report.html` in the run directory, `outputs/<label>/mut_count/mut_count_<time>__cfg-<hash>/`.

### `mut_count_details`

| Column | Meaning |
|--------|---------|
| `result_id` | The result (`res_...`) the row belongs to. |
| `software_name`, `software_version` | Engine metadata (ShapeMapper version). |
| `run_args`, `run_datetime` | Arguments passed to the tool, and when it ran. |
| `output_dir` | Directory where raw tool outputs were staged. |

### `mut_count_values`

| Column | Meaning |
|--------|---------|
| `result_id` | The result the value belongs to. |
| `valtype` | Type of value stored (`modrate`, `GAmodrate`). |
| `site` | Nucleotide position in the construct. |
| `fmod` | Fraction modified at the nucleotide. |
| `read_depth` | Effective depth for that nucleotide. |
| `outlier` | 1 when the value is flagged as an outlier. |

### `mut_count_metrics`

One row per metric of a result: `result_id`, `name`, `value` and `units`.
The names are the same whatever tool counted the sample, and a metric the
tool did not report has no row (it is never recorded as 0).

| Name | Units | Meaning | ShapeMapper 2 |
|------|-------|---------|---------------|
| `read_pairs` | pairs | Read pairs given to read merging. | log (BBMerge `Pairs`) |
| `merged_pct` | % | Pairs merged into one read. | log (BBMerge `Joined`) |
| `merged_mean_len` | nt | Mean length of the merged reads. | log (BBMerge `Avg Insert`) |
| `too_short` | pairs | Pairs too short to merge. | log (BBMerge `Too Short`) |
| `not_merged` | pairs | Pairs without an unambiguous overlap. | log (BBMerge `Ambiguous` + `No Solution`) |
| `aligned_pct` | % | Reads aligned: merged reads and the mates of unmerged pairs. | log (bowtie2 overall alignment rate) |
| `aligned_once_pct` | % | Reads aligned exactly once. | log (bowtie2) |
| `aligned_multi_pct` | % | Reads aligned more than once. | log (bowtie2) |
| `not_aligned_pct` | % | Reads not aligned. | log (bowtie2) |
| `counted_reads` | reads | Reads the mutation counter counted. | not reported |
| `median_depth` | reads | Median read depth over the construct (modrate profile). | profile |
| `median_mutation_rate` | dimensionless | Median mutation rate over the sites with a rate (modrate profile). | profile |

The log is the one ShapeMapper writes beside the run
(`<sample>_shapemapper_log.txt`); when it appends several runs, the last one
is read. The web API serves it as text (`GET /api/results/RES_ID/log`).

---

## Examples

```bash
# Count the demo's three melted reaction groups
nerd run mut_count 04_run_mutcounts/mutcount_1.yaml

# Show the selection and ShapeMapper commands without running them
nerd run mut_count 04_run_mutcounts/mutcount_1.yaml --dry-run
```

After `mut_count`, you can proceed to `timecourse`, or to `tempgrad` with `data_source: endpoint`, using the recorded mutation rates.

## Count mutations using one read

Select either read from a sample's FASTQ pair with `params.unpaired_mode`:

```yaml
mut_count:
  plugin: shapemapper
  reaction_groups: ["37_1"]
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

## Count again

Results are never replaced. Counting a sample again with different settings
(another plugin, read mode or ShapeMapper option) makes a new version of its
result; an identical config with unchanged inputs is a cache hit. Set
`force: true` to make a new version anyway, for example after a ShapeMapper
upgrade. Every read, and the next `timecourse`, uses each sample's most
recent usable result. A timecourse fitted on older counts is not refitted on
its own: `nerd status` marks it stale (`*`) until you run `timecourse` again.
