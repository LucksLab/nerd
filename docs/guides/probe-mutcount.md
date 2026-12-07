# Probe Mutational Counting

Time‑course kinetics and temperature‑gradient fits rely on accurate per‑nucleotide reactivities. NERD’s `mut_count` task quantifies chemical modifications on RNA. Today this is predominantly achieved through reverse‑transcription–based readouts (RT‑stop or RT‑MaP), where chemical adducts cause truncations or mutations during cDNA synthesis. NERD orchestrates external tools (e.g., ShapeMapper) to convert raw sequencing reads into modification rates, and is designed to extend to direct RNA detection approaches (e.g., Nanopore) in the future.

---

## From FASTQ to Reactivity

1. **Start with sequencing samples** registered via `nerd create samples`. Each sample knows where its paired FASTQs live and which reaction group it belongs to.
2. **Optionally define derived samples** (e.g., subsampled reads or single-hit filters) in the same config. The CLI will materialize these derivatives before counting.
3. **Run mutational counting** with ShapeMapper through:

   ```bash
   nerd run mut_count path/to/mutcount.yaml
   ```

   The config specifies which samples to process, ShapeMapper arguments, and staging options.

NERD does not compute reactivities itself; instead, it coordinates established software packages to ensure reproducible and metadata‑tracked modification quantification.

---

## RT-Stop vs RT-MaP

Two broad RT‑based strategies exist for detecting RNA chemical modifications:

- **RT-stop**: quantify cDNA truncations (not yet implemented in NERD).
- **RT-MaP (Mutation Profiling)**: quantify mismatches and deletions introduced during reverse transcription. NERD currently supports this via ShapeMapper, enabling reactivity calculation for each nucleotide.
- **Direct RNA detection (e.g., Nanopore)**: future support for base‑calling/modified‑base detection engines will enable modification calling directly from RNA reads without reverse transcription.

This abstraction allows NERD to remain engine‑agnostic—swap external tools or add new detection backends without rewriting pipelines.

---

## Deployment Options

Mutational counting jobs can run:

- **Locally** (default): stage FASTQs into a temporary working directory and execute ShapeMapper on the same machine.
- **HPC (SLURM)**: leverage the shared task runner to dispatch jobs to a SLURM cluster. Configure submission scripts in the `run` block or runner settings.

Regardless of execution backend, the CLI collects outputs, logs provenance, and records the results in your results file.

---

## Derived Samples

Derived samples help control read depth or enforce per-read quality constraints before counting:

- **Subsampled**: use `seqtk sample` under the hood to create downsampled FASTQs (`kind: subsample`).
- **Single-hit filters**: call ShapeMapper once to identify reads with ≤1 modification, then use `seqtk subseq` to retain only those reads (`kind: filter_singlehit`).

Derived definitions live in the `derived_samples` section of the `create` config. Once defined, they can be referenced just like parent sample names in the `mut_count` config.

---

## Configuration Skeleton

```yaml
run:
  label: mutcount_run

mut_count:
  plugin: shapemapper
  samples:
    - fourU_WT_65c_rep1_tp1
  derived_samples:
    - fourU_WT_65c_rep1_tp1__subsample-n10000-s42
  reaction_groups: ["65_1"]      # adds every sample of these groups
  tool:
    bin: /opt/shapemapper/shapemapper   # run natively; omit to use the pinned container
  params:
    n_proc: 8
    dms_mode: true
```

*Key fields*:

- `samples`: parent sample names; `derived_samples`: derived child names.
- `reaction_groups`: reaction-group labels or `grp_` IDs whose samples to count; `exclude` leaves samples of those groups out.
- `plugin`: currently `shapemapper`.
- `tool`: which ShapeMapper binary or container to run.
- `params`: ShapeMapper flags (`amplicon`, `dms_mode`, `output_N7`, `per_read_histograms`, `unpaired_mode`, `n_proc`, ...).

Run `nerd run mut_count CONFIG --dry-run` to see the selected samples and the
ShapeMapper command for each, without running anything. The full key list is
in [reference/mut_count.md](../reference/mut_count.md).

---

## Where the results go

Each sample counted makes one mut_count result in your results file
(`.nerd/results/<netid>.sqlite`). Counting it again with other settings makes
a new version; an identical config with unchanged inputs is a cache hit.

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

#### Example Query

Read through the `v_mut_count` view, which joins each sample's most recent
usable result with the sample's conditions and the construct's nucleotides
(`v_mut_count_all` keeps every version):

```bash
nerd query "SELECT construct, site, base, fmod, read_depth, outlier, software_version
            FROM v_mut_count
            WHERE valtype = 'modrate' AND sample_name = 'fourU_WT_65c_rep1_tp1'"
```

This query pulls the per-nucleotide `modrate` series for a given sample, alongside read depth and outlier flags. `nerd export mut_count fourU_WT_65c_rep1_tp1` writes the same values as CSV.

---

## Best Practices

- **Keep FASTQs organized** under the run-label directory (`outputs/<label>/fastqs`) for faster staging.
- **Validate derived sample definitions**—ensure parent sample names match those inserted by the `create` task.
- **Monitor log files** in `outputs/run_logs/` and the run directory for ShapeMapper warnings or read filtering summaries.
- **Re-run selectively** by filtering on reaction groups or sample subsets to avoid redundant processing.
- **Version bump**: include ShapeMapper version in configs (`tool.version`) so each result records it.

Once mutation rates are recorded, you can pivot directly into probe timecourse fitting, temperature gradients, or custom analysis notebooks, confident that raw reads, derived samples, and reactivities are linked by shared identifiers.
