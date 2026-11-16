# QC checks

Every run reports named quality checks, so "completed" means the results can
be trusted, not only that the code finished. Each check records what nerd
observed, the item it describes (a reaction group and round, a sample, an NMR
reaction, a tempgrad series) and, when you set one, the threshold.

**No check ships with a threshold.** Until you configure one, a check reports
its observed value with status `not_configured` and never changes the run's
status. Selection options such as `global_filters.r2_threshold` or
`min_points` choose which data are fitted; they are not QC thresholds.

## Statuses

| Check status | Meaning |
|---|---|
| `not_configured` | No threshold is set; the observed value is reported only. |
| `pass` | The observed value meets every configured level. |
| `warn` | The value is past the `warn` level (or nothing could be observed). The run becomes `completed_with_warnings` (exit 3). |
| `fail` | The value is past the `fail` level. The run becomes `failed_qc` (exit 1); its results stay in the database but are never reused from the cache. |

Each check has a fixed direction, shown as `comparator`: `>=` means higher
values pass (for example `r2_median`), `<=` means lower values pass (for
example `kdeg_max`). See [the output contract](output-contract.md) for the
full status and exit-code table.

## Setting thresholds

Thresholds can be set project-wide in `.nerd/project.toml` and overridden per
config in the workflow block's `qc:` mapping. Each check takes `warn` and/or
`fail`; a few also take a parameter that defines what they observe
(`floor`). A per-config value replaces the project value for the same check
and level. Unknown check names or keys are rejected with a suggestion.

```toml
# .nerd/project.toml -- the numbers below are PLACEHOLDERS, not recommendations.
[qc.probe_timecourse.r2_median]
warn = 0.0   # PLACEHOLDER
fail = 0.0   # PLACEHOLDER

[qc.probe_timecourse.r2_floor_fraction]
floor = 0.0  # PLACEHOLDER: the R^2 a site must reach to count
warn = 0.0   # PLACEHOLDER: minimum fraction of sites at or above floor

[qc.probe_timecourse.sites_best_before_constrained]
warn = 0     # PLACEHOLDER

[qc.mut_count.read_depth_median]
warn = 0     # PLACEHOLDER

[qc.mut_count.below_depth_floor_fraction]
floor = 0    # PLACEHOLDER: the read depth a nucleotide must reach
fail = 0.0   # PLACEHOLDER
```

```yaml
# In a workflow config -- PLACEHOLDER values.
probe_timecourse:
  reaction_groups: [3, 4, 5]
  qc:
    kdeg_max:
      fail: 0.0   # PLACEHOLDER
```

QC thresholds are not part of the cache identity: changing one does not rerun
an identical config with identical inputs. A `failed_qc` run is never reused,
so relaxing a threshold reruns it; to re-judge a reused run under a stricter
threshold, set `force_run: true`.

## Per-run files

Every finished run writes two files into its run directory
(`<label>/<workflow>/<workflow>__cfg-<hash7>/`), and lists them under
`artifacts` as `qc_json` and `report_html`:

- `qc.json`: the checks, the thresholds in force, the counts, observed
  distributions (for example per-round R^2 values) and a per-entity status
  (`entities.rg`, `entities.sample`, `entities.nmr_reaction`, ...). For
  `probe_timecourse` each reaction group also records `round_reached`,
  `round_letter` and `round_counts`.
- `report.html`: one self-contained page with the check table and plots drawn
  as inline SVG: fits over data and residuals for the lowest-R^2 sites of each
  reaction group (`probe_timecourse`), read depth along the construct for each
  sample (`mut_count`), Arrhenius lines or two-state melt curves
  (`tempgrad_fit`) and fitted rate constants by temperature
  (`nmr_kinetic_fit`).

`nerd task show` reads `qc.json` and lists flagged checks; `--json` includes
all checks.

## `nerd status`

`nerd status` prints a matrix of reaction groups by `mut_count`,
`probe_timecourse` and `tempgrad_fit`, followed by the NMR reactions with
their latest fit. Each cell is `✓` (no QC check flagged), `⚠` (flagged by
QC), `✗` (failed or failed QC) or `·` (not run), from the newest finished task
of that step that touched the group. A `probe_timecourse` cell also shows the
most advanced round any site of the group reached with a finite kobs: `C`
(constrained), `G` (global or global profiled) or `F` (free), for example
`✓C` or `⚠G`. `--json` returns the same data, including per-round site counts.

```text
Reaction groups
GROUP  MUT_COUNT  PROBE_TIMECOURSE  TEMPGRAD_FIT
70_3   ✓          ✓C                ·
75_3   ✓          ✓C                ·

NMR reactions
ID  TYPE  TEMP_C  SUBSTRATE  FIT  K          R2      DATA
1   deg   25      none       ✓    0.0002003  1       dms_schwalbe_25C_rep1
```

## Check catalog

### create

| Check | Passes when | Observes |
|---|---|---|
| `group_time_points` | observed >= threshold | Distinct treated reaction times in each reaction group touched by the import. |
| `group_untreated_controls` | observed >= threshold | Untreated (treated = 0) reactions in each reaction group touched by the import. |
| `fastq_missing_or_empty` | observed <= threshold | Local FASTQ files in the import that are missing or 0 bytes. |

### nmr_create

| Check | Passes when | Observes |
|---|---|---|
| `traces_missing` | observed <= threshold | Trace files named in the config that were not registered. |

### drop

| Check | Passes when | Observes |
|---|---|---|
| `samples_not_found` | observed <= threshold | Requested sample names not found in sequencing_samples. |

### mut_count

| Check | Passes when | Observes |
|---|---|---|
| `read_depth_median` | observed >= threshold | Median per-nucleotide read depth of each sample (probe_fmod_values.read_depth). |
| `read_depth_min` | observed >= threshold | Minimum per-nucleotide read depth of each sample. |
| `zero_depth_fraction` | observed <= threshold | Fraction of a sample's nucleotides with read depth 0. |
| `below_depth_floor_fraction` | observed <= threshold | Fraction of a sample's nucleotides with read depth below `floor` (set `floor`; without it nothing is observed). Parameter: `floor`. |
| `untreated_to_treated_rate_ratio` | observed <= threshold | Median untreated mutation rate divided by median treated mutation rate in each reaction group (modrate, latest run per sample). |
| `sequence_mismatches` | observed <= threshold | Profiles skipped because their sequence did not match the construct. |
| `samples_skipped` | observed <= threshold | Requested samples whose results were not ingested. |

### probe_timecourse

| Check | Passes when | Observes |
|---|---|---|
| `round_success_rate` | observed >= threshold | Fraction of a group's sites fitted successfully in a per-site round. |
| `r2_median` | observed >= threshold | Median per-site R^2 in a per-site round. |
| `r2_floor_fraction` | observed >= threshold | Fraction of a round's sites with R^2 >= `floor` (set `floor`; without it nothing is observed). Parameter: `floor`. |
| `global_fit_r2` | observed >= threshold | R^2 of a round's global fit (qc:r2). |
| `kdeg_rel_error` | observed <= threshold | Relative error of the round's global kdeg (log_kdeg_err, the first-order relative error of kdeg). |
| `kdeg_error_missing` | observed <= threshold | 1 when a round produced a global kdeg without a finite error, else 0. |
| `kdeg_max` | observed <= threshold | Largest kdeg (global or per site) produced by a round. |
| `kobs_max` | observed <= threshold | Largest per-site kobs produced by a round. |
| `profiled_kdeg_at_bound` | observed <= threshold | 1 when the profiled round's log_kdeg landed on its search bound, else 0. |
| `sites_skipped_min_points` | observed <= threshold | Sites of a group skipped because they had fewer than min_points time points. |
| `sites_best_before_constrained` | observed <= threshold | Sites of a group whose most advanced finite-kobs fit is not the constrained round (free or global only, or no finite kobs). |
| `engine_failures` | observed <= threshold | Reaction groups whose engine run raised an error. |

### nmr_kinetic_fit

| Check | Passes when | Observes |
|---|---|---|
| `fit_r2` | observed >= threshold | R^2 of each reaction's kinetic fit. |
| `k_rel_error` | observed <= threshold | k_error / |k_value| of each reaction's fit. |
| `fit_failures` | observed <= threshold | Reactions whose fit raised an error. |
| `missing_trace_failures` | observed <= threshold | Reactions that could not be fitted because a trace file was missing. |

### tempgrad_fit

| Check | Passes when | Observes |
|---|---|---|
| `fit_r2` | observed >= threshold | R^2 of each series' fit (for two-state melts, on log k). |
| `ea_rel_error` | observed <= threshold | Activation-energy error / |Ea| of each Arrhenius series. |
| `tm_outside_range_c` | observed <= threshold | Degrees C by which a two-state Tm lies outside the series' measured temperatures (0 when inside). |
| `series_dropped` | observed <= threshold | Series dropped before fitting (too few points or malformed input). |

