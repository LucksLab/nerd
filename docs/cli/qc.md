# QC checks

Every run reports named quality checks, so "completed" means the results can
be trusted, not only that the code finished. Each check records what nerd
observed, the item it describes (a reaction group and round, a sample, an NMR
reaction, a tempgrad series) and, when you set one, the threshold.

**No check a run observes ships with a threshold.** Until you configure one,
a check reports its observed value with status `not_configured` and never
changes the run's status. Selection options such as
`global_filters.r2_threshold` or `min_points` choose which data are fitted;
they are not QC thresholds. The exception is the five
[review thresholds](#review-thresholds), which the web review uses and no run
observes.

## Statuses

| Check status | Meaning |
|---|---|
| `not_configured` | No threshold is set; the observed value is reported only. |
| `pass` | The observed value meets every configured level. |
| `warn` | The value is past the `warn` level (or nothing could be observed). The run becomes `completed_with_warnings` (exit 3). |
| `fail` | The value is past the `fail` level. The run becomes `failed_qc` (exit 1); its results are kept in your results file with status `failed_qc`, and reads skip them. |

Each check has a fixed direction, shown as `comparator`: `>=` means higher
values pass (for example `r2_median`), `<=` means lower values pass (for
example `kdeg_max`). See [the output contract](output-contract.md) for the
full status and exit-code table.

## Setting thresholds

Thresholds can be set lab-wide in `lab.toml`, experiment-wide in
`.nerd/experiment.toml`, and per config in the workflow block's `qc:` mapping.
Each check takes `warn` and/or `fail`; a few also take a parameter that
defines what they observe (`floor`). An experiment's entry for a check replaces
the lab's; a per-config value replaces the experiment value for the same check
and level. Unknown check names or keys are rejected with a suggestion, and
the 0.2 workflow names (`[qc.probe_timecourse]`, `[qc.tempgrad_fit]`) are
errors that name `timecourse` and `tempgrad`.

```toml
# .nerd/experiment.toml -- the numbers below are PLACEHOLDERS, not recommendations.
[qc.timecourse.r2_median]
warn = 0.0   # PLACEHOLDER
fail = 0.0   # PLACEHOLDER

[qc.timecourse.r2_floor_fraction]
floor = 0.0  # PLACEHOLDER: the R^2 a site must reach to count
warn = 0.0   # PLACEHOLDER: minimum fraction of sites at or above floor

[qc.timecourse.sites_best_before_constrained]
warn = 0     # PLACEHOLDER

[qc.mut_count.read_depth_median]
warn = 0     # PLACEHOLDER

[qc.mut_count.below_depth_floor_fraction]
floor = 0    # PLACEHOLDER: the read depth a nucleotide must reach
fail = 0.0   # PLACEHOLDER
```

```yaml
# In a workflow config -- PLACEHOLDER values.
timecourse:
  reaction_groups: ["70_3", "75_3", "80_3"]
  qc:
    kdeg_max:
      fail: 0.0   # PLACEHOLDER
```

QC thresholds are not part of the cache identity: changing one does not rerun
an identical config with identical inputs. That holds for a `failed_qc`
result too: rerunning the same config is a cache hit (`cached`). To re-judge
a result under a new threshold, stricter or relaxed, set `force: true`; the
run makes a new version.

## Review thresholds

The web review (`nerd ui`) judges a timecourse result with five checks that
no run observes, so they never change a result's status; they colour the
k_deg card and choose the suggested outliers. They are the only checks with
packaged defaults (D4), and `nerd lab init` writes them into `lab.toml`:

```toml
[qc.timecourse.residual_outlier_sd]
warn = 3.0    # PLACEHOLDER until Edric supplies the outlier threshold

[qc.timecourse.kdeg_ci95_rel]
warn = 0.3    # 95% interval of the global k_deg wider than +-30 %

[qc.timecourse.global_sites_fraction]
warn = 0.5    # fewer than half of the group's sites in the global fit

[qc.timecourse.global_chi2_red]
warn = 1.5    # reduced chi-squared of the global fit above 1.5

[qc.timecourse.kdeg_reference_fold]
warn = 2.0    # global k_deg outside 0.5-2x of the chosen k_deg reference
```

Each threshold the review shows says where it came from: `experiment`
(`.nerd/experiment.toml`), `lab` (`lab.toml`) or `default` (nerd's packaged
number, when neither sets the check). As with every check, an experiment's
table replaces the lab's for that check. `nerd settings where
qc.timecourse.kdeg_ci95_rel.warn` reports the same source.

- `residual_outlier_sd` is a **placeholder**: 3 residual SDs stands in until
  Edric revises it. A point whose residual is larger is suggested, never
  dropped on its own.
- `global_chi2_red` reads `qc:chi2_red`, which the global rounds record: the
  round's residual variance divided by the free round's pooled residual
  variance over the same sites. The fits are unweighted, so a plain
  SSE/dof would be in fmod units; this ratio is about 1 when one k_deg fits
  as well as a k_deg per site.
- `kdeg_reference_fold` is only observed once the person has chosen a k_deg
  reference (a `kdeg_seed` use); nerd never picks one.

## Per-run files

Every finished run writes two files into its run directory
(`outputs/<label>/<workflow>/<workflow>_<time>__cfg-<hash7>/`), and lists
them under `artifacts` as `qc_json` and `report_html`:

- `qc.json`: the task ID, the checks, the thresholds in force, the counts,
  observed distributions and a per-entity status (`entities.reaction_group`,
  `entities.sample`, `entities.nmr_reaction`, `entities.series`), each with
  its `result_id`, result `status`, `qc_status` and whether it was `cached`.
- `report.html`: one self-contained page with the check table and plots drawn
  as inline SVG: fits over data and residuals for the lowest-R^2 sites of each
  reaction group (`timecourse`), read depth along the construct for each
  sample (`mut_count`), Arrhenius lines or two-state melt curves
  (`tempgrad`) and fitted rate constants by temperature
  (`nmr_kinetic_fit`).

Each result also keeps its own checks, so `v_results` shows `qc_warn` and
`qc_fail` per result.

`nerd task show` reads `qc.json` and lists flagged checks; `--json` includes
all checks.

## `nerd status`

`nerd status` prints a matrix of reaction groups by `mut_count`,
`timecourse` and `tempgrad`, followed by the NMR reactions with their fit.
Each cell shows its review progress: `✓` (accepted), `●` (ran, waiting for a
verdict), `⚠` (ran with warnings), `◐` (partial), `…` (running), `✗`
(failed, nothing usable), `·` (not run) or `⊘` (excluded). A mut_count result
that completed with no QC warning counts as accepted; a warning needs someone
to accept it. A `timecourse` cell also shows the most advanced round its fits
reached: `C` (constrained), `G` (global or global profiled) or `F` (free), for
example `●C` or `✓G`, and `*` when it is stale. `--json` returns the same
data. See [Stores, status and queries](db-and-query.md) for the full legend.

```text
Reaction groups
group ┃ varies ┃ temp °C ┃ mut_count ┃ timecourse ┃ tempgrad ┃ latest
70_3  │ time   │ 70      │ ✓ 7/7     │ ✓C         │ ●        │ abc123 v1
75_3  │ time   │ 75      │ ✓ 7/7     │ ●C         │ ●        │ abc123 v1

NMR reactions
reaction      ┃ type ┃ temp °C ┃ fit ┃ k         ┃ units   ┃ r2     ┃ tempgrad ┃ latest
ATP_20C_rep1  │ add  │ 20      │ ●   │ 0.0008566 │ 1/(M·s) │ 0.9937 │ ●        │ abc123 v1
```

## Check catalog

### create

| Check | Passes when | Observes |
|---|---|---|
| `group_time_points` | observed >= threshold | Distinct treated reaction times in each reaction group touched by the import. |
| `group_untreated_controls` | observed >= threshold | Untreated (treated = 0) reactions in each reaction group touched by the import. |
| `fastq_missing_or_empty` | observed <= threshold | Local FASTQ files in the import that are missing or 0 bytes. |

### mut_count

| Check | Passes when | Observes |
|---|---|---|
| `read_depth_median` | observed >= threshold | Median per-site read depth of each sample (mut_count_values.read_depth). |
| `read_depth_min` | observed >= threshold | Minimum per-nucleotide read depth of each sample. |
| `zero_depth_fraction` | observed <= threshold | Fraction of a sample's nucleotides with read depth 0. |
| `below_depth_floor_fraction` | observed <= threshold | Fraction of a sample's nucleotides with read depth below `floor` (set `floor`; without it nothing is observed). Parameter: `floor`. |
| `untreated_to_treated_rate_ratio` | observed <= threshold | Median untreated mutation rate divided by median treated mutation rate in each reaction group (modrate, latest run per sample). |
| `sequence_mismatches` | observed <= threshold | Profiles skipped because their sequence did not match the construct. |
| `samples_skipped` | observed <= threshold | Requested samples whose results were not ingested. |

### timecourse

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
| `residual_outlier_sd` | observed <= threshold | Review: absolute residual of one point, in residual SDs of its group's fit; a point past `warn` is suggested as an outlier (S4). Default: warn 3 (placeholder). |
| `kdeg_ci95_rel` | observed <= threshold | Review: half-width of the global kdeg's 95% interval relative to kdeg (1.96 x log_kdeg_err). Default: warn 0.3. |
| `global_sites_fraction` | observed >= threshold | Review: fraction of the group's sites the global round fitted (qc:n_sites / qc:n_sites_total). Default: warn 0.5. |
| `global_chi2_red` | observed <= threshold | Review: reduced chi-squared of the global round over the free round's pooled residual variance (qc:chi2_red; ~1 when one kdeg fits every site). Default: warn 1.5. |
| `kdeg_reference_fold` | observed <= threshold | Review: fold difference between the global kdeg and the reference chosen as its kdeg_seed (max(r, 1/r); 2 means outside 0.5-2x). Default: warn 2. |

### nmr_kinetic_fit

| Check | Passes when | Observes |
|---|---|---|
| `fit_r2` | observed >= threshold | R^2 of each reaction's kinetic fit. |
| `k_rel_error` | observed <= threshold | k_error / |k_value| of each reaction's fit. |
| `fit_failures` | observed <= threshold | Reactions whose fit raised an error. |
| `missing_trace_failures` | observed <= threshold | Reactions that could not be fitted because a trace file was missing. |

### tempgrad

| Check | Passes when | Observes |
|---|---|---|
| `fit_r2` | observed >= threshold | R^2 of each series' fit (for two-state melts, on log k). |
| `ea_rel_error` | observed <= threshold | Activation-energy error / |Ea| of each Arrhenius series. |
| `tm_outside_range_c` | observed <= threshold | Degrees C by which a two-state Tm lies outside the series' measured temperatures (0 when inside). |
| `series_dropped` | observed <= threshold | Series dropped before fitting (too few points or malformed input). |

