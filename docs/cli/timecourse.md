# `nerd run timecourse`

`nerd run timecourse` fits chemical probing timecourses from mut_count
results. It makes one timecourse result per reaction group that varies time,
with per-site parameters from each round it runs (free fits, a global kdeg
fit, constrained refits). Results go to your results file
(`.nerd/results/<netid>.sqlite`); each run directory holds `qc.json` and
`report.html`.

Full key reference: [reference/timecourse.md](../reference/timecourse.md) (generated from the spec).

```
nerd run timecourse PATH/TO/config.yaml
nerd run timecourse PATH/TO/config.yaml --dry-run   # groups, samples and sites it would fit
```

The experiment is the one that contains the config (or `--experiment DIR`).
`probe_timecourse` is the 0.2 name; `nerd run probe_timecourse` is an error
that names `timecourse`.

---

## Configuration Layout

```yaml
run:
  label: tc_demo

timecourse:
  engine: python_baseline
  rounds:
    - round1_free
    - round2_global
    - round3_constrained
  reaction_groups: ["70_3", "75_3"]   # labels or grp_ IDs; quote labels like 70_3
  valtype:
    - modrate
    - GAmodrate
  min_points: 3

  engine_options:
    global_selection: ac_only
    global_filters:
      r2_threshold: 0.75
    initial_kdeg: 0.0025
```

Quote labels such as `"70_3"`: YAML reads `70_3` as the number 703.

### Key Fields

| Field | Description |
|-------|-------------|
| `engine` | Timecourse engine (`python_baseline` is the default; `r_integration` runs the R/NLME backend). |
| `rounds` | Rounds to run, in order: `round1_free`, `round2_global` (or `round2_global_profiled`), `round3_constrained`. Default: all three, with `round2_global`. |
| `reaction_groups` | Reaction groups (labels or `grp_` IDs) to fit; or set `missing_only: true`. |
| `missing_only` | Only groups without a timecourse result yet: a usable one, or one a running task is making. Without `reaction_groups`, every time-axis group is considered. |
| `valtype` | Which value type(s) to fit (default `modrate`). A string for one, or a list such as `[modrate, GAmodrate]`. |
| `sites` | Only these sites, as the construct's `nt_info` numbers them. |
| `min_points` | Skip sites with fewer time points (default 3). |
| `exclude` | Samples (names or `smp_` IDs) to leave out of their groups. |
| `uses` | Sample → the mut_count result (`res_...`) it uses, instead of its most recent one. |
| `owner` | Use only this person's mut_count results. |
| `outliers` | Points to leave out, as `[GROUP:]SAMPLE:SITE_BASE:VALTYPE`, for example `sample_t3:42_A:modrate`. |
| `rt_protocol`, `done_by` | Keep only samples with these RT protocols or done by these people; the other samples of a group are excluded. |
| `force` | Make new result versions even when an identical result exists (skip the cache). |
| `engine_options` | Engine options, checked against the engine's spec: `initial_kdeg`/`initial_log_kdeg`, `constrained_kdeg`/`constrained_log_kdeg`, `global_selection`, `global_filters`, `initialize_kdeg_arrhenius`, and (python_baseline) the `global_profiled_bounds*` keys. |
| `global_metadata` | Free-form notes stored with each fit (analyst, notes). Engine settings placed here are errors that name `engine_options`. |
| `qc` | QC thresholds: check name → `{warn, fail}` (see [QC checks](qc.md)). |

The 0.2 keys are errors that name their replacement: `rg_ids`,
`reaction_group` and the like name `reaction_groups`; `RT_protocol` names
`rt_protocol`; `nt_ids` names `sites`; `overwrite` and `force_run` name
`force`. `include_dropped_samples` and `fmod_run_id` are gone; use `exclude`
and `uses`. See the demo configs under `demo_folder/05_probe_tc_kinetics/`.

---

## Which counts a group uses

For every sample of a group, the timecourse uses the most recent completed
mut_count result for that sample, from anyone (across every results file).
Narrow or override that choice in the config:

```yaml
timecourse:
  reaction_groups: ["70_3"]
  exclude: [018-fourU-WT-70c-a-6-p]            # leave this sample out
  uses:
    016-fourU-WT-70c-a-4-p: res_01a248b26db374d1a972a8fe9ca01c7c   # this count, not the latest
  outliers: ["70_3:015-fourU-WT-70c-a-3-p:7_A:modrate"]          # one point
```

Each result records what it used: one use per sample with the mut_count
result it took, and a use with role `excluded` for each sample left out
(`v_result_uses` lists them). 0.2's `drop` workflow is gone; `exclude` replaces
it, and a sample not named there is fitted. `--dry-run` shows, per group, how
many samples it would fit and how many are excluded.

Running the same config again with unchanged inputs is a cache hit. When a
sample gets a newer mut_count result, the next run makes a new timecourse
version; `nerd status` marks the old one stale (`*`) meanwhile.

---

## Workflow Overview

1. **Round 1 (`round1_free`)** – independent per-site fits of κ, k_deg, and f_mod0; k_obs is derived as κ × k_deg.
2. **Round 2 (`round2_global`)** – a global k_deg from filtered sites (A/C only, R² threshold, etc.). `round2_global_profiled` does the same with a one-dimensional search over ln(k_deg), which is more robust for groups with many sites.
3. **Round 3 (`round3_constrained`)** – refit each site with k_deg fixed from round 2 (or from `constrained_kdeg`).

You can run any subset of rounds depending on the goal (e.g., only free fits by listing `round1_free`).

---

## Outputs

- One timecourse result per group in your results file: a fit per site and round (`timecourse_fits`) with its parameters (`timecourse_params`).
- For each site and valtype, one fit is marked best: the most advanced round with a finite `kobs`. See [Which timecourse fit is "best"](db-and-query.md#which-timecourse-fit-is-best).
- `v_timecourse_rates` shows the best fit of each group's most recent usable result, with units in the column names (`kobs_per_s`, `kdeg_per_s`); `nerd export timecourse` writes the same rows as CSV.
- `qc.json` and `report.html` in the run directory, `outputs/<label>/timecourse/timecourse_<time>__cfg-<hash>/`.

---

## Examples

```bash
# Full three-round fit for the demo's reaction groups
nerd run timecourse 05_probe_tc_kinetics/config.yaml

# The same with the profiled global round
nerd run timecourse 05_probe_tc_kinetics/config_profiled.yaml

# Look at the fits
nerd query "SELECT rg_label, site, base, kobs_per_s, best_round FROM v_timecourse_rates"
```

Once fits are completed, `tempgrad` with `data_source: timecourse` uses them
for Arrhenius or melt analysis.

## Select pending reaction groups

```yaml
timecourse:
  missing_only: true
  # Optional: only consider these reaction groups.
  reaction_groups: ["70_3", "my-group"]
```

`missing_only: true` skips a group that already has a timecourse result from
anyone (or from `owner`), whatever its engine or rounds. Omit it to fit the
named groups again; an identical config with unchanged inputs is still a
cache hit unless you set `force: true`.

With no `reaction_groups` named, a group that cannot be fitted yet (for
example, one with a sample that has no mut_count result) is skipped and
reported, and the other groups are fitted. A named group that cannot be
fitted is an error. A group whose every round is skipped is recorded as a
failed result, so the same config tries it again.

Detached submissions (`--detach`) plan one task per selected reaction group.
Timecourse fitting runs in the submitting process; these tasks do not launch
parallel Slurm jobs.
