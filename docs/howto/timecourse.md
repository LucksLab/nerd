# Fit timecourses

This page fits each reaction group that varies time, reviews the fits,
refits where needed, and accepts the version you trust. Each group gets one
timecourse result: a k<sub>obs</sub> per site, with the shared
k<sub>deg</sub>. For the kinetic model and why the fit runs in rounds, see
[Timecourse model](../concepts/timecourse-model.md).

Before you start: [the samples are counted](mut-count.md). The fits are
quick and run on your own computer.

## 1. Fit

**Web app.** Open **Group fit**, click **Not run**, tick the groups and
click **Run group fit…**. Choose **This computer**, change any fit setting
for this run, and click **Run**. A group's page shows the result as soon as
it is done.

**Terminal.**

```bash
nerd run timecourse --missing --dry-run
nerd run timecourse --missing
```

`--missing` fits every group without a timecourse result yet;
`--groups 70_3,75_3` names groups instead. `--dry-run` shows, per group, the
samples and sites it would fit and where each setting comes from.

## How the fit runs

For each group, nerd takes each sample's most recent usable mut_count result
(from anyone) and the reaction times from the import, then fits every site
in three rounds:

1. **Free** (`round1_free`): each site alone, giving its κ, k<sub>deg</sub>
   and baseline.
2. **Global** (`round2_global`): one k<sub>deg</sub> for the whole group, from
   the free fits that pass `global_selection` and `global_filters` (for
   example only A and C sites with R² ≥ 0.75; with neither set, every site
   with a free fit; your lab's defaults may set them).
   `round2_global_profiled` searches ln k<sub>deg</sub> instead, which is
   more robust for groups with many sites.
3. **Constrained** (`round3_constrained`): every site again, with
   k<sub>deg</sub> fixed at the global value.

Each site's **best fit** is the one from the latest round that gave a finite
k<sub>obs</sub>; that is the fit the web app, `v_timecourse_rates`, exports
and temperature series use. When a site's best fit stopped before the
constrained round, `best_round` says where and `round_note` says why.

The settings you are most likely to change (`nerd defaults show timecourse`
lists them all; `--set KEY=VALUE` changes one for a run):

| Setting | What it does |
|---|---|
| `rounds` | Which rounds to run, for example `[round1_free, round2_global_profiled, round3_constrained]`. |
| `valtype` | The value fitted: `modrate` (default), `GAmodrate`, or a list. |
| `min_points` | Skip sites with fewer time points (default 3). |
| `engine_options.global_filters.r2_threshold` | How good a free fit must be to inform the global k<sub>deg</sub>. Lower it for noisy data. |
| `engine_options.global_selection` | Which bases inform the global round: `ac_only`, `acg_only` or `all`. |
| `engine_options.initial_kdeg` | A starting k<sub>deg</sub> when you know it roughly. |
| `kdeg_seed` | Seed k<sub>deg</sub> from another result: a timecourse, an NMR degradation fit, or an Arrhenius fit at this temperature. |
| `engine` | `python_baseline` (default) or `r_integration`. |

Every key is in the [timecourse keys](../reference/timecourse.md) and the
[engine options](../reference/engines.md). A config file keeps a set of
choices: `nerd config init timecourse -o configs/timecourse.yaml`.

## 2. Review

**Web app.** Each group page walks through **Check › Drop › Re-fit ›
Accept**:

- **Check:** the QC line, the k<sub>deg</sub> checks and any suggested
  outliers; the residual grid shows every site at every time point.
- **Drop:** click a time point in the residual grid to drop it at every
  site, or a cell to drop one point.
- **Re-fit:** **Re-fit without them** makes a new version; "What changed"
  compares it with the one before.
- **Accept:** marks the version you trust. Accepted results are the ones the
  Interpret view and series fits use. **Next to review** moves on.

**Task history** (in the menu under your name, bottom left) lists every accept, drop and re-fit.

**Terminal.**

```bash
nerd status                                  # each group's round reached (C, G or F)
nerd results list --step timecourse
nerd results show <result-id>                # settings, uses, QC, run directory
```

The run directory's `report.html` plots the fits over the data for the
lowest-R² sites of each group. The checks are in
[QC checks](../cli/qc.md#timecourse).

## 3. Refit

A refit makes a new version of the group's result; the old one stays.

```bash
# leave a sample out of the group
nerd run timecourse --groups 70_3 --exclude 018-fourU-WT-70c-a-6-p

# fit one sample's older count instead of its most recent
nerd run timecourse --groups 70_3 --uses 016-fourU-WT-70c-a-4-p=res_01a248b26db374d1a972a8fe9ca01c7c

# drop single points: [GROUP:]SAMPLE:SITE_BASE:VALTYPE
nerd run timecourse --groups 70_3 --set 'outliers=["70_3:015-fourU-WT-70c-a-3-p:7_A:modrate"]'

# change a setting
nerd run timecourse --groups 70_3 --set engine_options.global_filters.r2_threshold=0.6
```

A sample dropped from fits on the Mutation count page is excluded the same
way. Running the same settings on unchanged inputs is a cache hit;
`--force` makes a new version anyway. When a sample gets a newer count,
`nerd status` marks the group's fit stale (`*`) until you fit it again.

## 4. Accept

```bash
nerd results pick <result-id>      # the version you trust
nerd results reject <result-id>    # the version before becomes current
nerd results unpick <result-id>
```

A pick in the Terminal is an Accept in the web app, and the reverse. You can
pick only your own results. See
[Results and versions](../concepts/results.md).

## Read the fits

```bash
nerd query "SELECT rg_label, site, base, kobs_per_s, kdeg_per_s, r2, best_round
            FROM v_timecourse_rates ORDER BY rg_label, site"
nerd export timecourse --all -o timecourse.csv
```

Next: [Fit temperature series](tempgrad.md), or
[Query and export results](query-export.md).
