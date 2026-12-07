# Fit temperature series

This page fits rate constants measured at several temperatures, in one of
two modes:

- `arrhenius`: a line through ln k against 1/T, giving the activation
  energy Ea (kcal/mol).
- `two_state_melt`: a two-state melt of the probe rates, giving ΔH (kcal/mol)
  and Tm (°C).

Each series gets one tempgrad result. For the models and how series are
formed, see [Temperature-series models](../concepts/tempgrad-models.md).

Before you start, fit the upstream step: [timecourses](timecourse.md),
[NMR kinetics](nmr-kinetics.md), or for endpoint series only
[mutation counts](mut-count.md). In the web app, the **Series fit** tab runs
the same fits; the Terminal steps below use a config file, which
`nerd config init tempgrad -o configs/tempgrad.yaml` starts for you.

## Choose the series

A series is one set of conditions measured at several temperatures, and each
series is one tempgrad result. `data_source` picks the input:

| `data_source` | Points from | Typical upstream step |
|---|---|---|
| `nmr` | each reaction's most recent usable `nmr_kinetic_fit` result (k against temperature) | `nmr_kinetic_fit` |
| `timecourse` | each reaction group's most recent usable timecourse result: the best kobs per site, one group per temperature | `timecourse` |
| `endpoint` | the mut_count results of one temperature-axis reaction group reacted for one fixed time | `mut_count` |

Name the members of one series (`reaction_groups`, or `nmr_reactions`) and
tempgrad fits exactly that series. Name none, and `filters` choose: every
candidate that matches becomes a point, and candidates that share their
conditions form one series, so one run can make several results. Pin a
member to a particular upstream result with `uses` (group, reaction or
sample → `res_...`).

Before running, check the selection with:

```bash
nerd run tempgrad configs/tempgrad.yaml --dry-run
```

It prints each series key with its point and curve counts, and any series
that would be skipped and why, without writing anything.

## Arrhenius from NMR fits

```yaml
run:
  label: nmr_arrhenius

tempgrad:
  mode: arrhenius
  engine: arrhenius_python
  data_source: nmr
  filters:
    reaction_type: deg          # deg or add
    substrate: none             # degradation reactions have no substrate
    buffer: Schwalbe_bistris    # buffer name or disp_name
  engine_options:
    temperature_unit: c
```

NMR filters are `reaction_type` (required when no reactions are named),
`substrate` and `buffer`. A series shares the reaction type, substrate and
its concentration, buffer, probe and additives. Rates weight the fit by the
error of ln k when every point has an error. Every nmr_kinetic_fit result of a
reaction is a candidate; to use a particular one, name it in `uses`.

## Arrhenius from timecourse fits

```yaml
run:
  label: probe_arrhenius

tempgrad:
  mode: arrhenius
  data_source: timecourse
  filters:
    construct: 4U_wt
    buffer: pH6.5_A
    probe: dms
    sites: [7, 8, 12]
    temperature_min: 60         # °C
    fit_kind: best              # default; or a round name such as round3_constrained
```

Groups that share construct, buffer, probe and its concentration, RT protocol
and additives form one series, with one curve per site and valtype. The demo
config gives one series with the points of every site at 70, 75 and 80 °C.
`filters` narrow the groups and sites: `construct`, `buffer`, `probe`,
`probe_concentration`, `rt_protocol`, `done_by`, `valtypes`, `sites`,
`temperature_min`/`temperature_max` and `min_points` (default 3).
`fit_kind: best` reads the stored best fit per site; see
[Stores, status and queries](../cli/db-and-query.md#which-timecourse-fit-is-best)
for the best-fit rule.

## Two-state melt

```yaml
run:
  label: melt

tempgrad:
  mode: two_state_melt
  data_source: timecourse
  model: free_kadd              # or global_kadd (shared baseline)
  filters:
    construct: 4U_wt
    temperature_min: 45         # only these temperatures and above
    min_points: 2
  engine_options:
    weighted: true
```

`global_kadd` shares the baseline parameters across series; name them with
`engine_options.shared_label`.

## Several fits of one series

`fits` runs more than one engine on the same series:

```yaml
run:
  label: tc_both

tempgrad:
  data_source: timecourse
  reaction_groups: ["70_3", "75_3", "80_3"]   # one group per temperature
  fits:
    - mode: arrhenius
    - mode: two_state_melt
      model: free_kadd
```

## Endpoint series

An endpoint series uses the samples of one reaction group that varies
temperature, all reacted for one time. It stores two views, the reactivity
against temperature and the rate `-ln(1 - f) / t`; name the one to fit with
`view`. Untreated controls are subtracted first. `exclude` leaves samples out:

```yaml
run:
  label: endpoint_melt

tempgrad:
  data_source: endpoint
  reaction_groups: ["melt_1"]
  exclude: [sample_52c_rep2]
  mode: arrhenius
  view: rate
```

## Choose an engine

`mode` picks the default engine (`arrhenius_python`, `two_state_melt`). For
Arrhenius fits, `arrhenius_r` runs the fit in R and `arrhenius_r_bayesian`
fits it with brms; set `engine:` and its `engine_options`. Each engine's
options are in [Engines](../reference/engines.md).

## Review the fits

- One tempgrad result per series in your results file, with the assembled
  points, every fit and its parameters. Refitting a series with other
  settings makes a new version; `--force` makes one even when nothing
  changed. Pin a point to a particular upstream result with `uses`.
- The view `v_tempgrad_fits` has one row per fit with `series_key`,
  `ea_kcal_per_mol`, `dh_kcal_per_mol`, `tm_c`, slope, intercept and their
  errors; `v_tempgrad_points` has the points:

  ```
  nerd query "SELECT series_key, target_label, ea_kcal_per_mol, ea_err_kcal_per_mol FROM v_tempgrad_fits"
  ```

  `nerd export tempgrad --all` writes the fits as CSV.

- `qc.json` and `report.html` in the run directory, with the checks
  `fit_r2`, `ea_rel_error`, `tm_outside_range_c` and `series_dropped`.

**Reference:** [tempgrad](../cli/tempgrad.md) (filters, how series are
keyed), [tempgrad keys](../reference/tempgrad.md).
