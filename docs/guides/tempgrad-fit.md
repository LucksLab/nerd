# Temperature Gradient Fits

`tempgrad_fit` fits rate constants measured at several temperatures. It has two
modes:

- `arrhenius`: a log-linear fit of ln k against 1/T, giving the activation
  energy Ea (kcal/mol) and the intercept.
- `two_state_melt`: a two-state melt of the probe rates, giving ΔH (kcal/mol)
  and Tm (°C).

Energies are reported in kcal/mol. Each config key is listed in the generated
[tempgrad_fit reference](../reference/tempgrad_fit.md); `nerd describe tempgrad_fit`
prints the same list, and `nerd config init tempgrad_fit` writes a commented
starter config.

## Where the series come from

`data_source` picks the input:

| `data_source` | Series built from | Typical upstream step |
|---|---|---|
| `nmr` | completed `nmr_kinetic_fit` runs (one series of k against temperature) | `nmr_kinetic_fit` |
| `probe_tc` | the stored best probe timecourse fit per site, grouped across reaction groups | `probe_timecourse` |
| `manual` (default) | only the `series` listed in the config | none |

A `series` list in the config always takes precedence: when it gives any
usable series, the database is not read.

Before running, check the selection with:

```
nerd run tempgrad_fit config.yaml --dry-run
```

It prints each series with its point count and temperatures, plus any series
that would be dropped and why, without writing anything.

## Arrhenius from NMR fits

```yaml
run:
  label: nmr_arrhenius

tempgrad_fit:
  mode: arrhenius
  engine: arrhenius_python
  data_source: nmr
  filters:
    reaction_type: deg          # deg or add
    substrate: dms              # the fit species or the reaction substrate
    buffer: Schwalbe_bistris    # buffer name or disp_name
  engine_options:
    temperature_unit: c
```

NMR filters are `reaction_type`, `substrate`, `buffer`, `plugin` and `model`.
Rates with a reported error weight the fit by their relative error.

## Arrhenius from probe timecourse fits

```yaml
run:
  label: probe_arrhenius

tempgrad_fit:
  mode: arrhenius
  data_source: probe_tc
  filters:
    construct: 4U_wt
    buffer: pH6.5_A
    probe: dms
    base: A
    temperature_min: 60         # °C
    fit_kind: best              # default; or a round name such as round3_constrained
  group_by: [construct, buffer, probe, probe_concentration, rt_protocol]
```

Sites are pooled into one series per combination of the `group_by` fields
(the default is the list above), so the demo config gives one series with the
points of every A site at 70, 75 and 80 °C. `filters` narrow the sites: `construct`,
`buffer` (or `construct_id`, `buffer_id`), `probe`, `probe_concentration`,
`rt_protocol`, `reaction_group`, `valtype`, `base`, `nt_id`,
`temperature_min`/`temperature_max` and `min_points` (default 3).
`fit_kind: best` reads the stored best fit per site; see
[Database and query](../cli/db-and-query.md) for the best-fit rule.

## Two-state melt

```yaml
run:
  label: melt

tempgrad_fit:
  mode: two_state_melt
  data_source: probe_tc
  model: free_kadd              # or global_kadd (shared baseline)
  filters:
    construct: 4U_wt
    melt_threshold_c: 45        # only temperatures above this
    min_points: 2
  engine_options:
    weighted: true
```

`global_kadd` shares the baseline parameters across series; name them with
`engine_options.shared_label`. `fit_name` labels the fit so a later run can
start from it with `seed_from_fit`. `outliers` excludes reaction groups,
nucleotides or `rg_id:nt_id` pairs.

## Series in the config

```yaml
run:
  label: manual

tempgrad_fit:
  mode: arrhenius
  series:
    - series_id: my_rates
      temperature_c: [25, 37, 45, 52]
      rates: [0.0003, 0.0008, 0.0017, 0.0036]
      rate_errors: [0.00001, 0.00002, 0.00004, 0.0001]
```

Two-state series use `responses` and `response_errors`. `temperature_unit`
(on the block or the series) may be `c` or `k`.

## Engines

| Engine | Mode | Notes |
|---|---|---|
| `arrhenius_python` | arrhenius | Default; option `temperature_unit`. |
| `arrhenius_r` | arrhenius | R runner; `rscript_bin`, `script_path`, `keep_tmp_dir`; other keys pass through to R. |
| `arrhenius_r_bayesian` | arrhenius | brms; settings under `bayes`, or `bayes_*` keys. |
| `two_state_melt` | two_state_melt | Default; options `weighted`, `shared_label`. |

See [engines](../reference/engines.md) for every option. Unknown option keys
are errors.

## Outputs

- One `tempgrad_fit_runs` row per fitted series, with parameters in
  `tempgrad_fit_params`.
- The view `v_tempgrad_fits` has one row per fit with `ea_kcal_per_mol`,
  `dh_kcal_per_mol`, `tm_c`, slope, intercept and their errors:

  ```
  nerd query "SELECT target_label, ea_kcal_per_mol, ea_err_kcal_per_mol FROM v_tempgrad_fits"
  ```

- `qc.json` and `report.html` in the run directory, with the checks
  `fit_r2`, `ea_rel_error`, `tm_outside_range_c` and `series_dropped`.
