# `nerd run tempgrad_fit`

`nerd run tempgrad_fit` performs temperature-gradient analyses (Arrhenius or two-state melt) using the pluggable engines under `pipeline/plugins/tempgrad`. It can consume NMR fits (`data_source: nmr`) or probe timecourse fits (`data_source: probe_tc`) and stores results in `tempgrad_fit_runs`/`tempgrad_fit_params`.

Full key reference: [reference/tempgrad_fit.md](../reference/tempgrad_fit.md) (generated from the spec). The [tempgrad guide](../guides/tempgrad-fit.md) walks through each mode.

```
nerd run tempgrad_fit PATH/TO/config.yaml
nerd run tempgrad_fit PATH/TO/config.yaml --dry-run   # the series it would fit
```

The project database (`.nerd/nerd.sqlite`, found from the config's location) is used unless `--db` is given.

---

## Configuration Layout

```yaml
run:
  label: tempgrad_demo

tempgrad_fit:
  mode: arrhenius                 # or two_state_melt
  data_source: probe_tc           # nmr or probe_tc
  overwrite: true

  filters:
    construct: 4U_wt
    base: A
    temperature_min: 60           # °C; melted temperatures only
    fit_kind: best                # default; or a round such as round3_constrained

  engine_options:
    temperature_unit: c
```

### Key Fields

| Field | Description |
|-------|-------------|
| `mode` | `arrhenius` or `two_state_melt`; picks the default engine (`arrhenius_python`, `two_state_melt`). |
| `data_source` | `nmr` (uses `nmr_fit_runs`) or `probe_tc` (uses `probe_tc_fit_params`). |
| `filters` | Constraints on construct, buffer, base, nt, temperature range, etc. NMR sources use `reaction_type`, `substrate`, `buffer`, `plugin`, `model`. For `probe_tc`, `fit_kind` defaults to `best`: the stored best fit per site (`probe_tc_fit_runs.is_best`, see [db-and-query](db-and-query.md#which-probe-fit-is-best)), so repeated timecourse runs do not add duplicate inputs. Name a round (for example `round3_constrained`) to use only that round's fits. |
| `engine_options` | Checked against the engine's spec: `temperature_unit` (arrhenius engines), `weighted` and `shared_label` (two_state_melt); the R engines pass other keys through to R. |
| `group_by` | probe_tc: fields that split sites into series (`construct`, `buffer`, `probe`, `probe_concentration`, `rt_protocol`, `base`, `valtype`, `nt_id`, `reaction_group`, ...). |
| `overwrite` | Removes existing rows in `tempgrad_fit_runs/tempgrad_fit_params` before inserting new ones. |

For `probe_tc`, grouping happens automatically: reactions are grouped by construct, buffer, probe, probe concentration, and RT protocol unless `group_by` says otherwise. For `two_state_melt`, `filters.melt_threshold_c` keeps only temperatures above the threshold. The old spellings (`temperature_ge`/`temperature_le`, `probe_conc`, `rg_label`, `buffer_name`, `species`, `engine_options.melt_threshold_c`, `use_probe_tc`) are errors that name the replacement.

---

## Supported Data Sources

1. **NMR Arrhenius (`data_source: nmr`)**  
   Pulls completed fits from `nmr_fit_runs`, using `k_value`/`k_error` to produce log-linear fits.

2. **Probe Arrhenius (`data_source: probe_tc`)**  
   Aggregates the derived `kobs = kappa * kdeg` values from `probe_tc` fits on the fly. You can filter by constructs, buffers, bases, reaction-group IDs, etc. Weighted regression uses `log_kobs_err` when available.

3. **Two-state melt (`mode: two_state_melt`)**  
   Fits a two-state melt to probe_tc rates (`model: free_kadd` per series, or `global_kadd` with shared baselines), or to `series` given in the config.

---

## Outputs

- A run record per series in `tempgrad_fit_runs` (fit kind, scope, data source, metadata).
- Tall-format parameters and diagnostics in `tempgrad_fit_params`.
- JSON artifacts under `<output_dir>/<label>/tempgrad_fit_latest/results/tempgrad_result.json`.

---

## Examples

```bash
# NMR degradation Arrhenius (substrate: dms), from the demo project
nerd run tempgrad_fit 03_nmr_arrhenius/tempgrad_deg.yaml

# Probe Arrhenius, melted-only A nucleotides
nerd run tempgrad_fit 06_probe_tempgrad_fit/config.yaml --dry-run
```

After running `tempgrad_fit`, downstream notebooks or reports can summarize activation energies, global slope/intercept, and melt diagnostics directly from the tall-format tables.
