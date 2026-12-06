# `nerd run tempgrad`

`nerd run tempgrad` fits rates across temperatures: an Arrhenius line or a
two-state melt. It takes its points from NMR fits (`data_source: nmr`),
timecourse fits (`data_source: timecourse`), or the mut_count results of
endpoint samples (`data_source: endpoint`), and makes one tempgrad result per
series: one set of conditions measured at several temperatures. Results go to
your results file (`.nerd/results/<netid>.sqlite`).

Full key reference: [reference/tempgrad.md](../reference/tempgrad.md) (generated from the spec). The [tempgrad guide](../guides/tempgrad-fit.md) walks through each mode.

```
nerd run tempgrad PATH/TO/config.yaml
nerd run tempgrad PATH/TO/config.yaml --dry-run   # the series it would fit
```

The experiment is the one that contains the config (or `--experiment DIR`).
`tempgrad_fit` is the 0.2 name; `nerd run tempgrad_fit` is an error that
names `tempgrad`.

---

## Configuration Layout

```yaml
run:
  label: tempgrad_demo

tempgrad:
  mode: arrhenius                 # or two_state_melt
  data_source: timecourse         # nmr, timecourse or endpoint

  filters:
    construct: 4U_wt
    sites: [5, 7, 12]
    temperature_min: 60           # °C; melted temperatures only
    fit_kind: best                # default; or a round such as round3_constrained

  engine_options:
    temperature_unit: c
```

### Key Fields

| Field | Description |
|-------|-------------|
| `data_source` | Required. `nmr` (nmr_kinetic_fit results), `timecourse` (timecourse results; `probe_tc` is the same) or `endpoint` (mut_count results of one temperature-axis reaction group). |
| `mode` | `arrhenius` or `two_state_melt`; picks the default engine (`arrhenius_python`, `two_state_melt`). |
| `engine`, `engine_options` | The engine and its options, checked against the engine's spec: `temperature_unit` (Arrhenius engines), `weighted` and `shared_label` (two_state_melt); the R engines pass other keys through to R. |
| `model` | two_state_melt only: `free_kadd` (per series) or `global_kadd` (shared baselines). |
| `view` | endpoint only: fit the `reactivity` or the `rate` view. |
| `fits` | Several fits of the same series, each with `mode`, `view`, `engine`, `engine_options` and `model`, instead of the single-fit keys. |
| `reaction_groups` | timecourse: the time-axis groups of one series, one per temperature. endpoint: one temperature-axis group. |
| `nmr_reactions` | nmr: the reactions of one series (`nmr_` IDs or kinetic data folders). |
| `filters` | Choose the series when no groups or reactions are named (see below). |
| `uses` | Group, reaction or sample → the result (`res_...`) it uses, instead of its most recent one. |
| `exclude` | endpoint only: samples to leave out. |
| `owner` | Use only this person's upstream results. |
| `metadata` | Free-form notes stored with the series. |
| `force` | Make new result versions even when an identical result exists (skip the cache). |
| `qc` | QC thresholds: check name → `{warn, fail}` (see [QC checks](qc.md)). |

### Filters

| Filter | Applies to | Meaning |
|-------|-------------|---------|
| `reaction_type` | nmr | `deg` or `add`; required when no reactions are named. |
| `substrate` | nmr | The reactions' substrate (`none` for degradation). |
| `buffer` | all | Buffer name, `disp_name` or `buf_` ID (case is ignored when no exact match; an unknown name lists the known ones). |
| `construct`, `probe`, `probe_concentration` (M), `rt_protocol`, `done_by` | timecourse, endpoint | Conditions of the groups to use. |
| `valtypes` | timecourse, endpoint | Value type(s) (default `modrate`). |
| `sites` | timecourse, endpoint | Only these sites. |
| `fit_kind` | timecourse | `best` (default): each site's best fit, see [Which timecourse fit is "best"](db-and-query.md#which-timecourse-fit-is-best). Or a round, such as `round3_constrained`, to use only that round's fits; a group whose chosen result lacks that round is an error (pin a result with it in `uses`). |
| `min_points` | all | Fewest temperatures a curve needs to be fitted (default 3). |
| `temperature_min`, `temperature_max` | all | Temperature range to use, in °C. |

The 0.2 keys are errors that name their replacement. `group_by` is gone:
every set of conditions is its own series, and the filters choose which.
`series` (data typed into the config) is gone too. `filters.base` names
`filters.sites`; `filters.melt_threshold_c` and
`filters.temperature_threshold_c` name `temperature_min`;
`filters.rg_label` and `filters.reaction_group` name
`tempgrad.reaction_groups`; `filters.plugin` and `filters.model` are gone
(choose an NMR fit in `uses`); `overwrite` and `force_run` name `force`.

---

## How series are made

Name the members of one series, and tempgrad fits exactly that series:

```yaml
tempgrad:
  data_source: timecourse
  reaction_groups: ["70_3", "75_3", "80_3"]   # one group per temperature
  fits:
    - mode: arrhenius
    - mode: two_state_melt
      model: free_kadd
  filters:
    sites: [5, 7]
```

Name none, and the filters choose. Every candidate that matches and has a
usable upstream result becomes a point, and candidates that share their
conditions form one series, so one run can make several results:

- **timecourse**: a series shares construct, buffer, probe and its
  concentration, RT protocol and additives. It has one curve per site and
  valtype.
- **nmr**: a series shares reaction type, substrate and its concentration,
  buffer, probe and additives.
- **endpoint**: each matching temperature-axis group is its own series.

A series needs two temperatures or more; one with fewer is skipped and
reported. Each series is named by its key, for example
`timecourse|4U_wt=con_f01ceb25def5e905|buf_schwalbe-bistris|prb_dms@0.0158527M|MRT|-|rep3|70,75,80C`.
The key holds the conditions and the temperatures, so the same conditions over
a different set of temperatures are a different series. The fit settings are
not part of the key: refitting a series makes a new version of it.

---

## Supported Data Sources

1. **NMR Arrhenius (`data_source: nmr`)**  
   Uses each reaction's most recent usable nmr_kinetic_fit result, with its `k` and error, for log-linear fits.

2. **Probe Arrhenius (`data_source: timecourse`)**  
   Uses each group's most recent usable timecourse result and, per site, its best `kobs` (or the round named by `fit_kind`). Weighted regression uses the error of ln(kobs) when available.

3. **Endpoint (`data_source: endpoint`)**  
   Uses the mut_count results of one temperature-axis group whose samples all reacted for one time. It stores two views: the reactivity against temperature, and the rate `-ln(1 - f) / t`. When the group has untreated controls, the control at the same temperature is subtracted first. An endpoint series may store its data without a fit.

4. **Two-state melt (`mode: two_state_melt`)**  
   Fits a two-state melt to the rates (`model: free_kadd` per series, or `global_kadd` with shared baselines).

Each point is a use of the upstream result it came from (role `point:<T> C`);
`v_result_uses` lists them, and `v_tempgrad_points` shows the values.

---

## Outputs

- One tempgrad result per series in your results file: the assembled data and every fit, with parameters and diagnostics.
- `v_tempgrad_fits` shows each series' most recent usable result: `series_key`, `ea_kcal_per_mol`, `slope_k`, `intercept_ln_per_s`, `dh_kcal_per_mol`, `tm_c`, errors and `r2`. `nerd export tempgrad` writes the same rows as CSV.
- `qc.json` and `report.html` in the run directory, `outputs/<label>/tempgrad/tempgrad_<time>__cfg-<hash>/`.

---

## Examples

```bash
# NMR degradation Arrhenius (substrate: none), from the demo experiment
nerd run tempgrad 03_nmr_arrhenius/tempgrad_deg.yaml

# Probe Arrhenius on the melted groups' timecourse fits
nerd run tempgrad 06_probe_tempgrad_fit/config.yaml --dry-run

# Look at the fits
nerd query "SELECT series_key, target_label, ea_kcal_per_mol, r2 FROM v_tempgrad_fits"
```
