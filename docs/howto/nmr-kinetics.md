# Fit NMR kinetics

This page imports NMR reactions with their peak-integral traces and fits
their rate constants. nerd fits two kinds of reaction:

- **Degradation** (`deg`): probe in buffer, no nucleotide. Gives the probe's
  k<sub>deg</sub>.
- **Adduction** (`add`): probe with a nucleotide triphosphate. Gives
  k<sub>add</sub> (and k<sub>deg</sub>).

Each reaction gets one nmr_kinetic_fit result. For the models behind each
fit, see [NMR kinetics models](../concepts/nmr-models.md). These steps run in
the Terminal; the demo experiment's `01_create_samples/configs/` and
`02_nmr_kinetics/` hold working examples.

## 1. Prepare the traces

Integrate the peaks you follow (for example DMS near 4 ppm, the NTP C8 near
8 ppm) at each time point and save each trace as a CSV:

```csv
time,peak_integral
0,0.98
10,0.91
...
```

For adduction traces the integral column is `peak`. A degradation reaction
needs one `decay_trace`; an adduction reaction needs a `peak_trace` (the NTP
reporter) and a `dms_trace`. Traces of one reaction should share their time
points; extra rows in one trace are dropped.

## 2. Import the reactions

Describe each reaction in the `nmr_create:` block of a config. Paths are
relative to the config file:

```yaml
run:
  label: nmr_create_deg

nmr_create:
  reactions:
    - reaction_type: deg
      temperature: 25
      replicate: 1
      probe: dms
      probe_conc: 0.01585          # M
      probe_solvent: etoh
      buffer: Schwalbe_bistris
      substrate: none
      substrate_conc: 0
      num_scans: 64
      time_per_read: 5             # min
      total_kinetic_reads: 96
      total_kinetic_time: 28800    # s
      nmr_machine: A600
      kinetic_data_dir: ../demo_data/nmr_degradation_data/dms_schwalbe_25C_rep1
      trace_files:
        decay_trace: ../demo_data/nmr_degradation_data/dms_schwalbe_25C_rep1.csv
```

`reactions:` may also name a CSV sheet with one reaction per row. Then, as
the experiment owner:

```bash
nerd create nmr configs/nmr_deg.yaml --dry-run
nerd create nmr configs/nmr_deg.yaml
```

`nerd status` lists the imported reactions under "NMR reactions".

## 3. Fit

Degradation:

```yaml
run:
  label: water_deg

nmr_kinetic_fit:
  fit_type: degradation
  plugin: lmfit_deg
  species: dms
  # nmr_reactions: [dms_schwalbe_25C_rep1]   # default: every deg reaction
```

Adduction:

```yaml
run:
  label: ntp_adduct

nmr_kinetic_fit:
  fit_type: adduction
  plugin: ode_lsq_ntp_add
  plugin_options:
    k_add_init: 0.002     # starting guesses
    k_deg_init: 0.001
    S_factor: 1.0         # rescales the DMS trace
  species: [ATP_C8]
```

```bash
nerd run nmr_kinetic_fit configs/fit_deg.yaml --dry-run    # the reactions it would fit
nerd run nmr_kinetic_fit configs/fit_deg.yaml
```

Without `nmr_reactions`, every reaction of the fit type is fitted; `--missing`
fits only those without a result yet. Every key is in the
[nmr_kinetic_fit keys](../reference/nmr_kinetic_fit.md).

## 4. Review

- The run directory's `report.html` shows the fitted rate constants by
  temperature; `qc.json` holds the [QC checks](../cli/qc.md#nmr_kinetic_fit).
- `nerd status` shows each reaction's fit, k and R².
- Query the rates (`k_units` is 1/s for degradation, 1/(M·s) for adduction):

  ```bash
  nerd query "SELECT reaction_type, temperature_c, k_value, k_error, k_units FROM v_nmr_rates"
  nerd export nmr_kinetic_fit --all -o nmr_rates.csv
  ```

Fitting a reaction again with other settings makes a new version of its
result; an identical run is a cache hit, and `--force` makes a new version.

Next: fit the rates across temperatures with an Arrhenius line in
[Fit temperature series](tempgrad.md#arrhenius-from-nmr-fits).

**Reference:** [NMR reactions (`nmr_create:`)](../cli/nmr_create.md),
[nmr_kinetic_fit](../cli/nmr_kinetic_fit.md).
