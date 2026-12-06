# NMR Kinetics

NERD supports two complementary NMR kinetic experiments that measure probe chemistry independent of sequencing:

- **Probe + water/buffer (degradation)** – quantifies how fast the probe hydrolyzes or self-reacts in the assay buffer.
- **Probe + nucleotide (adduction)** – quantifies formation of probe–NTP adducts that compete with probing.

Both assays monitor the integral of known chemical-shift peaks (for example, DMS at ~4 ppm, NTP C8 around 8 ppm). CSV traces capture peak integrals as a function of time, and the CLI converts those traces into rate constants that feed downstream models.

---

## Data Prep & Registration

Use the `nmr_create:` block of a create config, imported with `nerd run create`
(or its alias `nerd run nmr_create`; see [NMR reactions](../cli/nmr_create.md)), to register:

- The NMR reaction metadata (reaction type, substrate, buffer, concentrations).
- Trace files for each role:
  - `decay_trace` for degradation.
  - `peak_trace` (NTP reporter) and `dms_trace` for adduction.

Each trace is a CSV with at least:

```csv
time,peak_integral
0,0.98
10,0.91
...
```

For adduction, the column header is `peak` (representing normalized integral). Multiple traces must share the same time points; the task will intersect the times if one trace has additional rows.

---

## Degradation fits

Degradation experiments expose probe to buffer (no nucleotide). The measured peak integral decays exponentially as reactive probe is consumed. Internally, the default `lmfit_deg` plugin fits:

\[
I(t) = A \, e^{-t / \tau}
\]

where:

- \(I(t)\) is the integrated peak height (e.g., DMS).
- \(A\) is the initial amplitude.
- \(\tau\) is the decay time constant.

The first-order degradation rate is reported as:

\[
k_{\text{deg}} = \frac{1}{\tau}
\]

### Configuration Example

```yaml
run:
  label: water_deg

nmr_kinetic_fit:
  fit_type: degradation
  nmr_reactions: [dms_schwalbe_25C_rep1]   # nmr_ IDs or kinetic data folders
  plugin: lmfit_deg
  species: dms              # Optional override; defaults to reaction probe
```

### Outputs

- One nmr_kinetic_fit result per reaction in your results file, with the fit (`model = lmfit_deg`) and its parameters (such as `k_value`, `tau`, `chisq`).
- `qc.json` and `report.html` in the run directory, `outputs/<label>/nmr_kinetic_fit/nmr_kinetic_fit_<time>__cfg-<hash>/`.

---

## Adduction fits

Adduction experiments mix probe with a nucleotide triphosphate (NTP). Two peaks are tracked:

1. **NTP C8** – decreases as adduct forms.
2. **DMS (probe)** – decreases via both adduction and degradation pathways.

The model treats the system with three state variables:

- \(U(t)\): unreacted NTP (scaled from the C8 peak).
- \(S(t)\): free probe (scaled from the DMS peak).
- \(M(t)\): adduct product (derived from the complement to \(U\)).

The underlying ODEs (see `ode_lsq_ntp_add` plugin) are:

\[
\begin{aligned}
\frac{dU}{dt} &= -k_{\text{add}} \, U \, S \\
\frac{dS}{dt} &= -k_{\text{add}} \, U \, S - k_{\text{deg}} \, S \\
\frac{dM}{dt} &= k_{\text{add}} \, U \, S
\end{aligned}
\]

Initial conditions use the registered concentrations:

- \(U(0) = \text{ntp\_conc}\)
- \(S(0) = \text{dms\_conc}\) (defaults to 15.64 mM unless supplied)
- \(M(0) = 0\)

A scaling factor (`S_factor`) can rescale the DMS trace before fitting. The solver (`scipy.integrate.solve_ivp`) integrates the system, and the optimizer (lmfit) adjusts \(k_{\text{add}}\) (and optionally \(k_{\text{deg}}\)) to minimize residuals between simulated and observed curves.

### Configuration Example

```yaml
run:
  label: ntp_adduct

nmr_kinetic_fit:
  fit_type: adduction
  nmr_reactions: [ATP_20C_rep1]
  plugin: ode_lsq_ntp_add
  plugin_options:
    k_add_init: 0.003     # Optional initial guesses
    k_deg_init: 0.001
  trace_roles:
    peak_trace: peak_trace
    dms_trace: dms_trace
```

### Outputs

- One nmr_kinetic_fit result per reaction in your results file, with the fit (`model = ode_lsq_ntp_add`) and its parameters (`k_value` ← \(k_{\text{add}}\), `k_deg`, R², etc.).
- Diagnostics such as solver status and scaling factors stored with the fit's parameters.
- `qc.json` and `report.html` in the run directory.

---

## Interpreting Results

1. **Look at the run's `report.html`** for the fitted rate constants by temperature, and `nerd status` for each reaction's fit, k and R².
2. **Query the views** (see [Stores, status and queries](../cli/db-and-query.md)):
   - `nerd query "SELECT reaction_type, temperature_c, k_value, k_error, k_units FROM v_nmr_rates WHERE model = 'lmfit_deg'"` for degradation fits.
   - `nerd query "SELECT * FROM v_nmr_rates" --csv`, or `nerd export nmr_kinetic_fit --all`, to compare rate constants across experiments.
3. **Cross-reference reaction metadata**: every `v_nmr_rates` row carries the reaction's buffer, substrate, and concentrations.

Combine these NMR-derived rates with probe time-course fits or temperature-gradient analyses to understand how probe chemistry, adduct formation, and reaction conditions interact across the full pipeline. The CLI keeps every step reproducible—from raw integrals to stored rate constants—so you can iterate on models without losing track of provenance.
