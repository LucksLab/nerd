# Temperature-series models

A rate constant measured at several temperatures says how much energy the
reaction needs, and, for an RNA that unfolds as it warms, where it melts. The
`tempgrad` step fits these across temperatures.

## Series

A **series** is one set of conditions measured at several temperatures; each
series is one tempgrad result. Its points come from upstream results:

| Source | A point is | Series share |
|---|---|---|
| `nmr` | the k of one NMR reaction's fit | reaction type, substrate and its concentration, buffer, probe, additives |
| `timecourse` | the best k<sub>obs</sub> of one site in one reaction group (one group per temperature) | construct, buffer, probe and its concentration, RT protocol, additives; one curve per site and value type |
| `endpoint` | one sample of a group that varies temperature, all reacted for one fixed time | the group |

Each point is recorded as a use of the result it came from, so a fit traces
back to the timecourse or NMR fits behind it. A series is named by its key,
which holds its conditions and temperatures: the same conditions over other
temperatures are a different series, while other fit settings make a new
version of the same series.

An **endpoint** series has two views of its data: the reactivity f against
temperature, and the rate −ln(1 − f) / t, where t is the reaction time.
Untreated controls at the same temperature are subtracted first.

## Arrhenius

The Arrhenius model relates a rate constant to temperature:

\[
\ln k = \ln A - \frac{E_a}{R\,T}
\]

nerd fits a line through ln k against 1/T (T in kelvin). The slope is
−E<sub>a</sub>/R, reported as `slope_k`, and gives the activation energy
E<sub>a</sub> in kcal/mol; the intercept is ln A (`intercept_ln_per_s`).
When every point has an error, each is weighted by the error of its ln k.

`arrhenius_python` is the default engine. `arrhenius_r` fits the same line in
R, and `arrhenius_r_bayesian` fits it with brms, giving posterior intervals.

An Arrhenius fit of k<sub>deg</sub> also predicts k<sub>deg</sub> at any
temperature in its range, which can seed [timecourse fits](timecourse-model.md#why-three-rounds)
at those temperatures.

## Two-state melt

A nucleotide in a folded structure reacts slowly; once the RNA unfolds it
reacts fast. In a two-state model, ln k moves between two Arrhenius-like
baselines as the fraction unfolded rises:

\[
\ln k = f_u \left(\frac{a}{T} + b\right) + (1 - f_u)\left(\frac{c}{T} + d\right),
\qquad
f_u = \frac{1}{1 + K},\quad
K = \exp\!\left[\frac{\Delta H}{R}\left(\frac{1}{T_m} - \frac{1}{T}\right)\right]
\]

where (a, b) is the unfolded baseline, (c, d) the folded one, ΔH the van 't
Hoff unfolding enthalpy (kcal/mol) and T<sub>m</sub> the melting temperature
(°C, searched between 30 and 60 °C). Two forms:

- `free_kadd`: every curve has its own baselines.
- `global_kadd`: the curves of a run share the unfolded baseline (a, b),
  named by `shared_label`.

A melt needs points on both sides of T<sub>m</sub>; with only melted
temperatures, an Arrhenius fit of the unfolded state is the better choice.

**Next:** [Fit temperature series](../howto/tempgrad.md). **Reference:**
[tempgrad](../cli/tempgrad.md), [engine options](../reference/engines.md).
