# Timecourse model

Time-course probing measures RNA reactivity at several reaction times (15 s,
30 s, …). Each time point is a quenched sample whose per-site mutation rate
comes from [mutation counting](mutation-counting.md). The `timecourse` step
turns each site's trajectory into a rate constant: how fast that nucleotide
reacts with the probe.

## The kinetic model

Every nucleotide is fit to the standardized equation:

\[
r(t) = 1 - \exp\!\left[-\frac{k_{\text{obs}}}{k_{\text{deg}}} \left(1 - e^{-k_{\text{deg}} t}\right)\right] + r_0
\]

where:

- \(r(t)\) is the observed reactivity at time \(t\).
- \(k_{\text{obs}}\) is the composite rate \(\left(\frac{K}{K+1} \cdot k_{\text{add}} [P]_0\right)\).
- \(k_{\text{deg}}\) is the degradation rate of the probe (shared across nucleotides within a molecule).
- \(\kappa = k_{\text{obs}} / k_{\text{deg}}\) is the dimensionless parameter fitted directly by the numerical engines.
- \(r_0\) (`fmod0` in code) is a baseline offset capturing background signal.

nerd stores `kappa` and `log_kappa` as fitted parameters, then derives
`kobs = kappa * kdeg` and `log_kobs = log_kappa + log_kdeg`. This distinction
is important: `kappa` is dimensionless, whereas `kobs` and `kdeg` have units of
inverse time.

The free round fits all three parameters per nucleotide; subsequent rounds constrain \(k_{\text{deg}}\) to enforce consistency.

## Why three rounds

The probe degrades while it reacts, at a rate k<sub>deg</sub> that belongs to
the probe in that buffer at that temperature, not to any one nucleotide. A
site fitted alone has to estimate k<sub>deg</sub> from its own few points,
and noisy sites estimate it badly. So nerd fits in rounds:

| Round | What it fits | Why |
|---|---|---|
| **Free** (`round1_free`) | κ, k<sub>deg</sub> and r<sub>0</sub> for each site alone | Starting values for every site, and a first look at which traces are clean. |
| **Global** (`round2_global`) | one k<sub>deg</sub> shared by the selected sites | Within one molecule and condition, degradation is common. Only sites whose free fits pass the filters (for example A and C sites with a good R²) inform it. |
| **Constrained** (`round3_constrained`) | κ for each site, with k<sub>deg</sub> fixed at the global value | A consistent per-site parameter set, all sharing one k<sub>deg</sub>. |

`round2_global_profiled` replaces the global round with a one-dimensional
search over ln k<sub>deg</sub>, which is more robust for groups with many
sites. When k<sub>deg</sub> is known from elsewhere (an NMR degradation fit,
an Arrhenius fit of earlier timecourses, another group), it can seed or fix
the fit instead (`kdeg_seed`, `constrained_kdeg`).

## The best fit of a site

A result keeps every round's fit of every site. One fit per site and value
type is marked **best**: among the site's fits with a finite
k<sub>obs</sub>, the one from the latest round (constrained, then global,
then free). The best fit is what the web app, `v_timecourse_rates`, exports
and temperature series read. When it stopped before the constrained round,
`best_round` says where and `round_note` says why (for example, the global
round found too few sites).

The headline number is therefore **one k<sub>obs</sub> per nucleotide per
reaction group**, which temperature series then compare across temperatures.

## Engines

`python_baseline` (the default) fits with lmfit. `r_integration` runs the
same rounds in R with nonlinear mixed-effects models; it is experimental,
and useful as a second opinion on difficult data.

**Next:** [Fit timecourses](../howto/timecourse.md). **Reference:**
[timecourse](../cli/timecourse.md), [engine options](../reference/engines.md).
