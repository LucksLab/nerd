# NMR kinetics models

NMR measures the probe's chemistry directly, without sequencing. nerd fits two
kinds of NMR reaction:

- **Probe + water/buffer (degradation)** – quantifies how fast the probe hydrolyzes or self-reacts in the assay buffer.
- **Probe + nucleotide (adduction)** – quantifies formation of probe–NTP adducts that compete with probing.

Both follow the integral of known peaks (for example DMS near 4 ppm, the NTP C8 near 8 ppm) over time. The rate constants feed the rest of the analysis: k<sub>deg</sub> can seed a [timecourse fit](timecourse-model.md#why-three-rounds), and rates at several temperatures give an [Arrhenius fit](tempgrad-models.md).

## Degradation

Degradation experiments expose probe to buffer (no nucleotide). The measured peak integral decays exponentially as reactive probe is consumed. The `lmfit_deg` plugin fits:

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

## Adduction

Adduction experiments mix probe with a nucleotide triphosphate (NTP). Two peaks are tracked:

1. **NTP C8** – decreases as adduct forms.
2. **DMS (probe)** – decreases via both adduction and degradation pathways.

The model treats the system with three state variables:

- \(U(t)\): unreacted NTP (scaled from the C8 peak).
- \(S(t)\): free probe (scaled from the DMS peak).
- \(M(t)\): adduct product (derived from the complement to \(U\)).

The `ode_lsq_ntp_add` plugin fits these rate equations:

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

The rate constant reported for an adduction fit (`k_value`) is k<sub>add</sub>,
in 1/(M·s); for a degradation fit it is k<sub>deg</sub>, in 1/s.

**Next:** [Fit NMR kinetics](../howto/nmr-kinetics.md). **Reference:**
[nmr_kinetic_fit](../cli/nmr_kinetic_fit.md).
