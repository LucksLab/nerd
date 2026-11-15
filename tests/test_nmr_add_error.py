"""ode_lsq_ntp_add reports the standard error of k_add itself."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from lmfit import Parameters
from scipy.integrate import solve_ivp

from nerd.pipeline.plugins.nmr_fit_kinetics import ode_lsq_ntp_add
from nerd.pipeline.plugins.nmr_fit_kinetics.base import FitRequest

NTP_CONC = 0.002
DMS_CONC = 0.01564
K_ADD = 3e-3
K_DEG = 1e-3


def _write_traces(tmp_path, noise=0.0):
    t = np.linspace(60.0, 6000.0, 40)

    def system(_t, y):
        u, s, _m = y
        return [-K_ADD * u * s, -K_ADD * u * s - K_DEG * s, K_ADD * u * s]

    sol = solve_ivp(system, [0, t[-1]], [NTP_CONC, DMS_CONC, 0.0], t_eval=t, rtol=1e-10, atol=1e-14)
    rng = np.random.default_rng(1)
    peak = sol.y[0] / NTP_CONC + rng.normal(0, noise, t.size)
    dms = sol.y[1] / DMS_CONC + rng.normal(0, noise, t.size)
    peak_path = tmp_path / "peak.csv"
    dms_path = tmp_path / "dms.csv"
    pd.DataFrame({"time": t, "peak": peak}).to_csv(peak_path, index=False)
    pd.DataFrame({"time": t, "peak": dms}).to_csv(dms_path, index=False)
    return FitRequest(
        reaction_id=1,
        files={"peak_trace": peak_path, "dms_trace": dms_path},
        metadata={"ntp_conc": NTP_CONC, "dms_conc": DMS_CONC},
    )


def test_k_error_is_stderr_of_k_add_for_known_covariance(tmp_path, monkeypatch):
    # Covariance of (k_add, k_deg) with a non-zero off-diagonal term.
    covar = np.array([[4.0e-8, 1.0e-9], [1.0e-9, 9.0e-8]])
    k_add, k_deg = 2.5e-3, 1.1e-3

    def fake_minimize(func, params, args=()):
        out_params = Parameters()
        out_params.add("k_add", value=k_add, min=0.0)
        out_params.add("k_deg", value=k_deg, min=0.0)
        out_params.add("S_factor", value=1.0, vary=False)
        out_params["k_add"].stderr = float(np.sqrt(covar[0, 0]))
        out_params["k_deg"].stderr = float(np.sqrt(covar[1, 1]))
        residual = func(out_params, *args)
        return SimpleNamespace(
            params=out_params, covar=covar, var_names=["k_add", "k_deg"],
            residual=residual, success=True, message="ok",
        )

    monkeypatch.setattr(ode_lsq_ntp_add, "minimize", fake_minimize)
    result = ode_lsq_ntp_add.OdeLsqNtpAddPlugin().fit(_write_traces(tmp_path))

    assert result.k_value == k_add
    # sigma(k_add) = sqrt(Var(k_add)) = 2e-4, in the units of k_add.
    assert result.k_error == pytest.approx(2.0e-4)
    # The old formula divided by k_add**2 and reported 32 instead.
    assert result.k_error != pytest.approx(2.0e-4 / k_add ** 2)


def test_k_error_matches_an_independent_covariance(tmp_path, monkeypatch):
    """Real fit: k_error equals sqrt(Cov[k_add, k_add]) from J^T J at the optimum."""
    captured = {}
    real_minimize = ode_lsq_ntp_add.minimize

    def recording_minimize(func, params, args=()):
        out = real_minimize(func, params, args=args)
        captured.update(func=func, args=args, out=out)
        return out

    monkeypatch.setattr(ode_lsq_ntp_add, "minimize", recording_minimize)
    result = ode_lsq_ntp_add.OdeLsqNtpAddPlugin().fit(_write_traces(tmp_path, noise=0.01))
    assert result.k_value == pytest.approx(K_ADD, rel=0.1)

    func, args, out = captured["func"], captured["args"], captured["out"]
    best = np.array([out.params["k_add"].value, out.params["k_deg"].value])

    def residual(theta):
        p = out.params.copy()
        p["k_add"].value, p["k_deg"].value = theta
        return func(p, *args)

    r0 = residual(best)
    jac = np.empty((r0.size, 2))
    for i in range(2):
        step = np.zeros(2)
        step[i] = best[i] * 1e-5
        jac[:, i] = (residual(best + step) - residual(best - step)) / (2 * step[i])
    redchi = float(np.sum(r0 ** 2)) / (r0.size - 2)
    cov = np.linalg.inv(jac.T @ jac) * redchi

    assert result.k_error == pytest.approx(np.sqrt(cov[0, 0]), rel=0.05)
    assert result.k_error < 0.2 * result.k_value
