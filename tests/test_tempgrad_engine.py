import numpy as np
import pytest

from nerd.pipeline.plugins.tempgrad.arrhenius import (
    ArrheniusPythonEngine,
    R_GAS_CONSTANT,
)
from nerd.pipeline.plugins.tempgrad.base import TempgradRequest, TempgradSeries


def test_arrhenius_engine_returns_expected_activation_energy():
    series = TempgradSeries(
        series_id="series_1",
        x_values=[25.0, 35.0, 45.0, 55.0],
        y_values=[0.5, 0.9, 1.8, 3.4],
        metadata={"temperature_unit": "c"},
    )

    engine = ArrheniusPythonEngine()
    request = TempgradRequest(mode="arrhenius", series=[series], metadata={"source": "test"})
    result = engine.run(request)

    assert result.engine == "arrhenius_python"
    assert result.metadata["mode"] == "arrhenius"
    assert len(result.series_results) == 1

    fit = result.series_results[0]
    assert fit.series_id == "series_1"
    assert "activation_energy_kcal_per_mol" in fit.params
    assert fit.params["activation_energy_kcal_per_mol"] > 0
    assert fit.diagnostics["ndata"] == len(series.x_values)
    assert fit.diagnostics["r2"] <= 1.0

    temps_k = np.asarray(series.x_values) + 273.15
    inv_t = 1.0 / temps_k
    log_k = np.log(np.asarray(series.y_values))
    slope, _ = np.polyfit(inv_t, log_k, 1)
    expected_ea = -slope * R_GAS_CONSTANT

    assert pytest.approx(fit.params["activation_energy_kcal_per_mol"], rel=1e-3) == expected_ea


def test_arrhenius_energies_are_kcal_per_mol():
    series = TempgradSeries("s", [25.0, 35.0, 45.0, 55.0], [0.5, 0.9, 1.8, 3.4])
    fit = ArrheniusPythonEngine().run(TempgradRequest(mode="arrhenius", series=[series])).series_results[0]
    assert R_GAS_CONSTANT == pytest.approx(1.987204e-3)
    assert fit.params["activation_energy_kcal_per_mol"] == pytest.approx(-fit.params["slope"] * 1.987204e-3)
    assert fit.params["activation_energy_err_kcal_per_mol"] == pytest.approx(fit.params["slope_err"] * 1.987204e-3)
    assert not [name for name in fit.params if name.endswith("_cal_per_mol") and "kcal" not in name]
    # These rates give Ea of about 12.5 kcal/mol, a plausible magnitude.
    assert 5 < fit.params["activation_energy_kcal_per_mol"] < 20


def test_r_runners_use_kcal_per_mol():
    from pathlib import Path

    from nerd.pipeline.plugins.tempgrad import r_arrhenius

    plugin_dir = Path(r_arrhenius.__file__).parent
    assert r_arrhenius.R_GAS_CONSTANT == pytest.approx(1.987204e-3)
    for script in ("r_arrhenius_runner.R", "r_arrhenius_bayesian_runner.R"):
        text = (plugin_dir / script).read_text()
        assert "R_GAS_CONSTANT <- 1.987204e-3" in text
        assert "_kcal_per_mol" in text
        assert "_cal_per_mol" not in text.replace("_kcal_per_mol", "")


@pytest.mark.parametrize("model", ["free_kadd", "global_kadd"])
def test_two_state_recovers_enthalpy_in_kcal_per_mol(model):
    from nerd.pipeline.plugins.tempgrad import two_state

    assert two_state.R_GAS_CONSTANT == pytest.approx(1.987204e-3)
    assert two_state.F_INIT == pytest.approx(-400.0 / 4.184)
    assert two_state.F_MIN == pytest.approx(-1e5 / 4.184)
    temps = np.arange(20.0, 72.0, 2.0)
    inv_t = 1.0 / (temps + 273.15)
    true_f, true_g = -60.0, 45.0  # kcal/mol, degrees C
    y = two_state.melt_fit(inv_t, -9000.0, 25.0, -3000.0, 4.0, true_f, true_g)
    series = TempgradSeries("s", list(temps), list(y), metadata={"nt_id": 1})
    request = TempgradRequest(mode="two_state_melt", series=[series], options={"model": model})
    fit = two_state.TwoStateMeltEngine().run(request).series_results[0]
    assert fit.params["f"] == pytest.approx(true_f, rel=1e-3)
    assert fit.params["g"] == pytest.approx(true_g, abs=1e-2)
