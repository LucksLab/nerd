"""QC observations and plots for tempgrad fits.

Shared by the tempgrad_fit task and the 0.3 tempgrad step
(``nerd.steps.tempgrad``): per-series fit quality, the Arrhenius Ea error
and the two-state Tm range.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nerd import qc
from nerd.pipeline.plugins.tempgrad.base import TempgradResult, TempgradSeries

MAX_SERIES_PLOTS = 12


def safe_int(value: Any) -> Optional[int]:
    try:
        if value in (None, ""):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def temps_c(series: TempgradSeries) -> List[float]:
    """A series' temperatures in °C, whatever unit its metadata names."""
    unit = str((series.metadata or {}).get("temperature_unit") or "c").lower()
    values = [float(v) for v in series.x_values]
    if unit in {"k", "kelvin"}:
        return [v - 273.15 for v in values]
    if unit in {"f", "fahrenheit"}:
        return [(v - 32.0) * 5.0 / 9.0 for v in values]
    return values


def series_qc(
    mode: str, series_list: Sequence[TempgradSeries], result: TempgradResult,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Per-series fit quality, Ea error and Tm range, plus plots.

    Series and fits pair up by position, as the engines return them.
    """
    from nerd.pipeline.plugins.tempgrad.two_state import melt_fit

    observations: List[Dict[str, Any]] = []
    entities: Dict[str, Dict[str, Any]] = {"rg": {}, "tempgrad_series": {}}
    plots: List[Dict[str, Any]] = []
    for index, (series, fit) in enumerate(zip(series_list, result.series_results)):
        item = "series %s" % series.series_id
        meta = series.metadata or {}
        rg_ids = set()
        for key in ("rg_id",):
            if safe_int(meta.get(key)) is not None:
                rg_ids.add(safe_int(meta.get(key)))
        for value in meta.get("rg_ids") or []:
            if safe_int(value) is not None:
                rg_ids.add(safe_int(value))
        entity = [("tempgrad_series", series.series_id)] + [("rg", rg) for rg in sorted(rg_ids)]
        params = dict(fit.params or {})
        diagnostics = dict(fit.diagnostics or {})
        temps = temps_c(series)
        r2 = qc.finite(diagnostics.get("r2"))
        curve: List[List[float]] = []
        data: List[List[float]] = []
        if mode == "two_state_melt":
            needed = [qc.finite(params.get(name)) for name in ("a", "b", "c", "d", "f", "g")]
            observed_y = [float(v) for v in series.y_values]
            data = [[t, y] for t, y in zip(temps, observed_y)]
            if None not in needed and temps:
                import numpy as np

                inv_t = 1.0 / (np.asarray(temps, dtype=float) + 273.15)
                predicted = melt_fit(inv_t, *needed)
                y = np.asarray(observed_y, dtype=float)
                ss_tot = float(np.sum((y - y.mean()) ** 2))
                if r2 is None and ss_tot > 0:
                    r2 = 1.0 - float(np.sum((y - predicted) ** 2)) / ss_tot
                tm = needed[5]
                low, high = min(temps), max(temps)
                outside = max(low - tm, tm - high, 0.0)
                observations.append(qc.observe(
                    "tm_outside_range_c", outside, item=item, entity=entity,
                    message="Tm %.4g °C; measured %.4g–%.4g °C" % (tm, low, high)))
                grid = np.linspace(low, high, 41)
                curve = [[float(t), float(v)] for t, v in
                         zip(grid, melt_fit(1.0 / (grid + 273.15), *needed))]
            else:
                observations.append(qc.observe("tm_outside_range_c", None, item=item,
                                               entity=entity, message="The fit has no Tm (g)."))
            x_label, y_label = "temperature (°C)", "log k"
        else:
            ea = qc.finite(params.get("activation_energy_kcal_per_mol"))
            ea_err = qc.finite(params.get("activation_energy_err_kcal_per_mol"))
            rel = abs(ea_err / ea) if ea and ea_err is not None else None
            observations.append(qc.observe(
                "ea_rel_error", rel, item=item, entity=entity,
                message=None if ea_err is not None else "The fit reported no Ea error."))
            slope, intercept = qc.finite(params.get("slope")), qc.finite(params.get("intercept"))
            inv = [1000.0 / (t + 273.15) for t in temps]
            data = [[x, math.log(float(k))] for x, k in zip(inv, series.y_values)
                    if float(k) > 0]
            if slope is not None and intercept is not None and inv:
                curve = [[x, slope * (x / 1000.0) + intercept] for x in (min(inv), max(inv))]
            x_label, y_label = "1000 / T (1/K)", "ln k"
        observations.append(qc.observe("fit_r2", r2, item=item, entity=entity))
        for rg_id in rg_ids:
            entities["rg"].setdefault(str(rg_id), {})
        entities["tempgrad_series"][str(series.series_id)] = {"rg_ids": sorted(rg_ids)}
        if index < MAX_SERIES_PLOTS:
            plot_series = [{"name": "data", "kind": "points", "points": data}]
            if curve:
                plot_series.append({"name": "fit", "kind": "line", "points": curve})
            plots.append({
                "section": "Arrhenius fits" if mode != "two_state_melt" else "Two-state melt fits",
                "title": str(series.series_id), "x_label": x_label, "y_label": y_label,
                "series": plot_series,
                "note": "Showing %d of %d series." % (
                    min(len(series_list), MAX_SERIES_PLOTS), len(series_list)),
            })
    return observations, entities, plots


__all__ = ["series_qc", "temps_c", "safe_int", "MAX_SERIES_PLOTS"]
