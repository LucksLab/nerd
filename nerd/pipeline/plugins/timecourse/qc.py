"""QC observations and plots for one reaction group's timecourse fit.

Shared by the probe_timecourse task and the 0.3 timecourse step
(``nerd.steps.timecourse``). Everything is computed from the engine's own
result: a site's reached round is the most advanced round that wrote a
finite kobs for it.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from nerd import qc
from nerd.pipeline.plugins.timecourse.base import NucleotideSeries, TimecourseResult
from nerd.pipeline.plugins.timecourse.baseline import (
    ROUND_CONSTRAINED,
    ROUND_FREE,
    ROUND_GLOBAL,
    ROUND_GLOBAL_PROFILED,
)

ROUND_LETTER = {
    ROUND_FREE: "F", ROUND_GLOBAL: "G", ROUND_GLOBAL_PROFILED: "G", ROUND_CONSTRAINED: "C",
}
ROUND_RANK = {"F": 1, "G": 2, "C": 3}
ROUND_NAME = {"F": "free", "G": "global", "C": "constrained"}
MAX_SITE_PLOTS = 12


def group_qc(
    rg_id: Any,
    label: str,
    series_list: Sequence[NucleotideSeries],
    result: TimecourseResult,
    *,
    floor: Optional[float],
    min_points_skipped: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Observations, distributions, entity record and plots for one group.

    ``floor`` is the ``r2_floor_fraction`` floor (None: not observed), and
    ``min_points_skipped`` the number of the group's sites left out for
    having fewer than ``min_points`` time points.
    """
    observations: List[Dict[str, Any]] = []
    distributions: Dict[str, Any] = {}
    entity = ("rg", rg_id)
    group_item = "rg %s" % label
    best: Dict[Tuple[int, str], str] = {}
    site_fits: Dict[Tuple[int, str], Tuple[str, Mapping[str, Any], Mapping[str, Any]]] = {}
    for round_result in result.rounds:
        round_id = str(round_result.round_id)
        item = "%s · %s" % (group_item, round_id)
        letter = ROUND_LETTER.get(round_id.strip().lower())
        per_nt = list(round_result.per_nt or [])
        params_global = dict(round_result.global_params or {})
        metrics = dict(round_result.qc_metrics or {})
        kdeg_values: List[float] = []
        if per_nt:
            fitted = [fit for fit in per_nt if qc.finite((fit.params or {}).get("kobs")) is not None]
            rate = qc.finite(metrics.get("success_rate"))
            if rate is None:
                rate = len(fitted) / len(per_nt)
            observations.append(qc.observe("round_success_rate", rate, item=item, entity=entity))
            r2_values = [qc.finite((fit.diagnostics or {}).get("r2")) for fit in per_nt]
            r2_values = [value for value in r2_values if value is not None]
            distributions["rg %s %s r2" % (rg_id, round_id)] = r2_values
            observations.append(qc.observe("r2_median", qc.median(r2_values), item=item,
                                           entity=entity))
            if floor is None:
                observations.append(qc.observe(
                    "r2_floor_fraction", None, item=item, entity=entity,
                    message="Set r2_floor_fraction.floor to observe this fraction."))
            else:
                observations.append(qc.observe(
                    "r2_floor_fraction", sum(1 for v in r2_values if v >= floor) / len(per_nt),
                    item=item, entity=entity))
            kobs_values = [qc.finite(fit.params.get("kobs")) for fit in fitted]
            observations.append(qc.observe("kobs_max", max(kobs_values) if kobs_values else None,
                                           item=item, entity=entity))
            kdeg_values.extend(v for v in (qc.finite((fit.params or {}).get("kdeg"))
                                           for fit in fitted) if v is not None)
            for fit in fitted:
                key = (int(fit.nt_id), str(fit.valtype or ""))
                if letter and ROUND_RANK[letter] >= ROUND_RANK.get(best.get(key, ""), 0):
                    best[key] = letter
                    site_fits[key] = (round_id, fit.params or {}, fit.diagnostics or {})
        log_kdeg = qc.finite(params_global.get("log_kdeg"))
        if log_kdeg is not None:
            error = qc.finite(params_global.get("log_kdeg_err"))
            observations.append(qc.observe("kdeg_rel_error", error, item=item, entity=entity))
            observations.append(qc.observe("kdeg_error_missing", 0 if error is not None else 1,
                                           item=item, entity=entity))
            if "r2" in metrics:
                observations.append(qc.observe("global_fit_r2", qc.finite(metrics.get("r2")),
                                               item=item, entity=entity))
            kdeg_global = qc.finite(params_global.get("kdeg"))
            if kdeg_global is not None:
                kdeg_values.append(kdeg_global)
        if kdeg_values:
            observations.append(qc.observe("kdeg_max", max(kdeg_values), item=item, entity=entity))
        if round_id.strip().lower() == ROUND_GLOBAL_PROFILED and log_kdeg is not None:
            lo, hi = qc.finite(metrics.get("bounds_lo")), qc.finite(metrics.get("bounds_hi"))
            at_bound = any(bound is not None and math.isclose(log_kdeg, bound, abs_tol=1e-6)
                           for bound in (lo, hi))
            observations.append(qc.observe(
                "profiled_kdeg_at_bound", 1 if at_bound else 0, item=item, entity=entity,
                message=("log_kdeg %.4g is on the search bound (%s, %s); widen "
                         "global_profiled_bounds." % (log_kdeg, lo, hi)) if at_bound else None))
    observations.append(qc.observe("sites_skipped_min_points", min_points_skipped,
                                   item=group_item, entity=entity))
    sites = {(int(s.nt_id), str((s.metadata or {}).get("valtype") or "")) for s in series_list}
    sites |= set(best)
    round_counts = {"C": 0, "G": 0, "F": 0, "none": 0}
    for key in sites:
        round_counts[best.get(key, "none")] += 1
    observations.append(qc.observe(
        "sites_best_before_constrained", len(sites) - round_counts["C"],
        item=group_item, entity=entity,
        message="sites by reached round: C=%(C)d, G=%(G)d, F=%(F)d, none=%(none)d" % round_counts,
    ))
    reached = max(best.values(), key=lambda value: ROUND_RANK[value]) if best else None
    entity_record = {
        "label": label,
        "round_reached": ROUND_NAME.get(reached),
        "round_letter": reached,
        "round_counts": round_counts,
    }
    plots = site_plots(rg_id, label, series_list, site_fits)
    return observations, distributions, entity_record, plots


def model_fmod(t: float, params: Mapping[str, Any]) -> Optional[float]:
    """The baseline fmod(t) model, when the fit carries its log parameters."""
    log_kappa = qc.finite(params.get("log_kappa"))
    log_kdeg = qc.finite(params.get("log_kdeg"))
    log_fmod0 = qc.finite(params.get("log_fmod0"))
    if None in (log_kappa, log_kdeg, log_fmod0):
        return None
    try:
        kappa, kdeg, fmod0 = math.exp(log_kappa), math.exp(log_kdeg), math.exp(log_fmod0)
        return 1.0 - math.exp(-kappa * (1.0 - math.exp(-kdeg * t))) + fmod0
    except OverflowError:
        return None


def site_plots(rg_id: Any, label: str, series_list: Sequence[NucleotideSeries],
               site_fits: Mapping[Tuple[int, str], Tuple[str, Mapping[str, Any], Mapping[str, Any]]]
               ) -> List[Dict[str, Any]]:
    """Fits over data for the worst-R^2 sites of a group, plus their residuals."""
    candidates = []
    for series in series_list:
        key = (int(series.nt_id), str((series.metadata or {}).get("valtype") or ""))
        fit = site_fits.get(key)
        r2 = qc.finite(fit[2].get("r2")) if fit else None
        candidates.append((r2 if r2 is not None else -math.inf, series, fit))
    candidates.sort(key=lambda item: item[0])
    chosen = candidates[:MAX_SITE_PLOTS]
    section = "rg %s · fits over data (lowest R² first)" % label
    note = ("Showing %d of %d sites. Each fit is the site's most advanced round with a finite kobs."
            % (len(chosen), len(candidates)))
    plots: List[Dict[str, Any]] = []
    residuals: List[List[float]] = []
    for r2, series, fit in chosen:
        meta = series.metadata or {}
        points = [[float(t), float(y)] for t, y in zip(series.timepoints, series.fmod_values)]
        plot_series = [{"name": "data", "kind": "points", "points": points}]
        title = "site %s %s" % (meta.get("site", series.nt_id), meta.get("base", ""))
        if fit is not None:
            round_id, params, _ = fit
            title += " · %s · R² %s" % (ROUND_LETTER.get(round_id.lower(), round_id),
                                           "%.3f" % r2 if math.isfinite(r2) else "n/a")
            t_max = max((float(t) for t in series.timepoints), default=0.0)
            curve = []
            for step in range(41):
                t = t_max * step / 40.0
                value = model_fmod(t, params)
                if value is not None:
                    curve.append([t, value])
            if curve:
                plot_series.append({"name": "fit", "kind": "line", "points": curve})
                for t, y in points:
                    predicted = model_fmod(t, params)
                    if predicted is not None:
                        residuals.append([t, y - predicted])
        plots.append({"section": section, "title": title, "x_label": "time", "y_label": "fmod",
                      "series": plot_series, "note": note})
    if residuals:
        plots.append({"section": "rg %s · residuals" % label, "title": "data − fit, plotted sites",
                      "x_label": "time", "y_label": "residual", "y_zero": True,
                      "series": [{"name": "residual", "kind": "points", "points": residuals}]})
    return plots


__all__ = ["group_qc", "site_plots", "model_fmod", "ROUND_LETTER", "ROUND_RANK", "ROUND_NAME",
           "MAX_SITE_PLOTS"]
