"""Response shapes for the Web UI analysis workspace.

The queries live in :mod:`nerd.query`; this module turns their rows into the
JSON the analysis endpoints return. Fitted rates are always the stored best
fit per site (``probe_tc_fit_runs.is_best``), the same rows ``nerd export
probe_timecourse`` writes, with the round the fit stopped at.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from nerd.query.analysis import (
    analysis_catalog, modification_rates, timecourse_observations, timecourse_options,
)
from nerd.query.probe import prefer_valtype, site_rates

__all__ = [
    "analysis_catalog", "kinetic_rates", "modification_rates", "timecourse_data",
    "timecourse_options",
]

_ROUND_FIELDS = ("best_round", "reached_constrained", "round_note")


def _required_valtype(valtype: str) -> str:
    normalized = str(valtype or "").strip()
    if not normalized:
        raise ValueError("Choose a data type.")
    return normalized


def _best_by_site(conn: Any, rg_ids: Sequence[int], valtype: str,
                  nt_ids: Optional[Sequence[int]] = None) -> List[Dict[str, Any]]:
    rows = site_rates(conn, rg_ids=rg_ids, nt_ids=nt_ids, valtypes=[valtype, None])
    return prefer_valtype(rows, valtype)


def kinetic_rates(conn: Any, rg_ids: Sequence[int], valtype: str) -> Dict[str, Any]:
    """Return the stored best k_obs fit for each group and nucleotide."""
    selected = list(dict.fromkeys(int(rg_id) for rg_id in rg_ids))
    if not selected:
        raise ValueError("Choose at least one reaction group.")
    normalized_valtype = _required_valtype(valtype)

    values = []
    for row in _best_by_site(conn, selected, normalized_valtype):
        kobs, log_kobs = row["kobs_per_s"], row["ln_kobs"]
        if kobs is None or log_kobs is None or kobs <= 0:
            continue
        base = str(row["base"] or "").upper()
        values.append({
            "fit_run_id": row["fit_run_id"],
            "rg_id": row["rg_id"],
            "rg_label": row["rg_label"],
            "nt_id": row["nt_id"],
            "site": row["site"],
            "base": base,
            "fit_kind": row["best_fit_kind"],
            "model": row["model"],
            "created_at": row["created_at"],
            "log_kdeg": row["ln_kdeg"],
            "kdeg": row["kdeg_per_s"],
            "log_kappa": row["ln_kappa"],
            "kappa": row["kappa"],
            "log_kobs": log_kobs,
            "kobs": kobs,
            "r2": row["r2"],
            "site_base": f"{row['site']}{base}",
            **{field: row[field] for field in _ROUND_FIELDS},
        })
    values.sort(key=lambda row: (int(row["site"]), int(row["nt_id"]), selected.index(int(row["rg_id"]))))
    return {"rg_ids": selected, "valtype": normalized_valtype, "values": values}


def _fit_curve(row: Dict[str, Any], time_max: float, points: int = 200) -> List[Dict[str, float]]:
    """Model curve of a stored fit, or [] when it lacks ln_kappa, ln_kdeg or ln_fmod0."""
    log_kappa, log_kdeg, log_fmod0 = row.get("ln_kappa"), row.get("ln_kdeg"), row.get("ln_fmod0")
    if None in (log_kappa, log_kdeg, log_fmod0):
        return []
    try:
        kappa, kdeg, fmod0 = math.exp(log_kappa), math.exp(log_kdeg), math.exp(log_fmod0)
    except OverflowError:
        return []
    upper = max(1.0, float(time_max))
    curve = []
    for index in range(points):
        time = upper * index / (points - 1)
        value = 1.0 - math.exp(-kappa * (1.0 - math.exp(-kdeg * time))) + fmod0
        if not math.isfinite(value):
            return []
        curve.append({"time": time, "fmod_val": value})
    return curve


def timecourse_data(
    conn: Any,
    rg_id: int,
    nt_ids: Sequence[int],
    valtype: str,
    *,
    include_fits: bool = True,
) -> Dict[str, Any]:
    selected = list(dict.fromkeys(int(nt_id) for nt_id in nt_ids))
    if not 1 <= len(selected) <= 3:
        raise ValueError("Choose between one and three nucleotide sites.")
    normalized_valtype = _required_valtype(valtype)

    rows = timecourse_observations(conn, rg_id, selected, normalized_valtype)
    fit_by_nt = (
        {int(row["nt_id"]): row for row in _best_by_site(conn, [int(rg_id)], normalized_valtype, selected)}
        if include_fits else {}
    )
    series: List[Dict[str, Any]] = []
    for nt_id in selected:
        observations = [row for row in rows if int(row["nt_id"]) == nt_id]
        if not observations:
            continue
        item: Dict[str, Any] = {
            "nt_id": nt_id,
            "site": observations[0]["site"],
            "base": observations[0]["base"],
            "site_base": observations[0]["site_base"],
            "observations": observations,
            "fit": None,
        }
        fit = fit_by_nt.get(nt_id)
        if fit is not None:
            max_time = max(float(row["plot_time"]) for row in observations)
            # A best fit without ln_fmod0 (or ln_kdeg) still reports its rates;
            # it just has no curve to draw.
            item["fit"] = {
                "fit_run_id": fit["fit_run_id"],
                "fit_kind": fit["best_fit_kind"],
                "model": fit["model"],
                "created_at": fit["created_at"],
                "r2": fit["r2"],
                "kobs": fit["kobs_per_s"],
                "kdeg": fit["kdeg_per_s"],
                "curve": _fit_curve(fit, max_time),
                **{field: fit[field] for field in _ROUND_FIELDS},
            }
        series.append(item)
    return {"rg_id": int(rg_id), "valtype": normalized_valtype, "series": series}
