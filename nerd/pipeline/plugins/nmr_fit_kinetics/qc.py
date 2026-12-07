"""QC observations and stored parameters of one NMR kinetic fit.

Shared by the nmr_kinetic_fit task and the 0.3 nmr_kinetic_fit step
(``nerd.steps.nmr_kinetic_fit``), so both record a fit the same way.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nerd import qc
from nerd.pipeline.plugins.nmr_fit_kinetics.base import FitResult


def fit_observations(result: FitResult, *, item: Optional[str], entity: Any) -> List[Dict[str, Any]]:
    """``fit_r2`` and ``k_rel_error`` (k_error / |k_value|) of one reaction's fit."""
    r2 = qc.finite(result.r2)
    k_value = qc.finite(result.k_value)
    k_error = qc.finite(result.k_error)
    rel = abs(k_error / k_value) if k_value and k_error is not None else None
    return [
        qc.observe("fit_r2", r2, item=item, entity=entity),
        qc.observe("k_rel_error", rel, item=item, entity=entity,
                   message=None if k_error is not None else "The fit reported no k error."),
    ]


def fit_param_entries(result: FitResult, *, species: Optional[str], model: Optional[str]) -> List[Dict[str, Any]]:
    """Tall parameter rows for a fit: k, its error, R^2, chi-square, labels and diagnostics."""
    entries: List[Dict[str, Any]] = [
        {"param_name": "k_value", "param_numeric": float(result.k_value)},
    ]
    if result.k_error is not None:
        entries.append({"param_name": "k_error", "param_numeric": float(result.k_error)})
    if result.r2 is not None:
        entries.append({"param_name": "r2", "param_numeric": float(result.r2)})
    if result.chisq is not None:
        entries.append({"param_name": "chisq", "param_numeric": float(result.chisq)})
    if species:
        entries.append({"param_name": "species", "param_text": str(species)})
    if model:
        entries.append({"param_name": "model", "param_text": str(model)})
    diagnostics = getattr(result, "diagnostics", {}) or {}
    for key, value in diagnostics.items():
        if value is None:
            continue
        if isinstance(value, (int, float)):
            entries.append({"param_name": str(key), "param_numeric": float(value)})
        else:
            entries.append({"param_name": str(key), "param_text": str(value)})
    return entries


__all__ = ["fit_observations", "fit_param_entries"]
