"""Values the views cannot compute, because SQLite may lack math functions."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

#: Numeric columns of v_timecourse_rates that complete_rates cleans.
RATE_COLUMNS = (
    "kobs_per_s", "kobs_err_per_s", "ln_kobs", "ln_kobs_err",
    "kdeg_per_s", "kdeg_err_per_s", "ln_kdeg", "ln_kdeg_err",
    "kappa", "kappa_err", "ln_kappa", "ln_kappa_err", "fmod0", "ln_fmod0", "r2", "chisq",
)


def finite(value: Any) -> Optional[float]:
    """``value`` as a float, or None when it is missing, not a number, or infinite."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _exp(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    try:
        return finite(math.exp(value))
    except OverflowError:
        return None


def _log(value: Optional[float]) -> Optional[float]:
    if value is None or value <= 0:
        return None
    return finite(math.log(value))


def complete_rates(row: Dict[str, Any]) -> Dict[str, Any]:
    """A v_timecourse_rates row with linear and log forms filled from each other.

    A fit stores some values only in one form (kdeg as ln_kdeg, say); this
    derives the other, and a linear error from the log error
    (``|value * ln_err|``) where the view could not. Non-finite numbers
    become None. The 0.2 rule for legacy rows is gone: 0.3 stores hold no
    legacy fits.
    """
    out = dict(row)
    for key in RATE_COLUMNS:
        if key in out:
            out[key] = finite(out[key])

    def fill(linear: str, log_name: str) -> None:
        if out.get(linear) is None:
            out[linear] = _exp(out.get(log_name))
        if out.get(log_name) is None:
            out[log_name] = _log(out.get(linear))

    for linear, log_name in (("kdeg_per_s", "ln_kdeg"), ("kappa", "ln_kappa"), ("fmod0", "ln_fmod0"),
                             ("kobs_per_s", "ln_kobs")):
        fill(linear, log_name)

    for linear_err, value, log_err in (("kobs_err_per_s", "kobs_per_s", "ln_kobs_err"),
                                       ("kdeg_err_per_s", "kdeg_per_s", "ln_kdeg_err"),
                                       ("kappa_err", "kappa", "ln_kappa_err")):
        if out.get(linear_err) is None and out.get(value) is not None and out.get(log_err) is not None:
            out[linear_err] = abs(out[value] * out[log_err])
    return out


__all__ = ["RATE_COLUMNS", "complete_rates", "finite"]
