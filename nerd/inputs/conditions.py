"""Parse the values a sample row is written with.

Everything here is a pure function from text (or a number) to a value, and
raises :class:`ValueError` with one plain line when the text is wrong. The
callers turn that line into an issue with the row and column it came from.

* Concentrations: a number and a unit, ``10mM``. Units are M, mM, uM (also
  written µM or μM) and nM. Case matters, since mM and MM differ.
* Additives: ``ZTP:1mM;MgCl2:10mM`` (``=`` works in place of ``:``).
* ``varies``: ``time``, ``temperature``, ``probe_concentration`` or
  ``additive:<name or ID>``.
* Replicates: a positive integer, or a letter (``a`` is 1, ``b`` is 2, ...).
* ``treated``: 1/0, true/false, yes/no.

This module imports nothing from the rest of :mod:`nerd.inputs`, so the
sample-sheet checks in :mod:`nerd.sheetbuilder` can use it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from nerd.specs.base import suggest

#: Concentration unit -> its size in mol/L, as a decimal string.
UNITS: Dict[str, str] = {"M": "1", "mM": "1e-3", "uM": "1e-6", "nM": "1e-9"}
#: Other spellings of a unit -> the canonical one.
UNIT_ALIASES: Dict[str, str] = {"µM": "uM", "μM": "uM"}
UNIT_HINT = "Write a number and a unit (M, mM, uM or nM), e.g. 10mM."

VARIES_CONDITIONS: Tuple[str, ...] = ("time", "temperature", "probe_concentration")
ADDITIVE_PREFIX = "additive:"
_VARIES_ALIASES = {
    "reaction_time": "time", "reaction_time_s": "time",
    "temperature_c": "temperature",
    "probe_conc": "probe_concentration", "probe_concentration_m": "probe_concentration",
}
VARIES_HINT = ("Write one of time, temperature, probe_concentration or additive:<name>, "
               "e.g. additive:ZTP.")

_AMOUNT = re.compile(r"^\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*([A-Za-zµμ]*)\s*$")
_ADDITIVE_ITEM = re.compile(r"^\s*([^:=]*[^:=\s])\s*[:=]\s*(\S.*?)\s*$")
_TRUE = {"1", "1.0", "true", "t", "yes", "y"}
_FALSE = {"0", "0.0", "false", "f", "no", "n"}


@dataclass(frozen=True)
class Amount:
    """A concentration as written: ``value`` in ``unit`` (unit None when not given)."""

    value: float
    unit: Optional[str]

    @property
    def molar(self) -> Optional[float]:
        return None if self.unit is None else to_molar(self.value, self.unit)

    def text(self) -> str:
        return "%s%s" % (format_number(self.value), self.unit or "")


@dataclass(frozen=True)
class AdditiveAmount:
    """One additive of a sample as written: the name (or ID) and its amount."""

    ref: str
    amount: Amount


def is_blank(value: Any) -> bool:
    """None, an empty string, or NaN (spreadsheets write NaN for an empty cell)."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() in ("", "NaN", "nan")


def format_number(value: float) -> str:
    """``1.0`` -> ``1``, ``0.5`` -> ``0.5``: numbers as a person would write them."""
    return ("%.10g" % value) if not float(value).is_integer() else str(int(value))


def canonical_unit(unit: str) -> str:
    """The canonical spelling of a concentration unit, or ValueError naming the units."""
    text = UNIT_ALIASES.get(unit, unit)
    if text in UNITS:
        return text
    # Case is what usually goes wrong (10mm, 10MM), so match ignoring it.
    same = [known for known in UNITS if known.lower() == text.lower()]
    guess = " Did you mean %r?" % same[0] if same else suggest(text, UNITS)
    raise ValueError("unit %r is not one of M, mM, uM, nM.%s" % (unit, guess))


def to_molar(value: float, unit: str) -> float:
    # Decimal keeps 50uM as 5e-05 rather than 4.9999999999999996e-05.
    return float(Decimal(repr(float(value))) * Decimal(UNITS[canonical_unit(unit)]))


def parse_amount(text: Any, *, unit_required: bool = True) -> Amount:
    """``'10mM'`` -> ``Amount(10.0, 'mM')``. A bare number is allowed only when
    ``unit_required`` is false (the additive's default unit fills it in)."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        if unit_required:
            raise ValueError("%s has no unit. %s" % (format_number(float(text)), UNIT_HINT))
        return Amount(_finite(float(text), str(text)), None)
    match = _AMOUNT.match(str(text or ""))
    if not match:
        raise ValueError("%r is not a concentration. %s" % (text, UNIT_HINT))
    number, unit = match.groups()
    value = _finite(float(number), str(text))
    if value < 0:
        raise ValueError("%r is negative; a concentration is 0 or more." % text)
    if not unit:
        if unit_required:
            raise ValueError("%r has no unit. %s" % (text, UNIT_HINT))
        return Amount(value, None)
    return Amount(value, canonical_unit(unit))


def parse_additives(value: Any) -> List[AdditiveAmount]:
    """``'ZTP:1mM;MgCl2:10mM'`` -> one :class:`AdditiveAmount` per additive.

    Also accepts a mapping ``{name: '1mM'}`` or a list of
    ``{additive, concentration, unit}`` mappings (the dict API). An empty
    value is no additives. A bare number keeps ``unit=None`` so the
    additive's default unit can fill it in later.
    """
    if is_blank(value):
        return []
    items: List[Tuple[str, Any]] = []
    if isinstance(value, dict):
        items = [(str(name), amount) for name, amount in value.items()]
    elif isinstance(value, (list, tuple)):
        for entry in value:
            if not isinstance(entry, dict):
                raise ValueError("each additive must be a mapping with additive, concentration "
                                 "and unit; got %r." % (entry,))
            unknown = sorted(set(entry) - {"additive", "concentration", "unit"})
            if unknown:
                raise ValueError("unknown additive key %r.%s" % (
                    unknown[0], suggest(unknown[0], ("additive", "concentration", "unit"))))
            if is_blank(entry.get("additive")) or is_blank(entry.get("concentration")):
                raise ValueError("each additive needs additive and concentration; got %r." % (entry,))
            amount = entry["concentration"]
            if not is_blank(entry.get("unit")):
                amount = "%s%s" % (entry["concentration"], entry["unit"])
            items.append((str(entry["additive"]), amount))
    else:
        for part in str(value).split(";"):
            if not part.strip():
                continue
            match = _ADDITIVE_ITEM.match(part)
            if not match:
                raise ValueError("%r is not NAME:CONCENTRATION. Write additives like "
                                 "ZTP:1mM;MgCl2:10mM." % part.strip())
            items.append((match.group(1), match.group(2)))
    parsed: List[AdditiveAmount] = []
    seen: Dict[str, str] = {}
    for name, amount in items:
        key = name.strip().lower()
        if key in seen:
            raise ValueError("additive %r is listed twice." % name.strip())
        seen[key] = name
        try:
            parsed.append(AdditiveAmount(name.strip(), parse_amount(amount, unit_required=False)))
        except ValueError as exc:
            raise ValueError("additive %s: %s" % (name.strip(), exc)) from None
    return parsed


def format_additives(additives: List[Tuple[str, float, str]]) -> str:
    """``[('ZTP', 1.0, 'mM')]`` -> ``'ZTP:1mM'``, the sheet spelling."""
    return ";".join("%s:%s%s" % (name, format_number(value), unit) for name, value, unit in additives)


def parse_varies(value: Any) -> Optional[str]:
    """The declared condition, normalized: ``time``, ``temperature``,
    ``probe_concentration`` or ``additive:<ref>`` (the ref as written). Blank is None."""
    if is_blank(value):
        return None
    text = str(value).strip()
    lowered = text.lower()
    if lowered.startswith(ADDITIVE_PREFIX):
        ref = text[len(ADDITIVE_PREFIX):].strip()
        if not ref:
            raise ValueError("varies %r names no additive. %s" % (text, VARIES_HINT))
        return ADDITIVE_PREFIX + ref
    lowered = _VARIES_ALIASES.get(lowered, lowered)
    if lowered in VARIES_CONDITIONS:
        return lowered
    choices = list(VARIES_CONDITIONS) + [ADDITIVE_PREFIX + "<name>"]
    raise ValueError("varies %r is not a condition.%s %s" % (text, suggest(lowered, choices), VARIES_HINT))


def parse_replicate(value: Any) -> int:
    """``2`` or ``'2'`` -> 2; ``'a'`` -> 1, ``'b'`` -> 2 (case ignored)."""
    if isinstance(value, bool):
        raise ValueError("replicate %r is not a number or a letter." % (value,))
    text = str(value).strip()
    if re.fullmatch(r"[A-Za-z]", text):
        return ord(text.lower()) - ord("a") + 1
    try:
        number = float(text)
    except ValueError:
        raise ValueError("replicate %r is not a number or a letter (a is 1, b is 2, ...)." % text) from None
    if not number.is_integer() or number < 1:
        raise ValueError("replicate %r must be a whole number from 1, or a letter." % text)
    return int(number)


def parse_treated(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in _TRUE:
        return 1
    if text in _FALSE:
        return 0
    raise ValueError("treated %r must be 1 or 0 (true or false)." % value)


def parse_number(value: Any, what: str) -> float:
    if isinstance(value, bool):
        raise ValueError("%s %r is not a number." % (what, value))
    try:
        number = float(str(value).strip()) if not isinstance(value, (int, float)) else float(value)
    except ValueError:
        raise ValueError("%s %r is not a number." % (what, value)) from None
    return _finite(number, "%s %r" % (what, value))


def _finite(number: float, written: str) -> float:
    if math.isnan(number) or math.isinf(number):
        raise ValueError("%s is not a finite number." % written)
    return number


def condition_key(value: Optional[float]) -> Optional[float]:
    """A value rounded to 10 significant digits, so 0.015852692 written two
    ways compares equal; None stays None."""
    if value is None:
        return None
    return float("%.10g" % value)


__all__ = [
    "Amount", "AdditiveAmount", "UNITS", "VARIES_CONDITIONS", "ADDITIVE_PREFIX",
    "UNIT_HINT", "VARIES_HINT", "is_blank", "format_number", "canonical_unit", "to_molar",
    "parse_amount", "parse_additives", "format_additives", "parse_varies", "parse_replicate",
    "parse_treated", "parse_number", "condition_key",
]
