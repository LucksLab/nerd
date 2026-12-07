"""A construct's nucleotides: the site number and region of every base.

Site numbers are part of what a construct is: every reactivity and rate is
reported per site, so two projects that number one construct differently
cannot be compared. They come from one of two places:

* an ``nt_info`` CSV (columns ``site,base,base_region``), as today's create
  config gives one; or
* the sequence's case, by default: lowercase-UPPERCASE-lowercase marks the
  5' flank (region 0), the target (1) and the 3' flank (2), and sites run 1..N.

A lab registry construct entry stores numbering that differs from the default
as two short strings, so the entry stays readable::

    sites: -19..-1,1..36,61..85
    regions: 0000000000000000000111...222

The bases always come from the sequence (upper case, T written as U), so an
``nt_info`` whose bases disagree with the sequence is refused.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

#: (site, base, base_region)
Nucleotide = Tuple[int, str, str]

_ALLOWED = set("ACGTUacgtu")
_REGIONS = {"0", "1", "2"}


def _base(char: str) -> str:
    base = char.upper()
    return "U" if base == "T" else base


def default_nucleotides(sequence: str) -> List[Nucleotide]:
    """Sites 1..N with regions from the sequence's case (see the module docstring).

    Raises ValueError for a sequence that is all lowercase or has more than
    three case runs, as the 0.2 ``create`` did.
    """
    seq = re.sub(r"\s+", "", str(sequence or ""))
    if not seq:
        raise ValueError("A construct needs a sequence.")
    bad = sorted({char for char in seq if char not in _ALLOWED})
    if bad:
        raise ValueError("sequence has characters other than A, C, G, T, U: %s." % "".join(bad))
    runs: List[int] = []
    current = 0
    for index, char in enumerate(seq):
        if index and char.isupper() != seq[index - 1].isupper():
            current += 1
        runs.append(current)
    last = runs[-1]
    if last > 2:
        raise ValueError("the sequence has more than three case runs; write it as "
                         "lowercase-UPPERCASE-lowercase (5' flank, target, 3' flank), or give nt_info.")
    upper = [seq[runs.index(run)].isupper() for run in range(last + 1)]
    if last == 2:
        if not upper[1]:
            raise ValueError("the middle of a lowercase-UPPERCASE-lowercase sequence must be uppercase.")
        mapping = {0: "0", 1: "1", 2: "2"}
    elif last == 1:
        mapping = {0: "1", 1: "2"} if upper[0] else {0: "0", 1: "1"}
    else:
        if not upper[0]:
            raise ValueError("the sequence is all lowercase; write the target in UPPERCASE, "
                             "or give nt_info.")
        mapping = {0: "1"}
    return [(index + 1, _base(char), mapping[run]) for index, (char, run) in enumerate(zip(seq, runs))]


def read_nt_info(path: Path) -> List[Nucleotide]:
    """Read an nt_info CSV (``site,base,base_region``; a BOM and header case are ignored)."""
    rows: List[Nucleotide] = []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = {(name or "").strip().lstrip("﻿").lower(): name for name in reader.fieldnames or []}
        missing = sorted({"site", "base", "base_region"} - set(header))
        if missing:
            raise ValueError("%s has no %s column; nt_info needs site, base and base_region."
                             % (path, ", ".join(missing)))
        for raw in reader:
            line = reader.line_num
            site_text = str(raw.get(header["site"]) or "").strip()
            base_text = str(raw.get(header["base"]) or "").strip()
            region = str(raw.get(header["base_region"]) or "").strip()
            if not (site_text or base_text or region):
                continue
            try:
                site = int(site_text)
            except ValueError:
                raise ValueError("%s line %d: site %r is not a whole number." % (path, line, site_text)) from None
            if len(base_text) != 1 or base_text not in _ALLOWED:
                raise ValueError("%s line %d: base %r is not one of A, C, G, T, U." % (path, line, base_text))
            if region not in _REGIONS:
                raise ValueError("%s line %d: base_region %r is not 0, 1 or 2." % (path, line, region))
            rows.append((site, _base(base_text), region))
    if not rows:
        raise ValueError("%s has no nucleotides." % path)
    if not any(region == "1" for _, _, region in rows):
        raise ValueError("%s has no base_region 1 (target) rows." % path)
    sites = [site for site, _, _ in rows]
    # Sites must run down the sequence, so that a site and its base pair up
    # however the rows are read back.
    if any(later <= earlier for earlier, later in zip(sites, sites[1:])):
        raise ValueError("%s: sites must increase from one row to the next." % path)
    return rows


def check_order(sites: Sequence[int]) -> None:
    """Raise ValueError unless site numbers increase along the sequence.

    nerd keeps a construct's nucleotides by site and writes ShapeMapper's
    reference in site order, so a number out of order (0.2 allowed an
    inserted base numbered 99 between 25 and 26) would move that base.
    """
    for index in range(1, len(sites)):
        if sites[index] <= sites[index - 1]:
            raise ValueError(
                "site numbers must increase along the sequence, but base %d is site %d and base %d is site %d. "
                "Number an inserted base in order and shift the sites on one side of it."
                % (index, sites[index - 1], index + 1, sites[index]))


def check_against_sequence(rows: Sequence[Nucleotide], sequence: str) -> None:
    """Raise ValueError unless ``rows`` spell ``sequence`` (case and U/T ignored) with increasing sites."""
    bases = "".join(_base(char) for char in re.sub(r"\s+", "", sequence))
    given = "".join(base for _, base, _ in rows)
    if len(given) != len(bases):
        raise ValueError("nt_info has %d nucleotides but the sequence has %d." % (len(given), len(bases)))
    if given != bases:
        first = next(index for index, (a, b) in enumerate(zip(given, bases)) if a != b)
        raise ValueError("nt_info base %d is %s but the sequence has %s there." % (
            first + 1, given[first], bases[first]))
    check_order([site for site, _, _ in rows])


def encode_sites(sites: Sequence[int]) -> str:
    """``[-2, -1, 1, 2, 3, 7]`` -> ``'-2..-1,1..3,7'``."""
    parts: List[str] = []
    start = previous = None
    for site in sites:
        if start is None:
            start = previous = site
            continue
        if site == previous + 1:
            previous = site
            continue
        parts.append(_range(start, previous))
        start = previous = site
    if start is not None:
        parts.append(_range(start, previous))
    return ",".join(parts)


def _range(start: int, end: int) -> str:
    return str(start) if start == end else "%d..%d" % (start, end)


def decode_sites(text: str) -> List[int]:
    sites: List[int] = []
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        match = re.fullmatch(r"(-?\d+)(?:\.\.(-?\d+))?", part)
        if not match:
            raise ValueError("sites %r is not a list of ranges like -19..-1,1..36." % text)
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) is not None else start
        if end < start:
            raise ValueError("sites range %r runs backwards." % part)
        sites.extend(range(start, end + 1))
    return sites


def compact(rows: Sequence[Nucleotide]) -> Tuple[str, str]:
    """(sites, regions) strings for a registry entry."""
    return encode_sites([site for site, _, _ in rows]), "".join(region for _, _, region in rows)


def expand(sequence: str, sites: Optional[str], regions: Optional[str]) -> List[Nucleotide]:
    """The nucleotides of a registry entry: its own numbering, else the default."""
    if not sites and not regions:
        return default_nucleotides(sequence)
    site_list = decode_sites(sites or "")
    region_text = str(regions or "")
    bases = [_base(char) for char in re.sub(r"\s+", "", sequence)]
    if not (len(site_list) == len(region_text) == len(bases)):
        raise ValueError("sites (%d), regions (%d) and the sequence (%d) differ in length."
                         % (len(site_list), len(region_text), len(bases)))
    if set(region_text) - _REGIONS:
        raise ValueError("regions may hold only 0, 1 and 2.")
    check_order(site_list)
    return [(site, base, region) for site, base, region in zip(site_list, bases, region_text)]


__all__ = [
    "Nucleotide", "default_nucleotides", "read_nt_info", "check_against_sequence", "check_order",
    "encode_sites", "decode_sites", "compact", "expand",
]
