"""CSV exports for persisted NERD analysis results.

The rows come from :mod:`nerd.query.probe`, which reads the canonical views,
so ``nerd export`` and the web UI report the same best fit per site.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, TextIO

from nerd.query.probe import (
    MUT_COUNT_COLUMNS,
    PROBE_TIMECOURSE_COLUMNS,
    mut_count_rows,
    probe_timecourse_rows,
)


__all__ = [
    "MUT_COUNT_COLUMNS",
    "PROBE_TIMECOURSE_COLUMNS",
    "mut_count_rows",
    "probe_timecourse_rows",
    "write_csv",
]


def write_csv(
    rows: Iterable[Dict[str, Any]],
    fieldnames: Sequence[str],
    output: Optional[Path],
    *,
    stdout: Optional[TextIO] = None,
) -> Optional[Path]:
    """Write rows to ``output`` or stdout when output is omitted."""
    handle: TextIO
    should_close = False
    if output is None:
        handle = stdout or sys.stdout
    else:
        output = output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        handle = output.open("w", encoding="utf-8", newline="")
        should_close = True
    try:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if should_close:
            handle.close()
    return output
