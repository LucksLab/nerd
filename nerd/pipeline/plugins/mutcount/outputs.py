"""Reading ShapeMapper output: profiles, logs and per-read histograms.

These are pure functions over files and rows, shared by the mut_count task
(``nerd.pipeline.tasks.mut_count``) and the 0.3 mut_count step
(``nerd.steps.mut_count``), so both import the same profiles the same way.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from nerd import qc


def find_profile(sample_dir: Path, run_dir: Path, sample_name: str, ga: bool = False) -> Optional[Path]:
    """The sample's ``*_profile.txt`` (or ``*_profile.txtga`` with ``ga``), or None.

    The sample directory is searched first. Under ``run_dir`` a file must
    carry the sample name, because the run directory holds every sample.
    ShapeMapper's own ``shapemapper_temp`` copies are ignored.
    """
    suffix = "_profile.txtga" if ga else "_profile.txt"
    for root in (sample_dir, run_dir):
        if not root.exists():
            continue
        try:
            candidates = sorted(root.rglob(f"*{suffix}"))
        except Exception:
            candidates = []
        for candidate in candidates:
            posix = candidate.as_posix()
            if "shapemapper_temp" in posix:
                continue
            if ga:
                if not candidate.name.endswith("_profile.txtga"):
                    continue
            else:
                if candidate.name.endswith(".txtga"):
                    continue
            if sample_name not in candidate.name and root is run_dir:
                continue
            return candidate
    return None


def find_shapemapper_log(run_dir: Path, sample_dir: Path, sample_name: str) -> Optional[Path]:
    candidates = [
        run_dir / f"{sample_name}_shapemapper_log.txt",
        sample_dir / f"{sample_name}_shapemapper_log.txt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    matches = sorted(run_dir.glob(f"*{sample_name}*shapemapper_log*.txt"))
    if matches:
        return matches[0]
    matches = sorted(sample_dir.glob("*shapemapper_log*.txt"))
    if matches:
        return matches[0]
    return None


def parse_shapemapper_log(log_path: Optional[Path]) -> Dict[str, Any]:
    """Version, start time, arguments and mutation histograms from the last run in a log."""
    if not log_path or not log_path.exists():
        return {}
    try:
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return {}

    indices = [i for i, line in enumerate(lines) if line.startswith("Started ShapeMapper")]
    if not indices:
        return {}
    block = lines[indices[-1]:]
    header = block[0].strip()
    run_datetime = ""
    software_version = ""
    if " at " in header:
        left, right = header.split(" at ", 1)
        run_datetime = right.strip()
        parts = left.split()
        if len(parts) >= 3:
            software_version = parts[2]
    args_line = next((line for line in block if line.strip().startswith("args:")), "")
    args_text = ""
    if args_line:
        args_text = args_line.split("args:", 1)[1].strip()
    arg_map: Dict[str, Optional[str]] = {}
    if args_text:
        for chunk in args_text.split(" --"):
            chunk = chunk.strip()
            if not chunk:
                continue
            if chunk.startswith("--"):
                chunk = chunk[2:]
            if " " in chunk:
                flag, value = chunk.split(" ", 1)
                arg_map[flag] = value.strip()
            else:
                arg_map[chunk] = None
    histograms = extract_mutation_histograms(lines)
    return {
        "run_datetime": run_datetime,
        "software_version": software_version,
        "run_args": args_text,
        "untreated": arg_map.get("untreated"),
        "denatured": arg_map.get("denatured"),
        "r1": arg_map.get("R1"),
        "histograms": histograms,
    }


def extract_mutation_histograms(lines: List[str]) -> Dict[str, List[Tuple[int, float]]]:
    hist_data: Dict[str, List[Tuple[int, float]]] = {}
    current: Optional[str] = None
    collecting = False
    header_skip = 0
    buffer: List[str] = []

    def _finalize() -> None:
        nonlocal buffer, current
        if current and buffer:
            parsed = parse_histogram_records(buffer)
            if parsed:
                hist_data[current] = parsed
        buffer = []

    for raw_line in lines:
        line = raw_line.rstrip("\n")
        if "MutationCounterGA_Modified" in line:
            if collecting:
                _finalize()
            current = "GAmodrate"
            collecting = False
            header_skip = 0
            continue
        if "MutationCounter_Modified" in line and "MutationCounterGA_Modified" not in line:
            if collecting:
                _finalize()
            current = "modrate"
            collecting = False
            header_skip = 0
            continue
        if current is None:
            continue
        stripped = line.strip()
        if stripped.startswith("| Mutations per read"):
            if collecting:
                _finalize()
            collecting = True
            header_skip = 0
            buffer = []
            continue
        if not collecting:
            continue
        if stripped.startswith("| --------------------"):
            if header_skip < 2:
                header_skip += 1
                continue
            _finalize()
            collecting = False
            header_skip = 0
            continue
        if header_skip < 2:
            header_skip += 1
            continue
        buffer.append(line)

    if collecting and buffer:
        _finalize()

    return hist_data


def parse_histogram_records(lines: List[str]) -> List[Tuple[int, float]]:
    data: List[Tuple[int, float]] = []
    for line in lines:
        if "|" not in line:
            continue
        payload = line.split("|", 1)[1].strip()
        if not payload:
            continue
        parts = re.split(r"\s+", payload)
        if len(parts) < 2:
            continue
        try:
            bin_left = int(parts[0])
            frequency = float(parts[1])
        except ValueError:
            continue
        data.append((bin_left, frequency))
    return data


def write_histogram_file(path: Path, data: List[Tuple[int, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("bin_left\tfrequency\n")
        for bin_left, frequency in data:
            handle.write(f"{bin_left}\t{frequency:.6f}\n")


def safe_float(value: Any) -> Optional[float]:
    """A float, or None for blanks, 'nan' and anything that is not a number."""
    if value is None:
        return None
    if isinstance(value, str):
        val = value.strip()
        if not val or val.lower() == "nan":
            return None
    else:
        val = value
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num):
        return None
    return num


def rate_columns(untreated_arg: Any, treated: int) -> Tuple[str, str]:
    """Profile columns (rate, read depth) to import for one sample.

    A run given ``--untreated`` reports the untreated sample in the
    ``Untreated_*`` columns, so an untreated sample reads those.
    """
    if bool(untreated_arg) and int(treated) == 0:
        return "Untreated_rate", "Untreated_read_depth"
    return "Modified_rate", "Modified_read_depth"


@dataclass(frozen=True)
class ProfileMatch:
    """A profile checked against a construct.

    ``problem`` is None when every row matched, ``"length"`` when the row
    count differs from the construct, ``"sequence"`` when the joined bases
    differ, and ``"base"`` when one base differs after trimming. ``values`` holds one (rate, read depth) per nucleotide when
    there is no problem.
    """

    problem: Optional[str]
    values: Tuple[Tuple[Optional[float], int], ...] = ()


def match_profile(
    profile_rows: Sequence[Mapping[str, Any]],
    bases: Sequence[str],
    value_column: str,
    depth_column: str,
) -> ProfileMatch:
    """Check a parsed profile against the construct's bases and read its values.

    Bases compare case-insensitively with T and U equal. The rate is None
    for blank or ``nan`` cells; a missing depth reads as 0.
    """
    if len(profile_rows) != len(bases):
        return ProfileMatch("length")
    db_sequence = "".join(bases).upper().replace("T", "U")
    profile_sequence = "".join((row.get("Sequence") or "") for row in profile_rows).upper().replace("T", "U")
    if profile_sequence != db_sequence:
        return ProfileMatch("sequence")
    values: List[Tuple[Optional[float], int]] = []
    for base, row in zip(bases, profile_rows):
        base_profile = str(row.get("Sequence") or "").strip().upper().replace("T", "U")
        base_db = str(base or "").strip().upper().replace("T", "U")
        if base_profile != base_db:
            return ProfileMatch("base")
        fmod_value = safe_float(row.get(value_column))
        depth_value = safe_float(row.get(depth_column))
        read_depth = int(round(depth_value)) if depth_value is not None else 0
        values.append((fmod_value, read_depth))
    return ProfileMatch(None, tuple(values))


def read_depth_observations(
    depths: Sequence[int],
    *,
    floor: Optional[float],
    item: Optional[str],
    entity: Any,
) -> List[Dict[str, Any]]:
    """The per-sample read-depth QC observations of the mut_count catalog.

    ``below_depth_floor_fraction`` is observed only when ``floor`` is set.
    """
    observations = [
        qc.observe("read_depth_median", qc.median(depths), item=item, entity=entity),
        qc.observe("read_depth_min", min(depths), item=item, entity=entity),
        qc.observe("zero_depth_fraction", sum(1 for d in depths if d <= 0) / len(depths),
                   item=item, entity=entity),
    ]
    if floor is None:
        observations.append(qc.observe(
            "below_depth_floor_fraction", None, item=item, entity=entity,
            message="Set below_depth_floor_fraction.floor to observe this fraction."))
    else:
        observations.append(qc.observe(
            "below_depth_floor_fraction", sum(1 for d in depths if d < floor) / len(depths),
            item=item, entity=entity))
    return observations


__all__ = [
    "find_profile", "find_shapemapper_log", "parse_shapemapper_log", "extract_mutation_histograms",
    "parse_histogram_records", "write_histogram_file", "safe_float", "rate_columns", "ProfileMatch",
    "match_profile", "read_depth_observations",
]
