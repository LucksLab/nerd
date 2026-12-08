"""Reading ShapeMapper output: profiles, logs and per-read histograms.

These are pure functions over files and rows, used by the mut_count step
(``nerd.steps.mut_count``) and kept apart from it so they can be tested on
plain files.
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


# ---------------------------------------------------------------------------
# Progress: where a running ShapeMapper is, from its log
# ---------------------------------------------------------------------------

#: ``grep -E`` pattern for the log lines that say where ShapeMapper is.
STAGE_PATTERN = r"^(Started ShapeMapper|args:|Running |ShapeMapper run )"
#: ShapeMapper components that run before reads are merged and aligned.
_PREPARING = ("PrimerLocator", "FastaFormatChecker", "BowtieIndexBuilder")


def shapemapper_log_name(sample_name: str) -> str:
    """The log ShapeMapper writes in its working directory for ``--name sample_name``."""
    return "%s_shapemapper_log.txt" % sample_name


_PROFILE_STEPS = ("CalcProfile", "NormProfile")


def shapemapper_progress(lines: Sequence[str]) -> Tuple[str, bool]:
    """(stage, whether the run counts N7 G→A too) from a log's lines matching :data:`STAGE_PATTERN`.

    With ``--N7`` ShapeMapper counts two kinds of mutation in the same pass
    over the reads (``MutationCounter`` and ``MutationCounterGA``), then
    makes the rate profiles twice: CalcProfile and NormProfile for every
    mutation, then again for G→A only. Its second CalcProfile is the stage
    ``counting_n7``. The last run in an appended log is the one read.
    """
    lines = [str(line).strip() for line in lines]
    starts = [i for i, line in enumerate(lines) if line.startswith("Started ShapeMapper")]
    if starts:
        lines = lines[starts[-1]:]
    args = next((line for line in reversed(lines) if line.startswith("args:")), "")
    n7 = " --N7" in " " + args.split("args:", 1)[-1]
    stage = shapemapper_stage(next((line for line in reversed(lines) if not line.startswith("args:")), None))
    if stage == "counting" and n7:
        calcs = sum(1 for line in lines if line.startswith("Running CalcProfile"))
        if calcs >= 2:
            stage = "counting_n7"
    return stage, n7


def shapemapper_stage(last_line: Optional[str]) -> str:
    """The stage of a ShapeMapper run from the last line of its log matching :data:`STAGE_PATTERN`.

    ``started`` (checking the target and building the index), ``aligning``
    (the process group that trims, merges and aligns reads and parses their
    mutations), ``counting`` (turning mutation counts into rate profiles and
    figures), ``counted`` (finished), or ``failed``.
    """
    line = (last_line or "").strip()
    if line.startswith("ShapeMapper run"):
        # "successfully completed", or "completed" after a quality warning; "failed" otherwise
        return "failed" if "fail" in line.lower() or "completed" not in line.lower() else "counted"
    if not line.startswith("Running "):
        return "started"
    component = line[len("Running "):].split(" at ", 1)[0].strip()
    if component.startswith(_PREPARING):
        return "started"
    if component.startswith("process group"):
        return "aligning"
    return "counting"


_TROUBLE = re.compile(r"error|exception|traceback|fail|not found|no such file|cannot|can't|killed|"
                      r"out of memory|oom|permission denied|invalid", re.IGNORECASE)


def failure_reason(log_text: Optional[str], *, limit: int = 3) -> Optional[str]:
    """Why a ShapeMapper run failed, from its log: its last few error lines, joined; None when it says nothing.

    The last run in the log is read. Lines inside ShapeMapper's boxes lose
    their ``|`` prefix; the closing "ShapeMapper run failed at ..." line is
    left out (it says only that it failed). With no error line, the last
    lines of the log are the reason.
    """
    lines = [line.strip().lstrip("|").strip() for line in last_run_lines(log_text or "")]
    lines = [line for line in lines if line and not set(line) <= set("-_/\\`.")]
    if not lines:
        return None
    trouble = [line for line in lines if _TROUBLE.search(line) and not line.startswith("ShapeMapper run failed")
               and not line.startswith("Running ")]
    picked = trouble[-limit:] if trouble else lines[-limit:]
    return " · ".join(dict.fromkeys(line[:300] for line in picked))


# ---------------------------------------------------------------------------
# Alignment metrics (S6): what the log says about merging and aligning reads
# ---------------------------------------------------------------------------

#: A metric: (value, units). Names and units are nerd.store.dictionary.MUT_COUNT_METRICS'.
Metric = Tuple[float, str]

_MESSAGE_HEAD = re.compile(r"^\|\s*(\S+)\s+\((sample|RNA):\s*([^)]*)\)\s+output message:")
_BBMERGE = {
    "pairs": re.compile(r"^Pairs:\s+(\d+)"),
    "joined": re.compile(r"^Joined:\s+(\d+)(?:\s+([\d.]+)%)?"),
    "ambiguous": re.compile(r"^Ambiguous:\s+(\d+)"),
    "no_solution": re.compile(r"^No Solution:\s+(\d+)"),
    "too_short": re.compile(r"^Too Short:\s+(\d+)"),
    "avg_insert": re.compile(r"^Avg Insert:\s+([\d.]+)"),
}
_BOWTIE_LINE = re.compile(r"^(\d+) \(([\d.]+)%\) (.+)$")
_BOWTIE_READS = re.compile(r"^(\d+) reads; of these:")
_BOWTIE_MATES = re.compile(r"^(\d+) mates make up the pairs")
_BOWTIE_OVERALL = re.compile(r"^([\d.]+)% overall alignment rate")


def last_run_lines(text: str) -> List[str]:
    """The lines of the last run in a ShapeMapper log (it appends each run), or every line."""
    lines = (text or "").splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("Started ShapeMapper")]
    return lines[starts[-1]:] if starts else lines


def shapemapper_messages(lines: Sequence[str]) -> List[Tuple[str, str, List[str]]]:
    """(component, sample or RNA, body lines) of each boxed ``output message`` in a ShapeMapper log.

    A message is a ``/````...`` box whose first line names the component and
    its sample (``|Merger (sample: Modified) output message:``); the body is
    the box's ``|`` lines with that prefix removed. Boxes printed inside a
    process group are indented (ShapeMapper 2.3 indents them by two spaces),
    so leading spaces are ignored.
    """
    messages: List[Tuple[str, str, List[str]]] = []
    current: Optional[Tuple[str, str, List[str]]] = None
    for raw in lines:
        raw = raw.lstrip()
        head = _MESSAGE_HEAD.match(raw)
        if head:
            current = (head.group(1), head.group(3).strip(), [])
            messages.append(current)
            continue
        if current is None:
            continue
        if not raw.startswith("|"):
            current = None
            continue
        body = raw[1:]
        current[2].append(body[1:] if body.startswith(" ") else body)
    return messages


def parse_bbmerge(lines: Sequence[str]) -> Dict[str, Metric]:
    """read_pairs, merged_pct, merged_mean_len, too_short and not_merged from a BBMerge summary."""
    found: Dict[str, Tuple[float, Optional[float]]] = {}
    for raw in lines:
        line = raw.strip().lstrip("|").strip()
        for key, pattern in _BBMERGE.items():
            match = pattern.match(line)
            if match and key not in found:
                pct = match.group(2) if key == "joined" and match.lastindex and match.lastindex >= 2 else None
                found[key] = (float(match.group(1)), float(pct) if pct else None)
    metrics: Dict[str, Metric] = {}
    if "pairs" in found:
        metrics["read_pairs"] = (found["pairs"][0], "pairs")
    if "joined" in found:
        joined, pct = found["joined"]
        if pct is None and found.get("pairs", (0.0, None))[0] > 0:
            pct = 100.0 * joined / found["pairs"][0]
        if pct is not None:
            metrics["merged_pct"] = (pct, "%")
    if "avg_insert" in found:
        metrics["merged_mean_len"] = (found["avg_insert"][0], "nt")
    if "too_short" in found:
        metrics["too_short"] = (found["too_short"][0], "pairs")
    if "ambiguous" in found or "no_solution" in found:
        metrics["not_merged"] = (found.get("ambiguous", (0.0, None))[0] + found.get("no_solution", (0.0, None))[0],
                                 "pairs")
    return metrics


def parse_bowtie2(lines: Sequence[str]) -> Dict[str, Metric]:
    """aligned_pct, aligned_once_pct, aligned_multi_pct and not_aligned_pct from a bowtie2 summary.

    The percentages count reads as bowtie2's overall alignment rate does:
    each merged (unpaired) read once and each mate of an unmerged pair once,
    a concordant or discordant pair counting both its mates.
    """
    counts: Dict[str, float] = {}
    section = None
    overall: Optional[float] = None
    seen = False
    for raw in lines:
        line = raw.strip().lstrip("|").strip()
        if _BOWTIE_READS.match(line):
            if seen:
                break  # a second summary: another sample's
            seen = True
            continue
        if not seen:
            continue
        match = _BOWTIE_OVERALL.match(line)
        if match:
            overall = float(match.group(1))
            break
        match = _BOWTIE_MATES.match(line)
        if match:
            section = "mates"
            continue
        match = _BOWTIE_LINE.match(line)
        if not match:
            continue
        n, text = float(match.group(1)), match.group(3)
        if text.startswith("were paired"):
            section, counts["paired"] = "paired", n
        elif text.startswith("were unpaired"):
            section, counts["unpaired"] = "unpaired", n
        elif text.startswith("aligned concordantly 0 times"):
            counts["conc0"] = n
        elif text.startswith("aligned concordantly exactly 1 time"):
            counts["conc1"] = n
        elif text.startswith("aligned concordantly >1 times"):
            counts["conc_multi"] = n
        elif text.startswith("aligned discordantly 1 time"):
            counts["disc1"] = n
        elif section in ("mates", "unpaired"):
            prefix = "m" if section == "mates" else "u"
            if text.startswith("aligned 0 times"):
                counts[prefix + "0"] = n
            elif text.startswith("aligned exactly 1 time"):
                counts[prefix + "1"] = n
            elif text.startswith("aligned >1 times"):
                counts[prefix + "_multi"] = n
    if not seen:
        return {}
    total = 2 * counts.get("paired", 0.0) + counts.get("unpaired", 0.0)
    metrics: Dict[str, Metric] = {}
    if total > 0:
        once = 2 * counts.get("conc1", 0.0) + 2 * counts.get("disc1", 0.0) + counts.get("m1", 0.0) \
            + counts.get("u1", 0.0)
        multi = 2 * counts.get("conc_multi", 0.0) + counts.get("m_multi", 0.0) + counts.get("u_multi", 0.0)
        # Every read bowtie2 was given aligned once, more than once, or not at all.
        zero = max(total - once - multi, 0.0)
        metrics["aligned_once_pct"] = (100.0 * once / total, "%")
        metrics["aligned_multi_pct"] = (100.0 * multi / total, "%")
        metrics["not_aligned_pct"] = (100.0 * zero / total, "%")
        if overall is None:
            overall = 100.0 * (once + multi) / total
    if overall is not None:
        metrics["aligned_pct"] = (overall, "%")
    return metrics


def alignment_metrics(text: str, sample: str = "Modified") -> Dict[str, Metric]:
    """Read merging and alignment metrics from a counting log, by nerd's tool-independent names.

    For ShapeMapper 2 the last run's ``Merger`` (BBMerge) and
    ``BowtieAligner`` (bowtie2) messages of ``sample`` give ``read_pairs``,
    ``merged_pct``, ``merged_mean_len``, ``too_short``, ``not_merged``,
    ``aligned_pct``, ``aligned_once_pct``, ``aligned_multi_pct`` and
    ``not_aligned_pct``; a log without those boxes is searched for a plain
    BBMerge or bowtie2 summary. A metric the log does not report is left out
    (ShapeMapper 2's log never reports ``counted_reads``).
    """
    lines = last_run_lines(text)
    messages = shapemapper_messages(lines)

    def body(component: str) -> Optional[List[str]]:
        chosen = [m for m in messages if m[0] == component]
        for _, who, found in chosen:
            if who == sample:
                return found
        return chosen[0][2] if chosen else None

    merger = body("Merger")
    aligner = body("BowtieAligner")
    metrics: Dict[str, Metric] = {}
    metrics.update(parse_bbmerge(merger if merger is not None else lines))
    metrics.update(parse_bowtie2(aligner if aligner is not None else lines))
    return metrics


def profile_metrics(depths: Sequence[int], rates: Sequence[Optional[float]]) -> Dict[str, Metric]:
    """median_depth and median_mutation_rate of an imported modrate profile (sites without a rate skipped)."""
    metrics: Dict[str, Metric] = {}
    if depths:
        metrics["median_depth"] = (float(qc.median(list(depths))), "reads")
    finite = [float(rate) for rate in rates if rate is not None and not math.isnan(float(rate))]
    if finite:
        metrics["median_mutation_rate"] = (float(qc.median(finite)), "dimensionless")
    return metrics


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
    "find_profile", "find_shapemapper_log", "STAGE_PATTERN", "shapemapper_log_name", "shapemapper_stage", "shapemapper_progress", "failure_reason", "parse_shapemapper_log", "extract_mutation_histograms",
    "Metric", "last_run_lines", "shapemapper_messages", "parse_bbmerge", "parse_bowtie2", "alignment_metrics",
    "profile_metrics",
    "parse_histogram_records", "write_histogram_file", "safe_float", "rate_columns", "ProfileMatch",
    "match_profile", "read_depth_observations",
]
