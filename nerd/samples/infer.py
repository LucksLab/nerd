"""``nerd samples infer``: a sample sheet from a FASTQ directory and patterns.

The same steps the web UI's create flow takes, without its session:

1. list the FASTQs (``scan_directory`` locally, ``list_remote_directory``
   for ``remote_hpc:<alias>``) and pair them into rows (``fastq_scan``);
2. parse each sample name with the first pattern that matches it
   (``apply_patterns``);
3. set constant columns (``batch_fill``, from ``--set col=val``);
4. derive reaction groups and, with a ladder, reaction times from the
   timepoint index (``GroupSet.derive``/``apply``);
5. write the CSV with ``SAMPLE_COLUMNS`` (plus ``additives`` or ``varies``
   when ``--set`` fills them). A local ``fq_dir`` is written
   relative to the output CSV, because that is what it resolves against.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from nerd.fastq_sources import (
    LOCAL, SRA, FastqSourceError, list_remote_directory, normalize_source, profile_for_source,
)
from nerd.sheetbuilder import fillers
from nerd.sheetbuilder.export import _write_csv
from nerd.sheetbuilder.groups import GroupSet, parse_ladder_text
from nerd.sheetbuilder.model import ALL_COLUMNS, Sheet, columns_for
from nerd.sheetbuilder.pattern import TokenRegistry, compile_pattern
from nerd.sheetbuilder.pattern.compile import PatternError

from .check import sheet_column

_LISTED = 20


class InferError(ValueError):
    """A usage problem the user fixes by changing the command (exit 2)."""


def list_tokens(tokens_path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    registry = TokenRegistry.load(Path(tokens_path)) if tokens_path else TokenRegistry.for_user()
    out = []
    for name, spec in registry.all().items():
        out.append({
            "token": "[%s]" % name,
            "name": name,
            "column": spec.maps_to,
            "normalize": spec.normalize,
            "scale": spec.scale,
            "values": dict(spec.value_map),
            "description": " ".join((spec.description or "").split()),
        })
    return out


def parse_sets(items: Sequence[str]) -> List[Tuple[str, str]]:
    """Parse ``--set col=val`` items; columns accept create's header aliases."""
    parsed: List[Tuple[str, str]] = []
    for item in items or ():
        if "=" not in item:
            raise InferError("--set expects COLUMN=VALUE, got %r." % item)
        key, value = item.split("=", 1)
        column = sheet_column(key)
        if column is None:
            raise InferError(
                "--set: unknown column %r. Sample columns: %s."
                % (key.strip(), ", ".join(ALL_COLUMNS))
            )
        parsed.append((column, value.strip()))
    return parsed


def _fq_dir_for_sheet(directory: Path, output: Path) -> str:
    """The FASTQ directory as written in the sheet: relative to the sheet."""
    try:
        relative = os.path.relpath(directory, output.parent)
    except ValueError:  # different drives on Windows
        return str(directory)
    return Path(relative).as_posix()


def infer_sheet(
    fastq_dir: str,
    output: Union[str, Path],
    patterns: Sequence[str],
    *,
    source: str = LOCAL,
    sets: Sequence[Tuple[str, str]] = (),
    ladder: Optional[str] = None,
    executors: Optional[Mapping[str, Any]] = None,
    tokens_path: Optional[Union[str, Path]] = None,
    overwrite: bool = False,
    write: bool = True,
) -> Dict[str, Any]:
    """Build and write a sample sheet; return what matched and what did not."""
    output_path = Path(output).expanduser().resolve()
    if write and output_path.exists() and not overwrite:
        raise InferError("%s already exists; pass --force to replace it." % output_path)
    try:
        fq_source = normalize_source(source)
    except FastqSourceError as exc:
        raise InferError(str(exc)) from exc
    if fq_source == SRA:
        raise InferError("The sra source is reserved; use local or remote_hpc:<alias>.")

    registry = TokenRegistry.load(Path(tokens_path)) if tokens_path else TokenRegistry.for_user()
    compiled = []
    for pattern in patterns:
        try:
            compiled.append(compile_pattern(pattern, registry))
        except PatternError as exc:
            raise InferError("Pattern %r: %s" % (pattern, exc)) from exc
    points: List[float] = []
    if ladder is not None:
        points = parse_ladder_text(ladder)
        if not points:
            raise InferError("--ladder needs times in seconds, e.g. 0,30,60,120.")

    if fq_source == LOCAL:
        directory = Path(fastq_dir).expanduser().resolve()
        filenames = fillers.scan_directory(str(directory))  # FileNotFoundError if absent
        fq_dir_value = _fq_dir_for_sheet(directory, output_path)
    else:
        profile = profile_for_source(fq_source, executors or {})
        filenames = [
            name for name in list_remote_directory(fastq_dir, profile)
            if name.lower().endswith(fillers.FASTQ_SUFFIXES)
        ]
        fq_dir_value = fastq_dir  # a path on the remote host, kept as written

    sheet = Sheet()
    scan = fillers.fastq_scan(sheet, filenames, fq_dir_value, fq_source=fq_source)

    # The first pattern that matches a name wins (the web UI's draft reads
    # names the same way, through fillers.apply_patterns).
    read = fillers.apply_patterns(sheet, compiled, registry)
    per_pattern = [{"pattern": entry["pattern"], "matched": entry["matched"]} for entry in read["patterns"]]
    columns_written = set(read["columns_written"])
    warnings = read["warnings"]
    trailing = read["trailing"]
    unmatched = [row for row in sheet.rows if row.unmatched]

    for column, value in sets:
        fillers.batch_fill(sheet, column, value)

    groups = GroupSet()
    derived = groups.derive(sheet)
    if points:
        shared = groups.new_ladder("cli", points)
        for group in groups.groups:
            group.ladder_id = shared.id
    applied = groups.apply(sheet, write_times=bool(points))

    if write:
        columns = columns_for(sheet.rows)
        rows = [{column: row.get(column) for column in columns} for row in sheet.rows]
        _write_csv(output_path, columns, rows)

    return {
        "schema_version": "1.0",
        "output": str(output_path) if write else None,
        "fq_source": fq_source,
        "fq_dir": fq_dir_value,
        "files": scan["total_files"],
        "rows": len(sheet.rows),
        "matched": read["matched"],
        "unmatched": len(unmatched),
        "unmatched_names": [str(r.get("sample_name")) for r in unmatched[:_LISTED]],
        "unpaired_files": scan["unpaired"],
        "trailing": trailing,
        "patterns": per_pattern,
        "pattern_warnings": warnings,
        "columns_written": sorted(columns_written | {c for c, _ in sets}),
        "reaction_groups": derived["groups"],
        "ladder": points or None,
        "reaction_times_written": applied["times_written"],
        "rows_without_timepoint": applied["rows_without_timepoint"] if points else None,
        "timepoints_out_of_range": applied["out_of_range_count"] if points else None,
    }
