"""Read a CSV or TSV sheet the way ``nerd create samples`` reads it."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple


def read_table(path: Path) -> Tuple[List[str], List[Tuple[int, Dict[str, str]]]]:
    """Return (header, [(line_number, row), ...]).

    Same rules as create: UTF-8 with an optional BOM, and the delimiter is
    sniffed between comma and tab only. Line numbers are 1-based file lines,
    so a message can point at the line a spreadsheet shows.
    """
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(8192)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t")
        except csv.Error:
            first = sample.splitlines()[0] if sample else ""
            dialect = csv.excel_tab if first.count("\t") > first.count(",") else csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        header = [name.strip() for name in (reader.fieldnames or []) if name is not None]
        rows: List[Tuple[int, Dict[str, str]]] = []
        for raw in reader:
            rows.append((reader.line_num, raw))
    return header, rows
