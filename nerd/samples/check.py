"""``nerd samples check``: read a sample sheet and report every problem.

The sheet is loaded into a ``sheetbuilder`` ``Sheet`` (headers normalized
through the inputs import's own aliases) and checked with
``sheetbuilder.validate``, the same pass the web UI runs, so the CLI and the
web UI agree on what create will accept. References resolve against the
project's inputs store, the lab registry and any entity sheets given.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from nerd.sheetbuilder.catalog import EntityCatalog
from nerd.sheetbuilder.model import (
    EMPTY, MANUAL, OPTIONAL_ALIASES, OPTIONAL_COLUMNS, SAMPLE_COLUMNS, Row, Sheet,
)
from nerd.sheetbuilder.validate import ERROR, WARNING, validate
from nerd.utils.logging import get_logger

from .table import read_table

log = get_logger(__name__)

# Exit codes shared with QC: 0 clean, 3 warnings only, 1 errors.
EXIT_CLEAN, EXIT_WARNINGS, EXIT_ERRORS = 0, 3, 1


def _sample_key(header: str) -> Optional[str]:
    """The inputs import's sample key for a sheet header (its aliases included)."""
    from nerd.inputs.normalize import _SAMPLE_KEYS

    return _SAMPLE_KEYS.get(header.lower(), _SAMPLE_KEYS.get(header))


def _sheet_columns() -> Dict[str, str]:
    """Inputs sample key -> the sheetbuilder column that holds it."""
    from nerd.inputs.sheets import SHEET_TO_SAMPLE

    return {key: column for column, key in SHEET_TO_SAMPLE.items()}


def sheet_column(header: str) -> Optional[str]:
    """Map a sheet header to its sheetbuilder column, or None if unknown."""
    key = (header or "").strip()
    if not key:
        return None
    if key in SAMPLE_COLUMNS:
        return key
    # additives and varies are read only by the 0.3 inputs import; create's
    # header map does not know them.
    if key.lower() in OPTIONAL_ALIASES:
        return OPTIONAL_ALIASES[key.lower()]
    canonical = _sample_key(key)
    if canonical is None:
        return None
    column = _sheet_columns().get(canonical)
    return column if column in SAMPLE_COLUMNS or column in OPTIONAL_COLUMNS else None


def load_sheet(path: Union[str, Path]) -> Tuple[Sheet, Dict[str, Any]]:
    """Load a samples CSV/TSV into a Sheet.

    Each row's uid is its line number in the file. Blank rows are skipped,
    as create skips them, and a blank ``fq_source`` means ``local``.
    Returns (sheet, info) where info lists the header and unknown columns.
    """
    header, raw_rows = read_table(Path(path))
    mapping: Dict[str, str] = {}
    unknown: List[str] = []
    for name in header:
        column = sheet_column(name)
        if column is None:
            if name:
                unknown.append(name)
            continue
        mapping.setdefault(name, column)
    rows: List[Row] = []
    # Optional columns join a row only when the sheet has them, so a sheet
    # without them loads exactly as before.
    columns = SAMPLE_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in mapping.values()]
    for line, raw in raw_rows:
        values = {column: "" for column in columns}
        for key, value in raw.items():
            if key is None:
                continue
            column = mapping.get(key.strip())
            if column is None:
                continue
            text = (value or "").strip()
            if text and not values[column]:
                values[column] = text
        if not any(v not in ("", "NaN") for v in values.values()):
            continue
        if not values["fq_source"]:
            values["fq_source"] = "local"
        origins = {column: (MANUAL if values[column] else EMPTY) for column in columns}
        rows.append(Row(uid=line, values=values, origins=origins))
    present = sorted(set(mapping.values()))
    return Sheet(rows=rows), {"header": header, "columns": present, "unknown_columns": unknown}


def _stage_records(catalog: EntityCatalog, entity_type: str, records: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    for record in records:
        if isinstance(record, Mapping):
            catalog.stage(entity_type, dict(record))
            count += 1
    return count


# Headers of the constructs, buffers and sequencing-runs sheets -> catalog fields.
_ENTITY_HEADERS: Dict[str, Dict[str, str]] = {
    "construct": {"family": "family", "name": "name", "version": "version", "sequence": "sequence",
                  "disp_name": "disp_name", "display_name": "disp_name"},
    "buffer": {"name": "name", "buffer_name": "name", "ph": "pH", "p_h": "pH", "composition": "composition",
               "disp_name": "disp_name", "display_name": "disp_name"},
    "sequencing_run": {"run_name": "run_name", "name": "run_name", "date": "date", "sequencer": "sequencer",
                       "run_manager": "run_manager", "operator": "run_manager"},
}


def _entity_rows(section: str, path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Rows of a constructs/buffers/sequencing_runs sheet, its headers normalized."""
    headers = _ENTITY_HEADERS[section]
    _, raw_rows = read_table(Path(path))
    rows = []
    for _, raw in raw_rows:
        normalized: Dict[str, Any] = {}
        for key, value in raw.items():
            if key is None or not str(key).strip():
                continue
            field_name = headers.get(str(key).strip().lower(), str(key).strip())
            text = (value or "").strip() if isinstance(value, str) else value
            normalized[field_name] = text if text not in ("", "NaN") else None
        if any(value is not None for value in normalized.values()):
            rows.append(normalized)
    return rows


def project_catalog(project: Any) -> EntityCatalog:
    """What a sheet in ``project`` may reference: its inputs store and the lab registry.

    Lab entries count as defined because an import copies them into the
    project; the joined lab being unavailable just leaves them out.
    """
    from nerd.inputs.issues import Issues
    from nerd.inputs.registry import lab_entries, lab_runs
    from nerd.settings.errors import SettingsError
    from nerd.settings.lab import load_lab
    from nerd.settings.user import load_user_config
    from nerd.store.connect import open_store
    from nerd.store.errors import StoreError

    catalog = EntityCatalog()
    store = Path(project.inputs_store)
    if store.is_file():
        try:
            conn = open_store(store, "inputs", read_only=True)
        except StoreError as exc:
            log.warning("Could not read %s to check sheet references: %s", store, exc)
        else:
            try:
                catalog = EntityCatalog.from_connection(conn)
            finally:
                conn.close()
    lab_path = load_user_config().lab_path
    if lab_path is not None:
        try:
            lab_root = load_lab(lab_path).root
        except SettingsError as exc:
            log.warning("The joined lab is not available, so its registry was not used: %s", exc)
        else:
            for entry in lab_entries(lab_root, Issues()):
                if entry.kind in ("construct", "buffer"):
                    record = dict(entry.content, id=entry.id)
                    if entry.kind == "buffer":
                        record["pH"] = record.pop("ph", None)
                    catalog.db[entry.kind].append(record)
            known_runs = {str(record.get("run_name")) for record in catalog.db["sequencing_run"]}
            for entry in lab_runs(lab_root, Issues()):
                if entry.content["run_name"] not in known_runs:
                    catalog.db["sequencing_run"].append(dict(entry.content, id=entry.id))
    return catalog


def build_catalog(
    project: Optional[Any] = None,
    constructs: Sequence[Union[str, Path]] = (),
    buffers: Sequence[Union[str, Path]] = (),
    runs: Sequence[Union[str, Path]] = (),
) -> Optional[EntityCatalog]:
    """Entities a sheet may reference: the project's inputs and lab, plus any extra sheets.

    ``project`` is a :class:`~nerd.project.ProjectConfig` (or None outside a
    project). Returns None when there is nothing to check references against.
    """
    if project is None and not (constructs or buffers or runs):
        return None
    catalog = project_catalog(project) if project is not None else EntityCatalog()
    for entity_type, paths in (("construct", constructs), ("buffer", buffers),
                               ("sequencing_run", runs)):
        for path in paths:
            _stage_records(catalog, entity_type, _entity_rows(entity_type, path))
    return catalog


def check_sheet(
    path: Union[str, Path],
    *,
    catalog: Optional[EntityCatalog] = None,
    executors: Optional[Mapping[str, Any]] = None,
    check_files: bool = True,
    reference_severity: Optional[str] = ERROR,
    optional_severity: str = ERROR,
) -> Dict[str, Any]:
    """Check one samples sheet; return the ``validate`` report plus context.

    With no catalog the construct/buffer/sequencing-run references cannot be
    checked; that is reported as a single warning instead of one error per
    value. ``optional_severity`` is passed to ``validate``.
    """
    sheet_path = Path(path).expanduser().resolve()
    sheet, info = load_sheet(sheet_path)
    references_checked = catalog is not None and reference_severity is not None
    report = validate(
        sheet, catalog or EntityCatalog(), check_files=check_files,
        executors=dict(executors or {}), sheet_path=str(sheet_path),
        reference_severity=reference_severity if catalog is not None else None,
        optional_severity=optional_severity,
    )
    extra: List[Dict[str, Any]] = []
    if catalog is None and reference_severity is not None:
        extra.append({
            "severity": WARNING, "code": "references_unchecked",
            "message": "No experiment or entity sheets were given, so construct, "
                       "buffer and sequencing_run names were not checked.",
            "row_uid": None, "column": None, "value": None,
        })
    for name in info["unknown_columns"]:
        extra.append({
            "severity": WARNING, "code": "unknown_column",
            "message": "Column %r is not a create sample column and will be ignored." % name,
            "row_uid": None, "column": name, "value": None,
        })
    if extra:
        report["issues"] = report["issues"] + extra
        report["warning_count"] += len(extra)
        for item in extra:
            report["by_code"][item["code"]] = report["by_code"].get(item["code"], 0) + 1
    report.update({
        "sheet": str(sheet_path),
        "rows": len(sheet.rows),
        "columns": info["columns"],
        "references_checked": references_checked,
    })
    return report


def report_exit_code(report: Mapping[str, Any]) -> int:
    if report.get("error_count"):
        return EXIT_ERRORS
    if report.get("warning_count"):
        return EXIT_WARNINGS
    return EXIT_CLEAN


def format_issue(issue: Mapping[str, Any]) -> str:
    where = []
    if issue.get("row_uid") is not None:
        where.append("line %s" % issue["row_uid"])
    if issue.get("column"):
        where.append(str(issue["column"]))
    prefix = "%s: " % ", ".join(where) if where else ""
    return "%s%s" % (prefix, issue.get("message", ""))
