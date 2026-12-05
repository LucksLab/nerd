"""``nerd samples check``: read a sample sheet and report every problem.

The sheet is loaded into a ``sheetbuilder`` ``Sheet`` (headers normalized
through create's own aliases) and checked with ``sheetbuilder.validate``,
the same pass the web UI runs, so the CLI, ``config validate`` and the web
UI agree on what create will accept.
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

# create's canonical sample keys -> the sheetbuilder column that holds them.
_SHEET_COLUMN = {"rt_protocol": "RT"}

# Exit codes shared with QC: 0 clean, 3 warnings only, 1 errors.
EXIT_CLEAN, EXIT_WARNINGS, EXIT_ERRORS = 0, 3, 1


def _samples_header_map() -> Dict[str, str]:
    from nerd.pipeline.tasks.create import CreateTask

    return CreateTask._HEADER_MAPS["samples"]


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
    aliases = _samples_header_map()
    canonical = aliases.get(key.lower(), aliases.get(key))
    if canonical is None:
        return None
    column = _SHEET_COLUMN.get(canonical, canonical)
    return column if column in SAMPLE_COLUMNS else None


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


def _entity_rows(section: str, path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Rows of a constructs/buffers/sequencing_runs sheet, create's headers applied."""
    from nerd.pipeline.tasks.create import CreateTask

    task = CreateTask()
    _, raw_rows = read_table(Path(path))
    rows = []
    for _, raw in raw_rows:
        normalized = task._normalize_row(section, raw)
        if any(value not in (None, "", "NaN") for value in normalized.values()):
            rows.append(normalized)
    return rows


def build_catalog(
    database: Optional[Union[str, Path]] = None,
    constructs: Sequence[Union[str, Path]] = (),
    buffers: Sequence[Union[str, Path]] = (),
    runs: Sequence[Union[str, Path]] = (),
) -> Optional[EntityCatalog]:
    """Entities a sheet may reference: the project DB plus any extra sheets.

    Returns None when there is nothing to check references against.
    """
    if database is None and not (constructs or buffers or runs):
        return None
    catalog = EntityCatalog()
    if database is not None:
        from nerd.db import api as db_api

        conn = db_api.connect(Path(database), read_only=True)
        try:
            catalog = EntityCatalog.from_connection(conn)
        finally:
            conn.close()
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
            "message": "No project database or entity sheets were given, so construct, "
                       "buffer and sequencing_run names were not checked.",
            "row_uid": None, "column": None, "value": None,
        })
    for name in info["unknown_columns"]:
        extra.append({
            "severity": WARNING, "code": "unknown_column",
            "message": "Column %r is not a create sample column and will be ignored." % name,
            "row_uid": None, "column": name, "value": None,
        })
    # Before 0.3 these were unknown columns; say plainly that `nerd run
    # create` still ignores them, so nobody expects it to store additives.
    for name in OPTIONAL_COLUMNS:
        if name in info["columns"]:
            extra.append({
                "severity": WARNING, "code": "inputs_only_column",
                "message": "Column %r is read by the 0.3 inputs import; `nerd run create` ignores it." % name,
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


# ---------------------------------------------------------------- config validate

_ENTITY_KEYS = (
    ("construct", "construct"), ("constructs", "construct"),
    ("buffer", "buffer"), ("buffers", "buffer"),
    ("sequencing_run", "sequencing_run"), ("sequencing_runs", "sequencing_run"),
)
_SAMPLE_KEYS = ("samples", "sample")
_MAX_LISTED = 5


def check_config_sheets(cfg: Mapping[str, Any], workflow: str) -> None:
    """Load every sheet a create config names and check rows and references.

    Raises ``ConfigValidationError`` listing the first problems when any
    sheet has errors. References a sibling config may create first (for
    example ``create_meta.yaml`` before ``create_probing_samples.yaml``) are
    not errors here (``nerd samples check`` reports them): they resolve
    against the project database plus entities defined in this same config.
    """
    if workflow != "create":
        return
    from nerd.configuration import ConfigValidationError
    from nerd.pipeline.tasks.create import CreateTask

    block = cfg.get("create") or {}
    if not isinstance(block, Mapping):
        return
    origin = getattr(cfg, "source_path", None)
    errors: List[str] = []

    project = getattr(cfg, "project", None)
    database = getattr(project, "database", None) if project is not None else None
    database = database if database is not None and Path(database).is_file() else None
    try:
        catalog = build_catalog(database) or EntityCatalog()
    except Exception as exc:  # unreadable database: rows can still be checked
        log.warning("Could not read %s to check sheet references: %s", database, exc)
        catalog = EntityCatalog()

    for key, section in _ENTITY_KEYS:
        value = block.get(key)
        if isinstance(value, (list, Mapping)):
            _stage_records(catalog, section, value if isinstance(value, list) else [value])
            continue
        if not isinstance(value, str) or not Path(value).is_file():
            continue  # a missing file is reported by the path check
        try:
            rows = CreateTask()._load_sheet_rows(section, value, origin)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
            continue
        _stage_records(catalog, section, rows)
        if section == "construct":
            for index, row in enumerate(rows, start=2):
                nt_info = row.get("nt_info")
                if nt_info and not Path(str(nt_info)).is_file():
                    errors.append("Sheet %s: nt_info for construct %r not found: %s"
                                  % (Path(value).name, row.get("disp_name"), nt_info))

    for key in _SAMPLE_KEYS:
        value = block.get(key)
        if not isinstance(value, str) or not Path(value).is_file():
            continue
        # `nerd run create` ignores additives and varies, so a bad cell there
        # does not stop it.
        report = check_sheet(value, catalog=catalog, executors=cfg.get("executors") or {},
                             reference_severity=WARNING, optional_severity=WARNING)
        name = Path(value).name
        problems = [i for i in report["issues"] if i["severity"] == ERROR]
        if report["error_count"]:
            listed = "; ".join(format_issue(i) for i in problems[:_MAX_LISTED])
            more = report["error_count"] - min(len(problems), _MAX_LISTED)
            errors.append("Sheet %s has %d error(s): %s%s" % (
                name, report["error_count"], listed,
                " (and %d more; run `nerd samples check %s`)" % (more, value) if more else "",
            ))
        for issue in report["issues"]:
            if issue["severity"] == WARNING and issue["code"] == "unresolved_entity":
                log.debug("Sheet %s: %s", name, issue["message"])

    if errors:
        raise ConfigValidationError(" ".join(errors))
