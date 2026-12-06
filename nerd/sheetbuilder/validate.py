"""Validation: one pure function over (sheet, catalog) -> issues.

This drives two things at once, which is why it is a single pass rather
than scattered checks: the header bar that tells the user what is still
missing (and hands the entity gaps to the creation wizards as a work
queue), and the gate that stops Generate from emitting a sheet create.py
would reject.

Checks mirror create.py's own behaviour: required columns non-empty,
construct/buffer/sequencing_run references resolvable, numeric columns
numeric, sample_name unique, and fastq files present on disk for local
paths (remote/Quest paths are reported as unverified rather than missing,
since nerd cannot stat them from here either).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .catalog import EntityCatalog
from .model import ENTITY_COLUMNS, REQUIRED_COLUMNS, SAMPLES_SHEET, Sheet
from nerd.fastq_sources import FastqSourceError, LOCAL, SRA, normalize_source, profile_for_source

ERROR = "error"
WARNING = "warning"


def _text(value: Any) -> str:
    """Stringify a cell without treating falsy-but-real values as empty.

    treated=0 (untreated) and temperature=0 are legitimate values; a plain
    `value or ""` would silently report them as blank.
    """
    if value is None:
        return ""
    return str(value).strip()

NUMERIC_COLUMNS = ("temperature", "reaction_time", "probe_concentration", "treated")

@dataclass
class Issue:
    severity: str
    code: str
    message: str
    row_uid: Optional[int] = None
    column: Optional[str] = None
    value: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate(
    sheet: Sheet,
    catalog: EntityCatalog,
    project_dir: Optional[str] = None,
    check_files: bool = True,
    executors: Optional[Dict[str, Any]] = None,
    sheet_path: Optional[str] = None,
    reference_severity: Optional[str] = ERROR,
    optional_severity: str = ERROR,
    issue_limit: Optional[int] = 300,
) -> Dict[str, Any]:
    """Check a sheet the way create.py would, collecting every issue.

    ``sheet_path`` is the file the sheet was read from (``nerd samples
    check``): a relative ``fq_dir`` then resolves against that file, as
    create resolves it. Without it, ``fq_dir`` resolves against the sheet the
    web UI exports (``project_dir/configs/to_import/``).

    ``reference_severity`` is the severity of a construct, buffer or
    sequencing run that the catalog cannot resolve (``None`` skips the
    check), for callers that know another config may create it first.

    ``optional_severity`` is the severity of a malformed ``additives`` or
    ``varies`` cell: an error for the inputs import, which reads them, and
    a warning for ``nerd create samples``, which ignores them.

    ``issue_limit`` caps the issues listed (the counts stay exact); None
    lists them all, as the sample draft's checklist needs.
    """
    issues: List[Issue] = []

    if not sheet.rows:
        return _summarize([Issue(WARNING, "empty_sheet", "The sheet has no rows yet.")], issue_limit)

    # --- required columns ---
    for row in sheet.rows:
        for column in REQUIRED_COLUMNS:
            value = _text(row.get(column))
            if not value:
                issues.append(Issue(
                    ERROR, "missing_required",
                    "%s is required by nerd create but is empty." % column,
                    row_uid=row.uid, column=column,
                ))

    # --- numeric columns ---
    for row in sheet.rows:
        for column in NUMERIC_COLUMNS:
            value = _text(row.get(column))
            if not value:
                continue
            try:
                float(value)
            except ValueError:
                issues.append(Issue(
                    ERROR, "not_numeric",
                    "%s must be numeric, got %r." % (column, value),
                    row_uid=row.uid, column=column, value=value,
                ))

    # --- optional columns: additives and varies (syntax only; the inputs
    # import resolves additive names and checks each group's conditions) ---
    issues.extend(_optional_column_issues(sheet, optional_severity))

    # --- duplicate sample_name ---
    seen: Dict[str, int] = {}
    for row in sheet.rows:
        name = _text(row.get("sample_name"))
        if not name:
            continue
        if name in seen:
            issues.append(Issue(
                ERROR, "duplicate_sample_name",
                "Duplicate sample_name %r (also on row %d)." % (name, seen[name]),
                row_uid=row.uid, column="sample_name", value=name,
            ))
        else:
            seen[name] = row.uid

    # --- entity references (bulk, one index per column) ---
    for column, entity_type in ENTITY_COLUMNS.items():
        values = sheet.distinct(column)
        if not values or reference_severity is None:
            continue
        statuses = catalog.resolve_many(entity_type, values)
        missing = [v for v, status in statuses.items() if status == "missing"]
        for value in missing:
            issues.append(Issue(
                reference_severity, "unresolved_entity",
                "No %s named %r exists yet -- create it." % (entity_type.replace("_", " "), value),
                column=column, value=value,
            ))

    # --- fastq presence ---
    if check_files:
        unverified = 0
        sra_placeholders = 0
        for row in sheet.rows:
            fq_dir = _text(row.get("fq_dir"))
            if not fq_dir:
                continue
            try:
                source = normalize_source(row.get("fq_source"))
                if source not in {LOCAL, SRA}:
                    profile_for_source(source, executors or {})
            except FastqSourceError as exc:
                issues.append(Issue(
                    ERROR, "invalid_fq_source", str(exc), row_uid=row.uid,
                    column="fq_source", value=_text(row.get("fq_source")),
                ))
                continue
            if source == SRA:
                sra_placeholders += 1
                continue
            if source != LOCAL:
                unverified += 1
                continue
            # A relative fq_dir resolves against the sheet it is written in,
            # as create does: the sheet that was read, or else the one
            # export writes (configs/to_import/probing_samples.csv).
            base = Path(fq_dir).expanduser()
            if sheet_path:
                anchor: Any = Path(sheet_path)
            elif project_dir:
                anchor = Path(project_dir) / SAMPLES_SHEET
            else:
                anchor = None
            if not base.is_absolute() and anchor is not None:
                base = anchor.parent / base
            base = base.resolve()
            if not base.is_dir():
                issues.append(Issue(
                    ERROR, "missing_fq_dir",
                    "fq_dir '%s' resolves to %s (relative to %s), which does not exist."
                    % (fq_dir, base, anchor if sheet_path else SAMPLES_SHEET),
                    row_uid=row.uid, column="fq_dir", value=fq_dir,
                ))
                continue
            for column in ("r1_file", "r2_file"):
                filename = _text(row.get(column))
                if filename and not (base / filename).is_file():
                    issues.append(Issue(
                        ERROR, "missing_fastq",
                        "%s not found in fq_dir: %s" % (column, filename),
                        row_uid=row.uid, column=column, value=filename,
                    ))
        if unverified:
            issues.append(Issue(
                WARNING, "remote_fq_dir",
                "%d row(s) point at a cluster path that cannot be checked from "
                "the table; the selected remote HPC alias is checked during listing "
                "and nerd create." % unverified,
            ))
        if sra_placeholders:
            issues.append(Issue(
                WARNING, "sra_placeholder",
                "%d row(s) use the reserved SRA source; automatic SRA pulling is not implemented yet."
                % sra_placeholders,
            ))

    return _summarize(issues, issue_limit)


def _optional_column_issues(sheet: Sheet, severity: str) -> List[Issue]:
    """Malformed additives or varies cells, and groups whose rows disagree on varies."""
    from nerd.inputs.conditions import parse_additives, parse_varies

    issues: List[Issue] = []
    varies_by_group: Dict[str, Dict[str, int]] = {}
    for row in sheet.rows:
        additives = _text(row.get("additives"))
        if additives:
            try:
                parse_additives(additives)
            except ValueError as exc:
                issues.append(Issue(severity, "bad_additives", str(exc), row_uid=row.uid,
                                    column="additives", value=additives))
        varies = _text(row.get("varies"))
        if not varies:
            continue
        try:
            value = parse_varies(varies)
        except ValueError as exc:
            issues.append(Issue(severity, "bad_varies", str(exc), row_uid=row.uid, column="varies",
                                value=varies))
            continue
        for label in _text(row.get("reaction_group")).split(";"):
            if label.strip():
                varies_by_group.setdefault(label.strip(), {}).setdefault(value.lower(), row.uid)
    for label, values in varies_by_group.items():
        if len(values) > 1:
            issues.append(Issue(
                severity, "varies_conflict",
                "Reaction group %r has rows with different varies: %s." % (label, ", ".join(sorted(values))),
                row_uid=sorted(values.values())[-1], column="varies", value=label,
            ))
    return issues


def _summarize(issues: List[Issue], limit: Optional[int] = 300) -> Dict[str, Any]:
    errors = [i for i in issues if i.severity == ERROR]
    warnings = [i for i in issues if i.severity == WARNING]

    # Entity gaps become the resolution queue the wizards consume.
    queue: List[Dict[str, str]] = []
    seen = set()
    for issue in errors:
        if issue.code != "unresolved_entity":
            continue
        key = (issue.column, issue.value)
        if key in seen:
            continue
        seen.add(key)
        queue.append({
            "entity_type": ENTITY_COLUMNS.get(issue.column or "", ""),
            "column": issue.column or "",
            "value": issue.value or "",
        })

    by_code: Dict[str, int] = {}
    for issue in errors + warnings:
        by_code[issue.code] = by_code.get(issue.code, 0) + 1

    return {
        "ok": not errors,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "by_code": by_code,
        "resolution_queue": queue,
        # Cap the transported list: the counts above stay exact, but a
        # 1000-row sheet with an empty column should not ship 1000 issues.
        "issues": [i.to_dict() for i in (errors + warnings)[:limit]],
        "truncated": limit is not None and len(errors) + len(warnings) > limit,
    }
