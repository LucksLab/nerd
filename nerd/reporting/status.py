"""Project status matrix: reaction groups by step, plus NMR reactions.

Each cell comes from the newest finished task of that step that touched the
reaction group (cached rows are skipped). A task's ``qc.json`` gives each
group a QC status; a task without one (failed before writing it, or older
than QC) falls back to its recorded scope and its task state.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from nerd.qc import load_task_qc
from nerd.scheduler.models import FAILED_TASK_STATES, FINISHED_TASK_STATES

STEPS = ("mut_count", "probe_timecourse", "tempgrad_fit")
SYMBOLS = {"pass": "✓", "warn": "⚠", "fail": "✗", "missing": "·"}
ROUND_LETTERS = {"constrained": "C", "global": "G", "free": "F"}
STATUS_SCHEMA_VERSION = "1.0"


def _cell_status(task_state: str, qc_status: Optional[str]) -> str:
    if qc_status == "fail" or task_state in FAILED_TASK_STATES:
        return "fail"
    if qc_status == "warn" or task_state == "completed_with_warnings":
        return "warn"
    return "pass"


def _scope_rgs(conn: sqlite3.Connection, task: sqlite3.Row) -> List[int]:
    rgs = {int(row[0]) for row in conn.execute(
        "SELECT member_id FROM core_task_scope_members WHERE task_id=? AND member_kind='rg' "
        "AND member_id IS NOT NULL", (task["id"],)).fetchall()}
    if task["scope_kind"] == "rg" and task["scope_id"] is not None:
        rgs.add(int(task["scope_id"]))
    samples = [int(row[0]) for row in conn.execute(
        "SELECT member_id FROM core_task_scope_members WHERE task_id=? AND member_kind='sample' "
        "AND member_id IS NOT NULL", (task["id"],)).fetchall()]
    if samples:
        placeholders = ",".join("?" for _ in samples)
        rgs.update(int(row[0]) for row in conn.execute(
            "SELECT DISTINCT rg_id FROM probe_reactions WHERE s_id IN (%s)" % placeholders,
            samples).fetchall())
    return sorted(rgs)


def _step_cells(conn: sqlite3.Connection, step: str) -> Dict[int, Dict[str, Any]]:
    cells: Dict[int, Dict[str, Any]] = {}
    placeholders = ",".join("?" for _ in FINISHED_TASK_STATES)
    tasks = conn.execute(
        "SELECT id, state, scope_kind, scope_id FROM core_tasks WHERE task_name=? "
        "AND state IN (%s) ORDER BY id DESC" % placeholders,
        (step, *sorted(FINISHED_TASK_STATES)),
    ).fetchall()
    for task in tasks:
        state = str(task["state"])
        payload = load_task_qc(conn, int(task["id"]))
        records: Dict[int, Dict[str, Any]] = {}
        if payload:
            for key, record in ((payload.get("entities") or {}).get("rg") or {}).items():
                try:
                    records[int(key)] = record
                except ValueError:
                    continue
        else:
            records = {rg_id: {} for rg_id in _scope_rgs(conn, task)}
        for rg_id, record in records.items():
            if rg_id in cells:
                continue
            status = _cell_status(state, record.get("qc_status"))
            letter = record.get("round_letter") or ROUND_LETTERS.get(record.get("round_reached") or "")
            cell = {"status": status, "task_id": int(task["id"]), "task_state": state,
                    "symbol": SYMBOLS[status] + (letter or "")}
            if step == "probe_timecourse":
                cell["round_reached"] = record.get("round_reached")
                if record.get("round_counts"):
                    cell["round_counts"] = record["round_counts"]
            cells[rg_id] = cell
    return cells


def _nmr_rows(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    try:
        reactions = conn.execute(
            "SELECT id, reaction_type, temperature, substrate, kinetic_data_dir "
            "FROM nmr_reactions ORDER BY id").fetchall()
    except sqlite3.Error:
        return []
    qc_by_reaction: Dict[int, Dict[str, Any]] = {}
    placeholders = ",".join("?" for _ in FINISHED_TASK_STATES)
    for task in conn.execute(
        "SELECT id, state FROM core_tasks WHERE task_name='nmr_kinetic_fit' AND state IN (%s) "
        "ORDER BY id DESC" % placeholders, sorted(FINISHED_TASK_STATES),
    ).fetchall():
        payload = load_task_qc(conn, int(task["id"])) or {}
        for key, record in ((payload.get("entities") or {}).get("nmr_reaction") or {}).items():
            qc_by_reaction.setdefault(int(key), dict(record, task_id=int(task["id"]),
                                                     task_state=str(task["state"])))
    rows = []
    for reaction in reactions:
        rid = int(reaction["id"])
        fit = conn.execute(
            "SELECT id, task_id, status FROM nmr_fit_runs WHERE nmr_reaction_id=? "
            "ORDER BY id DESC LIMIT 1", (rid,)).fetchone()
        params: Dict[str, Any] = {}
        if fit is not None:
            params = {row[0]: row[1] for row in conn.execute(
                "SELECT param_name, param_numeric FROM nmr_fit_params WHERE fit_run_id=? "
                "AND param_name IN ('k_value', 'k_error', 'r2')", (fit["id"],)).fetchall()}
        record = qc_by_reaction.get(rid)
        if record is not None:
            status = _cell_status(record["task_state"], record.get("qc_status"))
            task_id = record["task_id"]
        elif fit is not None:
            status = "fail" if fit["status"] == "failed" else "pass"
            task_id = int(fit["task_id"])
        else:
            status, task_id = "missing", None
        fit_kind = {"deg": "deg", "add": "add"}.get(str(reaction["reaction_type"]),
                                                     str(reaction["reaction_type"]))
        rows.append({
            "reaction_id": rid, "reaction_type": fit_kind,
            "temperature": reaction["temperature"], "substrate": reaction["substrate"],
            "label": Path(str(reaction["kinetic_data_dir"] or "")).name or None, "status": status,
            "symbol": SYMBOLS[status], "task_id": task_id,
            "k_value": params.get("k_value"), "k_error": params.get("k_error"),
            "r2": params.get("r2"),
        })
    return rows


def project_status(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Build the status matrix as JSON-native data."""
    try:
        groups = conn.execute(
            "SELECT rg_id, rg_label FROM probe_reaction_groups ORDER BY rg_id").fetchall()
    except sqlite3.Error:
        groups = []
    by_step = {step: _step_cells(conn, step) for step in STEPS}
    missing = {"status": "missing", "symbol": SYMBOLS["missing"], "task_id": None}
    rows = []
    for group in groups:
        rg_id = int(group["rg_id"])
        rows.append({
            "rg_id": rg_id, "rg_label": group["rg_label"],
            "steps": {step: by_step[step].get(rg_id, dict(missing)) for step in STEPS},
        })
    return {
        "schema_version": STATUS_SCHEMA_VERSION,
        "steps": list(STEPS),
        "reaction_groups": rows,
        "nmr_reactions": _nmr_rows(conn),
        "legend": {
            "✓": "passed (no QC check flagged)", "⚠": "flagged by QC (warn)",
            "✗": "failed or failed QC", "·": "not run",
            "C/G/F": "probe_timecourse round reached: constrained, global, free",
        },
    }


def render_status(data: Dict[str, Any]) -> str:
    """Plain-text matrix (no color, stable for pipes)."""
    lines: List[str] = []
    groups = data["reaction_groups"]
    if groups:
        header = ["GROUP"] + [step.upper() for step in data["steps"]]
        table = [header] + [
            [str(row["rg_label"] or row["rg_id"])] + [row["steps"][s]["symbol"] for s in data["steps"]]
            for row in groups
        ]
        widths = [max(len(r[i]) for r in table) for i in range(len(header))]
        lines.append("Reaction groups")
        for row in table:
            lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
    else:
        lines.append("Reaction groups: none in this database.")
    lines.append("")
    nmr = data["nmr_reactions"]
    if nmr:
        lines.append("NMR reactions")
        header = ["ID", "TYPE", "TEMP_C", "SUBSTRATE", "FIT", "K", "R2", "DATA"]
        table = [header]
        for row in nmr:
            table.append([
                str(row["reaction_id"]), str(row["reaction_type"]),
                _fmt(row["temperature"]), str(row["substrate"] or ""), row["symbol"],
                _fmt(row["k_value"]), _fmt(row["r2"]), str(row["label"] or ""),
            ])
        widths = [max(len(r[i]) for r in table) for i in range(len(header))]
        for row in table:
            lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
        lines.append("")
    lines.append("Legend: ✓ passed  ⚠ flagged by QC  ✗ failed  · not run;  "
                 "C/G/F = probe_timecourse round reached (constrained/global/free)")
    return "\n".join(lines) + "\n"


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "%.4g" % value
    return str(value)
