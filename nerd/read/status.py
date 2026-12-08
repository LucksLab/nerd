"""The project status matrix: what has been done to each reaction group and NMR reaction.

Rows are reaction groups (cells: mut_count, timecourse, tempgrad) and NMR
reactions (cells: nmr_kinetic_fit, tempgrad). A cell covers the subjects
its step works on: a group's samples for mut_count, the group for
timecourse, and for tempgrad every series that used the group's (or
reaction's) results. Each subject is

* **done**: the read's selection has a usable result for it;
* **running**: otherwise, a result is pending or running;
* **failed**: otherwise, a result failed or failed QC;
* **not_run**: nobody has a result for it.

and the cell is ``done`` when every subject is done, ``running`` when any
is running, ``partial`` when some are done, ``failed`` when some failed,
``not_run`` otherwise, and ``n/a`` when the step does not apply (a
timecourse needs a group that varies time; a tempgrad series a group that
varies time or temperature).

Each cell also carries its review ``progress`` (S7, :mod:`nerd.read.progress`):
accepted, ran, running, excluded, none, partial or na, with counts. The
table that :func:`render_status` prints shows progress; ``state`` keeps its
0.3.0 meaning in the JSON. The web API's tree reads the same cells.

:func:`status_matrix` returns plain data (``to_dict()`` is JSON-ready);
:func:`render_status` prints it with rich. Nothing here touches the CLI.
"""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from nerd.read import progress as P
from nerd.read import views
from nerd.read.select import Selection, as_selection, select_rows

STATUS_SCHEMA_VERSION = "2.0"
GROUP_STEPS = ("mut_count", "timecourse", "tempgrad")
NMR_STEPS = ("nmr_kinetic_fit", "tempgrad")

DONE, PARTIAL, RUNNING, FAILED, NOT_RUN, NOT_APPLICABLE = "done", "partial", "running", "failed", "not_run", "n/a"
SYMBOLS = {DONE: "✓", PARTIAL: "◐", RUNNING: "…", FAILED: "✗", NOT_RUN: "·", NOT_APPLICABLE: "–"}
WARNED = "⚠"
LEGEND = {
    **P.LEGEND,
    "C/G/F": "timecourse round reached: constrained, global, free",
    "*": "stale: the counts a timecourse used are no longer each sample's most recent",
}
_ACTIVE = ("pending", "running")
_FAILED = ("failed", "failed_qc")


@dataclass
class Cell:
    """One step on one row of the matrix."""

    step: str
    state: str
    n_subjects: int = 0
    n_done: int = 0
    n_running: int = 0
    n_failed: int = 0
    n_results: int = 0
    owners: List[str] = field(default_factory=list)
    latest_owners: List[str] = field(default_factory=list)
    versions: Dict[str, int] = field(default_factory=dict)
    qc: Optional[str] = None
    warnings: bool = False
    latest: Optional[Dict[str, Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    #: Review progress of the cell (S7) and of each of its subjects.
    progress: P.Progress = field(default_factory=P.not_applicable)
    subjects: Dict[str, P.Progress] = field(default_factory=dict)

    @property
    def n_not_run(self) -> int:
        return self.n_subjects - self.n_done - self.n_running - self.n_failed

    @property
    def symbol(self) -> str:
        if self.state == DONE and (self.warnings or self.qc in ("warn", "fail")):
            base = WARNED
        else:
            base = SYMBOLS[self.state]
        letter = self.extra.get("round_letter") or ""
        return base + letter + ("*" if self.extra.get("stale") else "")

    @property
    def progress_symbol(self) -> str:
        """The table's mark: the progress symbol, the round letter, and ``*`` when stale."""
        letter = self.extra.get("round_letter") or ""
        return self.progress.symbol + letter + ("*" if self.extra.get("stale") else "")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step, "state": self.state, "symbol": self.symbol, "n_subjects": self.n_subjects,
            "n_done": self.n_done, "n_running": self.n_running, "n_failed": self.n_failed,
            "n_not_run": self.n_not_run, "n_results": self.n_results, "owners": list(self.owners),
            "latest_owners": list(self.latest_owners), "versions": dict(self.versions), "qc": self.qc,
            "warnings": self.warnings, "latest": dict(self.latest) if self.latest else None,
            "progress": self.progress.to_dict(), **self.extra,
        }


@dataclass
class StatusRow:
    """A reaction group or NMR reaction and its cells."""

    kind: str
    id: str
    label: str
    info: Dict[str, Any]
    cells: Dict[str, Cell]

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "id": self.id, "label": self.label, **self.info,
                "cells": {step: cell.to_dict() for step, cell in self.cells.items()}}


@dataclass
class StatusMatrix:
    groups: List[StatusRow]
    nmr: List[StatusRow]
    selection: Selection
    owners: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": STATUS_SCHEMA_VERSION,
            "selection": self.selection.describe(),
            "owners": list(self.owners),
            "group_steps": list(GROUP_STEPS),
            "nmr_steps": list(NMR_STEPS),
            "reaction_groups": [row.to_dict() for row in self.groups],
            "nmr_reactions": [row.to_dict() for row in self.nmr],
            "legend": dict(LEGEND),
        }


# ---------------------------------------------------------------------------
# Gathering
# ---------------------------------------------------------------------------

def _natural(text: Any) -> Tuple:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text or "")))


@dataclass
class _Results:
    """Results under the selection's filters, grouped by (step, subject), and the chosen one of each."""

    every: Dict[Tuple[str, str], List[Dict[str, Any]]]
    chosen: Dict[Tuple[str, str], Dict[str, Any]]

    def subject(self, step: str, subject_id: str) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        return self.every.get((step, subject_id), []), self.chosen.get((step, subject_id))


def _results(conn: sqlite3.Connection, selection: Selection) -> _Results:
    wide_sql, wide_params = replace(selection, include_all_versions=True, statuses=None).sql()
    chosen_sql, chosen_params = selection.sql()
    every: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in conn.execute(
            "SELECT v.result_id, v.step, v.subject_kind, v.subject_id, v.owner, v.version, v.status, v.created_at, "
            "v.qc_warn, v.qc_fail, v.pick, v.source FROM temp.v_results v JOIN (%s) s ON s.result_id = v.result_id "
            "AND s.source = v.source ORDER BY v.created_at, v.result_id" % wide_sql, wide_params):
        every[(row["step"], row["subject_id"])].append(dict(row))
    chosen: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in conn.execute("SELECT result_id, source, step, subject_id FROM (%s)" % chosen_sql, chosen_params):
        for result in every.get((row["step"], row["subject_id"]), []):
            if result["result_id"] == row["result_id"] and result["source"] == row["source"]:
                chosen[(row["step"], row["subject_id"])] = result
    return _Results(dict(every), chosen)


def _subject_state(every: Sequence[Dict[str, Any]], chosen: Optional[Dict[str, Any]]) -> str:
    if chosen is not None:
        return DONE
    statuses = {r["status"] for r in every}
    if statuses & set(_ACTIVE):
        return RUNNING
    if statuses & set(_FAILED):
        return FAILED
    return NOT_RUN


def _cell(step: str, subjects: Iterable[str], results: _Results, excluded: Iterable[str] = ()) -> Cell:
    """``excluded``: subjects (samples) the group's chosen timecourse fit leaves out."""
    subjects = list(dict.fromkeys(subjects))
    cell = Cell(step=step, state=NOT_RUN, n_subjects=len(subjects))
    everyone: List[Dict[str, Any]] = []
    chosen: List[Dict[str, Any]] = []
    left_out = set(excluded)
    for subject in subjects:
        every, picked = results.subject(step, subject)
        progress = P.subject_progress(step, every, picked)
        if subject in left_out and progress.state != P.RUNNING:
            progress = P.excluded(progress)
        cell.subjects[subject] = progress
        state = _subject_state(every, picked)
        cell.n_done += state == DONE
        cell.n_running += state == RUNNING
        cell.n_failed += state == FAILED
        everyone.extend(every)
        if picked is not None:
            chosen.append(picked)
    if cell.n_subjects and cell.n_done == cell.n_subjects:
        cell.state = DONE
    elif cell.n_running:
        cell.state = RUNNING
    elif cell.n_done:
        cell.state = PARTIAL
    elif cell.n_failed:
        cell.state = FAILED
    cell.n_results = len(everyone)
    cell.owners = sorted({r["owner"] for r in everyone})
    cell.latest_owners = sorted({r["owner"] for r in chosen})
    for r in everyone:
        cell.versions[r["owner"]] = max(cell.versions.get(r["owner"], 0), int(r["version"]))
    if chosen:
        cell.qc = "fail" if any(r["qc_fail"] for r in chosen) else "warn" if any(r["qc_warn"] for r in chosen) \
            else "pass"
        cell.warnings = any(r["status"] == "completed_with_warnings" for r in chosen)
        newest = max(chosen, key=lambda r: (r["created_at"], r["result_id"]))
        cell.latest = {k: newest[k] for k in ("result_id", "owner", "version", "status", "created_at")}
    cell.progress = P.aggregate(list(cell.subjects.values()))
    if len(subjects) == 1:
        # One subject (a group's timecourse, a reaction's fit): the cell is that subject.
        only = cell.subjects[subjects[0]]
        cell.progress = P.Progress(**{**only.__dict__, "counts": cell.progress.counts})
    return cell


def _not_applicable(step: str) -> Cell:
    return Cell(step=step, state=NOT_APPLICABLE)


def _excluded_samples(conn: sqlite3.Connection, result_ids: Sequence[str]) -> Dict[str, Set[str]]:
    """Per timecourse result: the samples it leaves out (uses with role ``excluded``)."""
    out: Dict[str, Set[str]] = defaultdict(set)
    if not result_ids:
        return out
    names = ["r%d" % i for i in range(len(result_ids))]
    for row in conn.execute(
            "SELECT result_id, used_id FROM temp.result_uses WHERE role = 'excluded' AND result_id IN (%s)"
            % ", ".join(":" + n for n in names), dict(zip(names, result_ids))):
        out[str(row[0])].add(str(row[1]))
    return out


def _staged_counts(conn: sqlite3.Connection, owner: Optional[str]) -> Dict[str, int]:
    """Staged drops per reaction group (everyone's, or one owner's)."""
    sql = "SELECT group_id, COUNT(*) FROM temp.staged_exclusions"
    params: List[Any] = []
    if owner:
        sql += " WHERE owner = ?"
        params.append(owner)
    return {str(row[0]): int(row[1]) for row in conn.execute(sql + " GROUP BY group_id", params)}


def _rounds(conn: sqlite3.Connection, result_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Per timecourse result: sites by the round of their best fit, as the timecourse QC counts them."""
    if not result_ids:
        return {}
    names = ["r%d" % i for i in range(len(result_ids))]
    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"C": 0, "G": 0, "F": 0, "none": 0})
    for row in conn.execute(
            "SELECT result_id, valtype, site, MAX(CASE WHEN is_best = 1 THEN fit_kind END) AS best "
            "FROM temp.timecourse_fits WHERE site IS NOT NULL AND result_id IN (%s) "
            "GROUP BY result_id, valtype, site" % ", ".join(":" + n for n in names),
            dict(zip(names, result_ids))):
        letter = views.ROUND_LETTERS.get(row["best"] or "", "none")
        counts[row["result_id"]][letter] += 1
    out = {}
    for result_id, by_letter in counts.items():
        reached = [k for k in ("C", "G", "F") if by_letter[k]]
        letter = reached[0] if reached else None
        out[result_id] = {"round_letter": letter, "round_reached": views.ROUND_LETTER_NAMES.get(letter),
                          "round_counts": dict(by_letter)}
    return out


def _stale(conn: sqlite3.Connection, result_ids: Sequence[str]) -> Set[str]:
    """Timecourse results whose counts are no longer each sample's most recent mut_count result."""
    if not result_ids:
        return set()
    names = ["r%d" % i for i in range(len(result_ids))]
    rows = conn.execute(
        "SELECT DISTINCT u.result_id FROM temp.v_result_uses u "
        "LEFT JOIN temp._nerd_latest l ON l.step = 'mut_count' AND l.subject_kind = u.used_subject_kind "
        "AND l.subject_id = u.used_subject_id "
        "WHERE u.role = 'counts' AND u.used_kind = 'result' AND u.result_id IN (%s) "
        "AND (l.result_id IS NULL OR l.result_id <> u.used_id)" % ", ".join(":" + n for n in names),
        dict(zip(names, result_ids)))
    return {str(row[0]) for row in rows}


def _tempgrad_series(conn: sqlite3.Connection, results: _Results,
                     sample_groups: Dict[str, List[str]]) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Series keys per reaction group and per NMR reaction, from what the tempgrad results used."""
    tempgrad_ids = {r["result_id"]: r["subject_id"] for (step, _), rows in results.every.items()
                    if step == "tempgrad" for r in rows}
    by_group: Dict[str, Set[str]] = defaultdict(set)
    by_nmr: Dict[str, Set[str]] = defaultdict(set)
    if not tempgrad_ids:
        return by_group, by_nmr
    for row in conn.execute(
            "SELECT result_id, used_kind, used_id, used_subject_kind, used_subject_id FROM temp.v_result_uses "
            "WHERE step = 'tempgrad'"):
        series = tempgrad_ids.get(row["result_id"])
        if series is None:
            continue
        kind = row["used_subject_kind"] if row["used_kind"] == "result" else row["used_kind"]
        ident = row["used_subject_id"] if row["used_kind"] == "result" else row["used_id"]
        if kind == "reaction_group":
            by_group[ident].add(series)
        elif kind in ("sample", "derived_sample"):
            for group in sample_groups.get(ident, []):
                by_group[group].add(series)
        elif kind == "nmr_reaction":
            by_nmr[ident].add(series)
    return by_group, by_nmr


def status_matrix(
    conn: sqlite3.Connection,
    selection: Optional[Selection] = None,
    *,
    groups: Optional[Sequence[str]] = None,
    **filters: Any,
) -> StatusMatrix:
    """The status matrix of the project a reader reads.

    ``groups`` (labels or IDs) keeps only those reaction groups. Filters
    (``owner``, ``version``, ...) are :meth:`Selection.of`'s: they choose
    which results count, so ``owner="smf"`` shows smf's progress alone.
    """
    chosen = as_selection(selection, **filters)
    results = _results(conn, chosen)
    group_rows = [dict(r) for r in conn.execute("SELECT * FROM temp.v_reaction_groups")]
    if groups is not None:
        wanted = set(groups)
        group_rows = [g for g in group_rows if g["rg_id"] in wanted or g["rg_label"] in wanted]
    group_rows.sort(key=lambda g: (_natural(g["rg_label"]), g["rg_id"]))
    members: Dict[str, List[str]] = defaultdict(list)
    sample_groups: Dict[str, List[str]] = defaultdict(list)
    varies = {g["rg_id"]: g["varies"] for g in conn.execute("SELECT rg_id, varies FROM temp.v_reaction_groups")}
    for row in conn.execute("SELECT group_id, sample_id FROM temp.reaction_group_members ORDER BY sample_id"):
        members[row["group_id"]].append(row["sample_id"])
        # An endpoint series uses counts of samples across a temperature axis: those groups own it.
        if varies.get(row["group_id"]) == "temperature":
            sample_groups[row["sample_id"]].append(row["group_id"])
    series_by_group, series_by_nmr = _tempgrad_series(conn, results, sample_groups)

    timecourse_ids = [r["result_id"] for (step, _), r in results.chosen.items() if step == "timecourse"]
    rounds = _rounds(conn, timecourse_ids)
    stale = _stale(conn, timecourse_ids)
    left_out = _excluded_samples(conn, timecourse_ids)
    staged = _staged_counts(conn, chosen.owner)

    rows: List[StatusRow] = []
    for g in group_rows:
        gid = g["rg_id"]
        fitted = results.chosen.get(("timecourse", gid)) if g["varies"] == "time" else None
        excluded = left_out.get(fitted["result_id"], set()) if fitted else set()
        cells = {"mut_count": _cell("mut_count", members.get(gid, []), results, excluded)}
        if not members.get(gid):
            cells["mut_count"] = _not_applicable("mut_count")
        if g["varies"] == "time":
            cell = _cell("timecourse", [gid], results)
            latest = results.chosen.get(("timecourse", gid))
            if latest is not None:
                cell.extra.update(rounds.get(latest["result_id"], {}))
                cell.extra["stale"] = latest["result_id"] in stale
            cell.extra["n_staged"] = staged.get(gid, 0)
            cells["timecourse"] = cell
        else:
            cells["timecourse"] = _not_applicable("timecourse")
        if g["varies"] in ("time", "temperature"):
            cell = _cell("tempgrad", sorted(series_by_group.get(gid, ())), results)
            cell.extra["series"] = sorted(series_by_group.get(gid, ()))
            cells["tempgrad"] = cell
        else:
            cells["tempgrad"] = _not_applicable("tempgrad")
        info = {k: g[k] for k in ("varies", "construct", "buffer", "probe", "temperature_c", "replicate",
                                  "n_samples", "n_treated")}
        rows.append(StatusRow("reaction_group", gid, g["rg_label"], info, cells))

    rates = {}
    for rate in select_rows(conn, "v_nmr_rates", chosen, order_by="fit_index"):
        rates.setdefault(rate["nmr_reaction_id"], rate)
    nmr_rows: List[StatusRow] = []
    reactions = [dict(r) for r in conn.execute(
        "SELECT id, reaction_type, temperature_c, replicate, substrate, kinetic_data_dir FROM temp.nmr_reactions")]
    reactions.sort(key=lambda r: (str(r["reaction_type"]), r["temperature_c"] or 0, r["replicate"] or 0, r["id"]))
    for reaction in reactions:
        rid = reaction["id"]
        cell = _cell("nmr_kinetic_fit", [rid], results)
        rate = rates.get(rid)
        cell.extra.update({k: rate[k] if rate else None for k in ("k_value", "k_error", "k_units", "r2")})
        series = sorted(series_by_nmr.get(rid, ()))
        tempgrad = _cell("tempgrad", series, results)
        tempgrad.extra["series"] = series
        label = str(reaction["kinetic_data_dir"] or "").rstrip("/").rsplit("/", 1)[-1] or rid
        info = {k: reaction[k] for k in ("reaction_type", "temperature_c", "replicate", "substrate")}
        nmr_rows.append(StatusRow("nmr_reaction", rid, label, info,
                                  {"nmr_kinetic_fit": cell, "tempgrad": tempgrad}))
    owners = sorted({r["owner"] for rows_ in results.every.values() for r in rows_})
    return StatusMatrix(groups=rows, nmr=nmr_rows, selection=chosen, owners=owners)


def chosen_results(conn: sqlite3.Connection, selection: Optional[Selection] = None,
                   **filters: Any) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """(step, subject_id) -> the result header the selection reads for that subject (the matrix's choice)."""
    return dict(_results(conn, as_selection(selection, **filters)).chosen)


def progress_for(conn: sqlite3.Connection, step: str, subject_ids: Iterable[str],
                 selection: Optional[Selection] = None, **filters: Any) -> Dict[str, P.Progress]:
    """Each subject's progress for one step, under the same selection rules as :func:`status_matrix`."""
    results = _results(conn, as_selection(selection, **filters))
    return {subject: P.subject_progress(step, *results.subject(step, subject)) for subject in subject_ids}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "%.4g" % value
    return str(value)


def _who(cell: Cell) -> str:
    if not cell.latest:
        return ""
    owner = str(cell.latest["owner"]).replace("ppl_", "")
    return "%s v%s" % (owner, cell.latest["version"])


def status_tables(matrix: StatusMatrix) -> List[Any]:
    """rich renderables: the reaction-group table, the NMR table, and the legend."""
    from rich.table import Table
    from rich.text import Text

    out: List[Any] = []
    groups = Table(title="Reaction groups", title_justify="left", show_edge=False, pad_edge=False)
    for name in ("group", "varies", "temp °C") + tuple(s for s in GROUP_STEPS) + ("latest",):
        groups.add_column(name, no_wrap=True)
    for row in matrix.groups:
        mc = row.cells["mut_count"]
        tally = mc.progress.counts or {}
        counts = ("%s %d/%d" % (mc.progress_symbol, tally.get(P.ACCEPTED, 0), tally.get("total", 0) - tally.get(
            P.EXCLUDED, 0)) if mc.state != NOT_APPLICABLE else mc.progress_symbol)
        newest = max((c for c in row.cells.values() if c.latest), default=None,
                     key=lambda c: (c.latest["created_at"], c.latest["result_id"]))
        groups.add_row(row.label, str(row.info.get("varies") or ""), _fmt(row.info.get("temperature_c")), counts,
                       row.cells["timecourse"].progress_symbol, row.cells["tempgrad"].progress_symbol,
                       _who(newest) if newest else "")
    out.append(groups if matrix.groups else Text("Reaction groups: none in this experiment."))
    if matrix.nmr:
        nmr = Table(title="NMR reactions", title_justify="left", show_edge=False, pad_edge=False)
        for name in ("reaction", "type", "temp °C", "fit", "k", "units", "r2", "tempgrad", "latest"):
            nmr.add_column(name, no_wrap=True)
        for row in matrix.nmr:
            fit = row.cells["nmr_kinetic_fit"]
            nmr.add_row(row.label, str(row.info.get("reaction_type") or ""), _fmt(row.info.get("temperature_c")),
                        fit.progress_symbol, _fmt(fit.extra.get("k_value")), str(fit.extra.get("k_units") or ""),
                        _fmt(fit.extra.get("r2")), row.cells["tempgrad"].progress_symbol, _who(fit))
        out.append(nmr)
    out.append(Text("  ".join("%s %s" % (k, v.split(":")[0]) for k, v in LEGEND.items()), style="dim"))
    return out


def render_status(matrix: StatusMatrix, console: Any = None) -> None:
    """Print the matrix with rich (to ``console``, or a new one on stdout)."""
    if console is None:
        from rich.console import Console
        console = Console()
    for renderable in status_tables(matrix):
        console.print(renderable)


__all__ = ["Cell", "StatusRow", "StatusMatrix", "status_matrix", "progress_for", "chosen_results", "status_tables",
           "render_status", "SYMBOLS",
           "LEGEND", "GROUP_STEPS", "NMR_STEPS", "DONE", "PARTIAL", "RUNNING", "FAILED", "NOT_RUN",
           "NOT_APPLICABLE", "STATUS_SCHEMA_VERSION"]
