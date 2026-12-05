"""CSV exports from a project reader.

The same CSVs as 0.2's ``nerd export mut_count|probe_timecourse``, read
from the stores under the default selection (or a :class:`Selection`),
plus tempgrad and NMR exports. The 0.2 columns keep their names and order;
new columns are appended:

* mut_count: ``owner``, ``version``, ``result_id``.
* timecourse (0.2's probe_timecourse): ``rg_label``, ``owner``,
  ``version``, ``result_id``. ``rg_label`` is new because one export can
  now hold several groups at the same temperature and replicate.
* tempgrad and nmr_kinetic_fit are new; their columns are the views'
  names, which carry units.

Each export takes exactly one selector: names (samples, groups, series or
NMR reactions), ``all_*=True``, or ``task_id``.
"""

from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO, Tuple

from nerd.read.select import ReadError, Selection, as_selection, select_rows
from nerd.read.values import complete_rates

_PROVENANCE = ["owner", "version", "result_id"]

MUT_COUNT_COLUMNS = ["sample", "site", "base", "valtype", "mutation_rate", "read_depth"] + _PROVENANCE
TIMECOURSE_COLUMNS = [
    "site", "base", "construct", "temp", "rep", "buffer", "kappa", "kappa_err", "kobs", "kobs_err", "kdeg",
    "kdeg_err", "r2", "chisq", "best_fit_kind", "best_round", "reached_constrained", "round_note", "rg_label",
] + _PROVENANCE
#: 0.2's name for the timecourse export's columns.
PROBE_TIMECOURSE_COLUMNS = TIMECOURSE_COLUMNS
TEMPGRAD_COLUMNS = [
    "series_key", "fit_name", "fit_kind", "data_source", "target_label", "site", "base", "valtype", "construct",
    "temperatures_c", "n_temperatures", "ea_kcal_per_mol", "ea_err_kcal_per_mol", "slope_k", "slope_err_k",
    "intercept_ln_per_s", "intercept_err_ln_per_s", "dh_kcal_per_mol", "dh_err_kcal_per_mol", "tm_c", "tm_err_c",
    "r2", "engine",
] + _PROVENANCE
NMR_COLUMNS = [
    "reaction", "reaction_type", "temperature_c", "replicate", "probe", "probe_concentration_m", "substrate",
    "substrate_concentration_m", "buffer", "additives", "species", "model", "k_value", "k_error", "k_units",
    "kdeg_per_s", "r2", "fit_status", "nmr_reaction_id",
] + _PROVENANCE


def _selector(names: Optional[Sequence[str]], every: bool, task_id: Optional[str], what: str, flag: str) -> List[str]:
    chosen = [str(n) for n in (names or []) if str(n).strip()]
    if sum((bool(chosen), bool(every), task_id is not None)) != 1:
        raise ReadError("Choose exactly one selector: %s, %s or a task ID." % (what, flag),
                        hint="Name the %s, or export them all, or one task's results." % what)
    return chosen


def _selection(selection: Optional[Selection], task_id: Optional[str], filters: Dict[str, Any]) -> Selection:
    if task_id is not None:
        if selection is not None:
            raise ReadError("Pass a task ID or a Selection, not both.", hint="Put task_id in the Selection.")
        filters = dict(filters, task_id=task_id)
    return as_selection(selection, **filters)


def _in(column: str, values: Sequence[str], prefix: str) -> Tuple[str, Dict[str, Any]]:
    names = ["%s%d" % (prefix, i) for i in range(len(values))]
    return "%s IN (%s)" % (column, ", ".join(":" + n for n in names)), dict(zip(names, values))


def _missing(wanted: Sequence[str], found: Sequence[str], what: str, selection: Selection) -> None:
    missing = sorted(set(wanted) - set(found))
    if missing:
        raise ReadError("No %s results for %s: %s." % (what, selection.describe(), ", ".join(missing)),
                        hint="Check the names, or widen the selection (another owner, or include_all_versions).")


def mut_count_rows(
    conn: sqlite3.Connection,
    *,
    samples: Optional[Sequence[str]] = None,
    groups: Optional[Sequence[str]] = None,
    all_samples: bool = False,
    task_id: Optional[str] = None,
    selection: Optional[Selection] = None,
    **filters: Any,
) -> List[Dict[str, Any]]:
    """Per-nucleotide mutation rates of each sample's selected mut_count result.

    ``samples`` are sample names; ``groups`` are reaction group labels or IDs
    (their samples).
    """
    sample_names = [str(n) for n in (samples or []) if str(n).strip()]
    group_names = [str(n) for n in (groups or []) if str(n).strip()]
    if sample_names and group_names:
        raise ReadError("Choose samples or groups, not both.", hint="Export one kind of selection at a time.")
    _selector(sample_names or group_names, all_samples, task_id, "samples or groups", "all_samples")
    chosen = _selection(selection, task_id, filters)
    where, params = "1", {}
    if sample_names:
        where, params = _in("sample_name", sample_names, "s")
    elif group_names:
        clause, params = _in("g.label", group_names, "g")
        id_clause, id_params = _in("g.id", group_names, "i")
        params.update(id_params)
        where = ("COALESCE(parent_sample_id, sample_id) IN (SELECT m.sample_id FROM temp.reaction_group_members m "
                 "JOIN temp.reaction_groups g ON g.id = m.group_id WHERE %s OR %s)" % (clause, id_clause))
    rows = select_rows(conn, "v_mut_count", chosen, where=where, params=params,
                       order_by="sample_name, site, valtype, created_at")
    if sample_names:
        _missing(sample_names, [r["sample_name"] for r in rows], "mut_count", chosen)
    if not rows:
        raise ReadError("No mut_count results for %s." % chosen.describe(),
                        hint="Run mut_count first, or widen the selection.")
    return [{"sample": r["sample_name"], "site": r["site"], "base": r["base"], "valtype": r["valtype"],
             "mutation_rate": r["fmod"], "read_depth": r["read_depth"], "owner": r["owner"],
             "version": r["version"], "result_id": r["result_id"]} for r in rows]


def _group_where(groups: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
    labels, params = _in("rg_label", groups, "g")
    ids, id_params = _in("rg_id", groups, "i")
    params.update(id_params)
    return "(%s OR %s)" % (labels, ids), params


def timecourse_rows(
    conn: sqlite3.Connection,
    *,
    groups: Optional[Sequence[str]] = None,
    all_groups: bool = False,
    task_id: Optional[str] = None,
    selection: Optional[Selection] = None,
    **filters: Any,
) -> List[Dict[str, Any]]:
    """Each site's best fit of each group's selected timecourse result (0.2's probe_timecourse export)."""
    wanted = _selector(groups, all_groups, task_id, "reaction groups", "all_groups")
    chosen = _selection(selection, task_id, filters)
    where, params = _group_where(wanted) if wanted else ("1", {})
    rows = select_rows(conn, "v_timecourse_rates", chosen, where=where, params=params,
                       order_by="rg_label, site, valtype, created_at")
    if wanted:
        found = [r["rg_label"] for r in rows] + [r["rg_id"] for r in rows]
        _missing(wanted, found, "timecourse", chosen)
    if not rows:
        raise ReadError("No timecourse site fits for %s." % chosen.describe(),
                        hint="Run timecourse first, or widen the selection.")
    out = []
    for row in rows:
        r = complete_rates(row)
        out.append({
            "site": r["site"], "base": r["base"], "construct": r["construct"], "temp": r["temperature_c"],
            "rep": r["replicate"], "buffer": r["buffer"], "kappa": r["kappa"], "kappa_err": r["kappa_err"],
            "kobs": r["kobs_per_s"], "kobs_err": r["kobs_err_per_s"], "kdeg": r["kdeg_per_s"],
            "kdeg_err": r["kdeg_err_per_s"], "r2": r["r2"], "chisq": r["chisq"],
            "best_fit_kind": r["best_fit_kind"], "best_round": r["best_round"],
            "reached_constrained": r["reached_constrained"], "round_note": r["round_note"],
            "rg_label": r["rg_label"], "owner": r["owner"], "version": r["version"], "result_id": r["result_id"],
        })
    return out


#: 0.2's name for the timecourse export.
probe_timecourse_rows = timecourse_rows


def tempgrad_rows(
    conn: sqlite3.Connection,
    *,
    series: Optional[Sequence[str]] = None,
    all_series: bool = False,
    task_id: Optional[str] = None,
    selection: Optional[Selection] = None,
    **filters: Any,
) -> List[Dict[str, Any]]:
    """Arrhenius and two-state fits of each series' selected tempgrad result.

    ``series`` are series keys or ``metadata.fit_name`` values.
    """
    wanted = _selector(series, all_series, task_id, "series", "all_series")
    chosen = _selection(selection, task_id, filters)
    where, params = "1", {}
    if wanted:
        keys, params = _in("series_key", wanted, "k")
        names, name_params = _in("fit_name", wanted, "n")
        params.update(name_params)
        where = "(%s OR %s)" % (keys, names)
    rows = select_rows(conn, "v_tempgrad_fits", chosen, where=where, params=params,
                       order_by="series_key, fit_kind, target_label, created_at")
    if wanted:
        _missing(wanted, [r["series_key"] for r in rows] + [r["fit_name"] for r in rows], "tempgrad", chosen)
    if not rows:
        raise ReadError("No tempgrad fits for %s." % chosen.describe(),
                        hint="Run tempgrad first, or widen the selection.")
    return [{column: row.get(column) for column in TEMPGRAD_COLUMNS} for row in rows]


def nmr_rows(
    conn: sqlite3.Connection,
    *,
    reactions: Optional[Sequence[str]] = None,
    all_reactions: bool = False,
    task_id: Optional[str] = None,
    selection: Optional[Selection] = None,
    **filters: Any,
) -> List[Dict[str, Any]]:
    """Rate constants of each NMR reaction's selected nmr_kinetic_fit result.

    ``reactions`` are NMR reaction IDs or data folder names (``nmr_label``).
    """
    wanted = _selector(reactions, all_reactions, task_id, "NMR reactions", "all_reactions")
    chosen = _selection(selection, task_id, filters)
    where, params = "1", {}
    if wanted:
        ids, params = _in("nmr_reaction_id", wanted, "r")
        labels, label_params = _in("nmr_label", wanted, "l")
        params.update(label_params)
        where = "(%s OR %s)" % (ids, labels)
    rows = select_rows(conn, "v_nmr_rates", chosen, where=where, params=params,
                       order_by="reaction_type, temperature_c, replicate, nmr_label, fit_index, created_at")
    if wanted:
        _missing(wanted, [r["nmr_reaction_id"] for r in rows] + [r["nmr_label"] for r in rows],
                 "nmr_kinetic_fit", chosen)
    if not rows:
        raise ReadError("No NMR fits for %s." % chosen.describe(),
                        hint="Run nmr_kinetic_fit first, or widen the selection.")
    return [dict({column: row.get(column) for column in NMR_COLUMNS}, reaction=row["nmr_label"]) for row in rows]


#: Export name -> (columns, rows function, selector keyword, all-flag keyword).
EXPORTS: Dict[str, Tuple[List[str], Callable[..., List[Dict[str, Any]]], str, str]] = {
    "mut_count": (MUT_COUNT_COLUMNS, mut_count_rows, "samples", "all_samples"),
    "timecourse": (TIMECOURSE_COLUMNS, timecourse_rows, "groups", "all_groups"),
    "probe_timecourse": (TIMECOURSE_COLUMNS, timecourse_rows, "groups", "all_groups"),
    "tempgrad": (TEMPGRAD_COLUMNS, tempgrad_rows, "series", "all_series"),
    "nmr_kinetic_fit": (NMR_COLUMNS, nmr_rows, "reactions", "all_reactions"),
}


def write_csv(
    rows: Sequence[Dict[str, Any]],
    fieldnames: Sequence[str],
    output: Optional[Path] = None,
    *,
    stdout: Optional[TextIO] = None,
) -> Optional[Path]:
    """Write rows to ``output`` (made with its folder), or to stdout when output is None."""
    if output is None:
        handle: TextIO = stdout or sys.stdout
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        return None
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return output


def export_csv(conn: sqlite3.Connection, name: str, output: Optional[Path] = None, *,
               stdout: Optional[TextIO] = None, **options: Any) -> Tuple[Optional[Path], int]:
    """Run export ``name`` (a key of :data:`EXPORTS`) and write it; returns (path or None, row count)."""
    if name not in EXPORTS:
        raise ReadError("Unknown export %r." % name, hint="Use one of %s." % ", ".join(EXPORTS))
    columns, rows_of, _, _ = EXPORTS[name]
    rows = rows_of(conn, **options)
    return write_csv(rows, columns, output, stdout=stdout), len(rows)


__all__ = ["MUT_COUNT_COLUMNS", "TIMECOURSE_COLUMNS", "PROBE_TIMECOURSE_COLUMNS", "TEMPGRAD_COLUMNS",
           "NMR_COLUMNS", "EXPORTS", "mut_count_rows", "timecourse_rows", "probe_timecourse_rows",
           "tempgrad_rows", "nmr_rows", "write_csv", "export_csv"]
