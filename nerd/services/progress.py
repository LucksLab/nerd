"""The experiment tree and its progress (S7), for the web UI's sidebar.

Built from :func:`nerd.read.status.status_matrix`, the same cells ``nerd
status`` prints, so the two always agree for the same ``owner``:

* reaction groups, each with its reactions (the probing samples it holds)
  and, under each reaction, its sequencing samples (the sample itself and
  any derived samples);
* NMR reactions.

Every node has ``progress: {step: {state, n_accepted, n_ran, n_total,
running, n_excluded, n_failed, fresh, note, result_id, version, owner}}``
for the steps that apply to it (see :mod:`nerd.read.progress` for the
states).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nerd.read import progress as P
from nerd.services.common import ProjectLike, open_reader


def _entry(progress: P.Progress, *, note: Optional[str] = None, n_staged: int = 0) -> Dict[str, Any]:
    counts = progress.counts or {}
    single = progress.counts is None or progress.result_id is not None
    total = counts.get("total", 1 if single and progress.state != P.NA else 0)
    entry = {
        "state": progress.state,
        "n_accepted": counts.get(P.ACCEPTED, int(progress.state == P.ACCEPTED)),
        "n_ran": counts.get(P.RAN, int(progress.state == P.RAN)),
        "n_total": total,
        "running": counts.get(P.RUNNING, int(progress.state == P.RUNNING)),
        "n_excluded": counts.get(P.EXCLUDED, int(progress.state == P.EXCLUDED)),
        "n_failed": progress.n_failed,
        "fresh": counts.get("fresh", int(progress.fresh)),
        "n_staged": n_staged,
        "result_id": progress.result_id, "version": progress.version, "owner": progress.owner,
        "accepted_via": progress.accepted_via, "symbol": progress.symbol,
        "note": note,
    }
    if entry["note"] is None and progress.n_failed and progress.state in (P.NONE, P.PARTIAL):
        entry["note"] = "%d failed attempt%s" % (progress.n_failed, "" if progress.n_failed == 1 else "s")
    return entry


def _cell_entry(cell) -> Dict[str, Any]:
    note = None
    if cell.extra.get("stale"):
        note = "stale: the counts it used are no longer the most recent"
    return dict(_entry(cell.progress, note=note, n_staged=int(cell.extra.get("n_staged") or 0)),
                round=cell.extra.get("round_reached"), symbol=cell.progress_symbol)


def tree(project: ProjectLike = None, *, owner: Optional[str] = None) -> Dict[str, Any]:
    """The tree of groups, reactions and sequencing samples (or NMR reactions), each with its progress."""
    from nerd.read.status import progress_for, status_matrix

    root, conn = open_reader(project)
    try:
        filters = {"owner": owner} if owner else {}
        matrix = status_matrix(conn, **filters)
        samples = {str(r["sample_id"]): dict(r) for r in conn.execute(
            "SELECT sample_id, sample_name, reaction_time_s, treated, temperature_c, replicate "
            "FROM temp.v_samples WHERE sample_kind = 'sample'")}
        derived: Dict[str, List[Dict[str, Any]]] = {}
        for row in conn.execute("SELECT id, parent_sample_id, child_name, kind FROM temp.derived_samples "
                                "ORDER BY child_name"):
            derived.setdefault(str(row["parent_sample_id"]), []).append(dict(row))
        derived_progress = progress_for(conn, "mut_count", [d["id"] for rows in derived.values() for d in rows],
                                        **filters)
        groups = []
        for row in matrix.groups:
            mc = row.cells["mut_count"]
            reactions = []
            for sample_id, progress in mc.subjects.items():
                sample = samples.get(sample_id, {})
                sequencing = [{"id": sample_id, "name": sample.get("sample_name"), "kind": "sample",
                               "progress": {"mut_count": _entry(progress)}}]
                for child in derived.get(sample_id, []):
                    sequencing.append({"id": child["id"], "name": child["child_name"], "kind": "derived_sample",
                                       "derived_kind": child["kind"],
                                       "progress": {"mut_count": _entry(derived_progress[child["id"]])}})
                reactions.append({
                    "id": sample_id, "name": sample.get("sample_name"),
                    "time_s": sample.get("reaction_time_s"), "treated": bool(sample.get("treated")),
                    "temperature_c": sample.get("temperature_c"), "replicate": sample.get("replicate"),
                    "progress": {"mut_count": _entry(progress)}, "sequencing_samples": sequencing})
            reactions.sort(key=lambda r: (not r["treated"], r["time_s"] or 0, str(r["name"])))
            groups.append({"id": row.id, "label": row.label, **row.info,
                           "progress": {step: _cell_entry(cell) for step, cell in row.cells.items()},
                           "reactions": reactions})
        nmr = [{"id": row.id, "label": row.label, **row.info,
                "progress": {step: _cell_entry(cell) for step, cell in row.cells.items()}} for row in matrix.nmr]
        kind = "nmr" if nmr and not groups else "probing"
        return {"experiment_root": str(root), "kind": kind, "owner": matrix.selection.owner,
                "group_steps": ["mut_count", "timecourse", "tempgrad"], "nmr_steps": ["nmr_kinetic_fit", "tempgrad"],
                "groups": groups, "nmr_reactions": nmr, "states": list(P.AGGREGATE_STATES),
                "legend": dict(P.LEGEND)}
    finally:
        conn.close()


__all__ = ["tree"]
