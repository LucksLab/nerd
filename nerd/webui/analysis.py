"""Response shapes for the Web UI analysis and browse workspaces, read through :mod:`nerd.read`.

Every read goes through an experiment reader (``open_project_reader``): the
mutation rates are ``v_mut_count`` rows, the fits are ``v_timecourse_rates``
rows (each site's best fit in the most recent usable timecourse result,
completed with :func:`nerd.read.complete_rates`), and groups come from
``v_reaction_groups``.

The page's script was written for 0.2's integer row IDs, so the 0.3 string
IDs (``con_``, ``res_``, ``grp_``) are handed to it as small integers by
:class:`Handles`, and a nucleotide is its site number. The whole web UI is
redesigned in 0.4; this keeps the current page working until then.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nerd.read import Selection, complete_rates, select_rows
from nerd.read.select import view_sql

__all__ = [
    "Handles", "analysis_catalog", "kinetic_rates", "modification_rates", "timecourse_data",
    "timecourse_options", "construct_of", "browse_entities",
]

_ROUND_FIELDS = ("best_round", "reached_constrained", "round_note")
#: Every version of every result: a handle may name a result that is not the latest.
_EVERY_VERSION = Selection.of(include_all_versions=True)


class Handles:
    """Small integers standing in for string IDs, stable for the life of the server."""

    def __init__(self) -> None:
        self._handles: Dict[Tuple[str, str], int] = {}
        self._ids: Dict[Tuple[str, int], str] = {}

    def handle(self, kind: str, ident: Optional[str]) -> Optional[int]:
        if ident is None:
            return None
        key = (kind, str(ident))
        if key not in self._handles:
            number = sum(1 for k in self._handles if k[0] == kind) + 1
            self._handles[key] = number
            self._ids[(kind, number)] = str(ident)
        return self._handles[key]

    def ident(self, kind: str, handle: int) -> str:
        try:
            return self._ids[(kind, int(handle))]
        except (KeyError, TypeError, ValueError):
            raise ValueError("Unknown %s %s; reload the page." % (kind.replace("_", " "), handle)) from None


def _rows(conn: Any, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
    return [dict(row) for row in conn.execute(sql, tuple(params))]


def _split(value: Any, sep: str = ",") -> List[str]:
    if value in (None, ""):
        return []
    return sorted({item for item in str(value).split(sep) if item})


def _in(values: Sequence[Any]) -> str:
    return ", ".join("?" for _ in values) or "NULL"


def _required_valtype(valtype: str) -> str:
    normalized = str(valtype or "").strip()
    if not normalized:
        raise ValueError("Choose a data type.")
    return normalized


def construct_of(conn: Any, construct_id: str) -> Optional[Dict[str, Any]]:
    rows = _rows(conn, "SELECT id, disp_name, sequence FROM constructs WHERE id = ?", (construct_id,))
    return rows[0] if rows else None


def _group_members(conn: Any) -> Dict[str, List[str]]:
    members: Dict[str, List[str]] = {}
    for row in conn.execute("SELECT sample_id, group_id FROM reaction_group_members ORDER BY group_id"):
        members.setdefault(str(row["sample_id"]), []).append(str(row["group_id"]))
    return members


def analysis_catalog(conn: Any, handles: Handles) -> Dict[str, Any]:
    """Constructs, mut_count results ("runs") and reaction groups, for the selectors."""
    sites: Dict[str, List[int]] = {}
    for row in conn.execute("SELECT construct_id, site FROM nucleotides ORDER BY construct_id, site"):
        sites.setdefault(str(row["construct_id"]), []).append(int(row["site"]))
    # A nucleotide is its site number (see the module docstring).
    constructs = [{
        "construct_id": handles.handle("construct", row["id"]), "disp_name": row["disp_name"],
        "sequence": row["sequence"], "nucleotide_ids": sites.get(str(row["id"]), []),
    } for row in _rows(conn, "SELECT id, disp_name, sequence FROM constructs ORDER BY LOWER(disp_name), id")]

    members = _group_members(conn)
    sql, params = view_sql(conn, "v_mut_count", Selection())
    runs = [dict(row) for row in conn.execute("""
        SELECT result_id, sample_id, sample_name, construct_id, construct, buffer, probe,
               probe_concentration_m, temperature_c, reaction_time_s, treated, replicate, rt_protocol,
               done_by, MIN(software_name) AS software_name, MIN(software_version) AS software_version,
               MIN(run_datetime) AS run_datetime, GROUP_CONCAT(DISTINCT valtype) AS valtypes
        FROM (%s) GROUP BY result_id ORDER BY run_datetime DESC, result_id DESC""" % sql, params)]
    fmod_runs = []
    for run in runs:
        groups = members.get(str(run["sample_id"]), [])
        fmod_runs.append({
            "fmod_run_id": handles.handle("result", run["result_id"]),
            "result_id": run["result_id"],
            "software_name": run["software_name"], "software_version": run["software_version"],
            "run_datetime": run["run_datetime"],
            "sample_id": run["sample_id"], "sample_name": run["sample_name"],
            "rg_id": handles.handle("group", groups[0]) if groups else None,
            "reaction_time": run["reaction_time_s"], "treated": run["treated"],
            "temperature": run["temperature_c"], "replicate": run["replicate"], "probe": run["probe"],
            "probe_concentration": run["probe_concentration_m"], "rt_protocol": run["rt_protocol"],
            "done_by": run["done_by"],
            "construct_id": handles.handle("construct", run["construct_id"]),
            "construct_name": run["construct"], "buffer_name": run["buffer"],
            "valtypes": _split(run["valtypes"]),
        })

    counted = {str(run["sample_id"]): run for run in runs}
    fits: Dict[str, Dict[str, Any]] = {}
    for row in select_rows(conn, "v_timecourse_rates"):
        entry = fits.setdefault(str(row["rg_id"]), {"valtypes": set(), "sites": set(), "constrained": set()})
        entry["valtypes"].add(row["valtype"])
        if row["kobs_per_s"] is not None or row["ln_kobs"] is not None:
            entry["sites"].add(row["site"])
        if row["best_fit_kind"] == "round3_constrained":
            entry["constrained"].add(row["site"])
    reaction_groups = []
    for group in _rows(conn, "SELECT * FROM v_reaction_groups ORDER BY rg_label, rg_id"):
        ident = str(group["rg_id"])
        samples = [counted[s] for s, gs in members.items() if ident in gs and s in counted]
        if not samples:
            continue  # only groups with mut_count results, as before
        treated_times = [s["reaction_time_s"] for s in samples if s["treated"]]
        valtypes = sorted({v for s in samples for v in _split(s["valtypes"])})
        fit = fits.get(ident, {"valtypes": set(), "sites": set(), "constrained": set()})
        construct_ids = sorted({str(s["construct_id"]) for s in samples})
        reaction_groups.append({
            "rg_id": handles.handle("group", ident), "group_id": ident, "rg_label": group["rg_label"],
            "construct_id": handles.handle("construct", construct_ids[0]) if construct_ids else None,
            "construct_count": len(construct_ids), "construct_name": group["construct"],
            "buffer_name": group["buffer"],
            "temperature": ",".join(_split(",".join(str(s["temperature_c"]) for s in samples))),
            "replicate": group["replicates"], "probe": group["probe"],
            "probe_concentration": group["probe_concentration_m"], "rt_protocol": group["rt_protocol"],
            "sample_count": group["n_samples"], "timepoint_count": len(set(treated_times)),
            "time_min": min(treated_times) if treated_times else None,
            "time_max": max(treated_times) if treated_times else None,
            "valtypes": valtypes, "fit_valtypes": sorted(fit["valtypes"]),
            "kobs_site_count": len(fit["sites"]), "constrained_site_count": len(fit["constrained"]),
        })
    return {"constructs": constructs, "fmod_runs": fmod_runs, "reaction_groups": reaction_groups}


def modification_rates(conn: Any, handles: Handles, run_ids: Sequence[int], valtype: str) -> Dict[str, Any]:
    selected = list(dict.fromkeys(int(run_id) for run_id in run_ids))
    if not selected:
        raise ValueError("Choose at least one ShapeMapper run.")
    normalized_valtype = _required_valtype(valtype)
    result_ids = [handles.ident("result", handle) for handle in selected]
    names = {"r%d" % i: rid for i, rid in enumerate(result_ids)}
    rows = select_rows(
        conn, "v_mut_count", _EVERY_VERSION,
        where="result_id IN (%s) AND valtype = :valtype AND fmod IS NOT NULL" % ", ".join(":" + n for n in names),
        params=dict(names, valtype=normalized_valtype), order_by="site, result_id")
    values = []
    for row in rows:
        base = str(row["base"] or "").upper()
        values.append({
            "fmod_run_id": handles.handle("result", row["result_id"]), "sample_name": row["sample_name"],
            "nt_id": int(row["site"]), "site": int(row["site"]), "base": base,
            "fmod_val": row["fmod"], "read_depth": row["read_depth"], "outlier": row["outlier"],
            "source_rows": 1, "site_base": "%s%s" % (row["site"], base),
        })
    return {"run_ids": selected, "valtype": normalized_valtype, "values": values}


def _best_by_site(conn: Any, group_ids: Sequence[str], valtype: str,
                  sites: Optional[Sequence[int]] = None) -> List[Dict[str, Any]]:
    names = {"g%d" % i: gid for i, gid in enumerate(group_ids)}
    where = "rg_id IN (%s) AND valtype = :valtype" % ", ".join(":" + n for n in names)
    params: Dict[str, Any] = dict(names, valtype=valtype)
    if sites:
        site_names = {"s%d" % i: int(site) for i, site in enumerate(sites)}
        where += " AND site IN (%s)" % ", ".join(":" + n for n in site_names)
        params.update(site_names)
    return [complete_rates(row) for row in select_rows(conn, "v_timecourse_rates", where=where, params=params,
                                                        order_by="site")]


def kinetic_rates(conn: Any, handles: Handles, rg_ids: Sequence[int], valtype: str) -> Dict[str, Any]:
    """Each group's best kobs per site, from its most recent usable timecourse result."""
    selected = list(dict.fromkeys(int(rg_id) for rg_id in rg_ids))
    if not selected:
        raise ValueError("Choose at least one reaction group.")
    normalized_valtype = _required_valtype(valtype)
    group_ids = [handles.ident("group", handle) for handle in selected]
    values = []
    for row in _best_by_site(conn, group_ids, normalized_valtype):
        kobs, log_kobs = row["kobs_per_s"], row["ln_kobs"]
        if kobs is None or log_kobs is None or kobs <= 0:
            continue
        base = str(row["base"] or "").upper()
        values.append({
            "fit_run_id": row["result_id"], "rg_id": handles.handle("group", row["rg_id"]),
            "rg_label": row["rg_label"], "nt_id": int(row["site"]), "site": int(row["site"]), "base": base,
            "fit_kind": row["best_fit_kind"], "model": row["model"], "created_at": row["created_at"],
            "log_kdeg": row["ln_kdeg"], "kdeg": row["kdeg_per_s"], "log_kappa": row["ln_kappa"],
            "kappa": row["kappa"], "log_kobs": log_kobs, "kobs": kobs, "r2": row["r2"],
            "site_base": "%s%s" % (row["site"], base),
            **{field: row[field] for field in _ROUND_FIELDS},
        })
    values.sort(key=lambda row: (int(row["site"]), selected.index(int(row["rg_id"]))))
    return {"rg_ids": selected, "valtype": normalized_valtype, "values": values}


def _group_samples(conn: Any, group_id: str) -> List[str]:
    return [str(row[0]) for row in conn.execute(
        "SELECT sample_id FROM reaction_group_members WHERE group_id = ?", (group_id,))]


def _group_observations(conn: Any, group_id: str, valtype: Optional[str] = None,
                        sites: Optional[Sequence[int]] = None) -> List[Dict[str, Any]]:
    samples = _group_samples(conn, group_id)
    names = {"m%d" % i: sid for i, sid in enumerate(samples)}
    where = "sample_id IN (%s) AND fmod IS NOT NULL" % (", ".join(":" + n for n in names) or "NULL")
    params: Dict[str, Any] = dict(names)
    if valtype is not None:
        where += " AND valtype = :valtype"
        params["valtype"] = valtype
    if sites:
        site_names = {"s%d" % i: int(site) for i, site in enumerate(sites)}
        where += " AND site IN (%s)" % ", ".join(":" + n for n in site_names)
        params.update(site_names)
    return select_rows(conn, "v_mut_count", where=where, params=params, order_by="site, reaction_time_s")


def timecourse_options(conn: Any, handles: Handles, rg_id: int) -> Dict[str, Any]:
    group_id = handles.ident("group", rg_id)
    sites: Dict[int, Dict[str, Any]] = {}
    for row in _group_observations(conn, group_id):
        site = int(row["site"])
        base = str(row["base"] or "").upper()
        entry = sites.setdefault(site, {"nt_id": site, "site": site, "base": base,
                                        "site_base": "%s%s" % (site, base), "valtypes": []})
        if row["valtype"] not in entry["valtypes"]:
            entry["valtypes"].append(row["valtype"])
    return {"rg_id": int(rg_id), "sites": [sites[key] for key in sorted(sites)]}


def _fit_curve(row: Dict[str, Any], time_max: float, points: int = 200) -> List[Dict[str, float]]:
    """Model curve of a stored fit, or [] when it lacks ln_kappa, ln_kdeg or ln_fmod0."""
    log_kappa, log_kdeg, log_fmod0 = row.get("ln_kappa"), row.get("ln_kdeg"), row.get("ln_fmod0")
    if None in (log_kappa, log_kdeg, log_fmod0):
        return []
    try:
        kappa, kdeg, fmod0 = math.exp(log_kappa), math.exp(log_kdeg), math.exp(log_fmod0)
    except OverflowError:
        return []
    upper = max(1.0, float(time_max))
    curve = []
    for index in range(points):
        time = upper * index / (points - 1)
        value = 1.0 - math.exp(-kappa * (1.0 - math.exp(-kdeg * time))) + fmod0
        if not math.isfinite(value):
            return []
        curve.append({"time": time, "fmod_val": value})
    return curve


def timecourse_data(conn: Any, handles: Handles, rg_id: int, nt_ids: Sequence[int], valtype: str, *,
                    include_fits: bool = True) -> Dict[str, Any]:
    selected = list(dict.fromkeys(int(nt_id) for nt_id in nt_ids))
    if not 1 <= len(selected) <= 3:
        raise ValueError("Choose between one and three nucleotide sites.")
    normalized_valtype = _required_valtype(valtype)
    group_id = handles.ident("group", rg_id)
    rows = _group_observations(conn, group_id, normalized_valtype, selected)
    fit_by_site = ({int(row["site"]): row for row in _best_by_site(conn, [group_id], normalized_valtype, selected)}
                   if include_fits else {})
    series: List[Dict[str, Any]] = []
    for site in selected:
        observations = []
        for row in rows:
            if int(row["site"]) != site:
                continue
            base = str(row["base"] or "").upper()
            observations.append({
                "nt_id": site, "site": site, "base": base, "site_base": "%s%s" % (site, base),
                "reaction_id": row["sample_id"], "reaction_time": row["reaction_time_s"],
                "plot_time": 0.0 if not row["treated"] else row["reaction_time_s"],
                "treated": row["treated"], "temperature": row["temperature_c"], "replicate": row["replicate"],
                "sample_name": row["sample_name"], "to_drop": 0,
                "fmod_run_id": handles.handle("result", row["result_id"]),
                "fmod_val": row["fmod"], "read_depth": row["read_depth"], "outlier": row["outlier"],
            })
        if not observations:
            continue
        item: Dict[str, Any] = {
            "nt_id": site, "site": site, "base": observations[0]["base"],
            "site_base": observations[0]["site_base"], "observations": observations, "fit": None,
        }
        fit = fit_by_site.get(site)
        if fit is not None:
            max_time = max(float(row["plot_time"] or 0.0) for row in observations)
            item["fit"] = {
                "fit_run_id": fit["result_id"], "fit_kind": fit["best_fit_kind"], "model": fit["model"],
                "created_at": fit["created_at"], "r2": fit["r2"], "kobs": fit["kobs_per_s"],
                "kdeg": fit["kdeg_per_s"], "curve": _fit_curve(fit, max_time),
                **{field: fit[field] for field in _ROUND_FIELDS},
            }
        series.append(item)
    return {"rg_id": int(rg_id), "valtype": normalized_valtype, "series": series}


def browse_entities(conn: Any) -> Dict[str, Any]:
    """The experiment's inputs for the read-only view and edit workspaces."""
    count = {
        "construct": "SELECT COUNT(*) FROM samples WHERE construct_id = ?",
        "buffer": "SELECT COUNT(*) FROM samples WHERE buffer_id = ?",
        "sequencing_run": "SELECT COUNT(*) FROM samples WHERE sequencing_run_id = ?",
    }
    entities: Dict[str, List[Dict[str, Any]]] = {
        "construct": _rows(conn, "SELECT id, family, name, version, sequence, disp_name FROM constructs "
                                 "ORDER BY LOWER(disp_name), id"),
        "buffer": _rows(conn, "SELECT id, name, pH, composition, disp_name FROM buffers ORDER BY LOWER(name), id"),
        "sequencing_run": _rows(conn, "SELECT id, run_name, date, sequencer, run_manager FROM sequencing_runs "
                                      "ORDER BY run_name, id"),
    }
    for kind, records in entities.items():
        for record in records:
            record["reference_count"] = int(conn.execute(count[kind], (record["id"],)).fetchone()[0])
    samples = _rows(conn, "SELECT * FROM v_samples ORDER BY LOWER(sample_name), sample_id")
    entities["probe_sample"] = [{
        "reaction_id": row["sample_id"], "sample_id": row["sample_id"], "sample_name": row["sample_name"],
        "sequencing_run_name": row["sequencing_run"], "fq_source": row["fq_source"], "fq_dir": row["fq_dir"],
        "r1_file": row["r1_file"], "r2_file": row["r2_file"], "reaction_group": row["reaction_groups"],
        "temperature": row["temperature_c"], "replicate": row["replicate"], "reaction_time": row["reaction_time_s"],
        "probe": row["probe"], "probe_concentration": row["probe_concentration_m"], "RT": row["rt_protocol"],
        "treated": row["treated"], "buffer": row["buffer"], "construct": row["construct"],
        "done_by": row["done_by"], "additives": row["additives"],
        "reference_count": int(conn.execute("SELECT COUNT(*) FROM v_results WHERE subject_id = ?",
                                            (row["sample_id"],)).fetchone()[0]),
    } for row in samples]
    groups = _rows(conn, "SELECT rg_id, rg_label FROM v_reaction_groups ORDER BY LOWER(rg_label), rg_id")
    return {"entities": entities, "reaction_groups": groups}
