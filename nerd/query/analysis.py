"""Read-only queries behind the web UI analysis workspace.

The web UI (``nerd.webui.analysis``) shapes these results for its endpoints;
the queries themselves live here so the CLI and other readers share them.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence


def _csv_values(value: Any) -> List[str]:
    if value in (None, ""):
        return []
    return sorted({item for item in str(value).split(",") if item})


def _dict_rows(rows: Iterable[Any]) -> List[Dict[str, Any]]:
    return [dict(row) for row in rows]


def analysis_catalog(conn: Any) -> Dict[str, Any]:
    """Return experiment-aware selectors for modification runs and timecourses."""
    constructs = _dict_rows(conn.execute(
        """
        SELECT id AS construct_id, disp_name, sequence
        FROM meta_constructs
        ORDER BY LOWER(disp_name), id
        """
    ).fetchall())
    nucleotide_ids: Dict[int, List[int]] = {}
    for row in conn.execute(
        "SELECT id, construct_id FROM meta_nucleotides ORDER BY construct_id, id"
    ).fetchall():
        nucleotide_ids.setdefault(int(row["construct_id"]), []).append(int(row["id"]))
    for construct in constructs:
        construct["nucleotide_ids"] = nucleotide_ids.get(int(construct["construct_id"]), [])
    fmod_runs = _dict_rows(conn.execute(
        """
        SELECT
            fr.id AS fmod_run_id,
            fr.software_name,
            fr.software_version,
            fr.run_datetime,
            s.id AS sample_id,
            s.sample_name,
            pr.rg_id,
            pr.reaction_time,
            pr.treated,
            pr.temperature,
            pr.replicate,
            pr.probe,
            pr.probe_concentration,
            pr.rt_protocol,
            pr.done_by,
            pr.construct_id,
            mc.disp_name AS construct_name,
            COALESCE(mb.disp_name, mb.name) AS buffer_name,
            GROUP_CONCAT(DISTINCT fv.valtype) AS valtypes
        FROM probe_fmod_runs fr
        JOIN sequencing_samples s ON s.id = fr.s_id
        JOIN probe_fmod_values fv ON fv.fmod_run_id = fr.id
        JOIN probe_reactions pr ON pr.id = fv.rxn_id
        JOIN meta_constructs mc ON mc.id = pr.construct_id
        JOIN meta_buffers mb ON mb.id = pr.buffer_id
        GROUP BY fr.id
        ORDER BY fr.run_datetime DESC, fr.id DESC
        """
    ).fetchall())
    for run in fmod_runs:
        run["valtypes"] = _csv_values(run.get("valtypes"))

    reaction_groups = _dict_rows(conn.execute(
        """
        SELECT
            prg.rg_id,
            prg.rg_label,
            MIN(pr.construct_id) AS construct_id,
            COUNT(DISTINCT pr.construct_id) AS construct_count,
            GROUP_CONCAT(DISTINCT mc.disp_name) AS construct_name,
            GROUP_CONCAT(DISTINCT COALESCE(mb.disp_name, mb.name)) AS buffer_name,
            GROUP_CONCAT(DISTINCT pr.temperature) AS temperature,
            GROUP_CONCAT(DISTINCT pr.replicate) AS replicate,
            GROUP_CONCAT(DISTINCT pr.probe) AS probe,
            GROUP_CONCAT(DISTINCT pr.probe_concentration) AS probe_concentration,
            GROUP_CONCAT(DISTINCT pr.rt_protocol) AS rt_protocol,
            COUNT(DISTINCT pr.s_id) AS sample_count,
            COUNT(DISTINCT CASE WHEN pr.treated != 0 THEN pr.reaction_time END) AS timepoint_count,
            MIN(CASE WHEN pr.treated != 0 THEN pr.reaction_time END) AS time_min,
            MAX(CASE WHEN pr.treated != 0 THEN pr.reaction_time END) AS time_max,
            GROUP_CONCAT(DISTINCT fv.valtype) AS valtypes,
            (
                SELECT GROUP_CONCAT(DISTINCT tfr.valtype)
                FROM probe_tc_fit_runs tfr
                WHERE tfr.rg_id = prg.rg_id AND tfr.is_best = 1
            ) AS fit_valtypes,
            (
                SELECT COUNT(DISTINCT tfr.nt_id)
                FROM probe_tc_fit_runs tfr
                WHERE tfr.rg_id = prg.rg_id AND tfr.is_best = 1
            ) AS kobs_site_count,
            (
                SELECT COUNT(DISTINCT tfr.nt_id)
                FROM probe_tc_fit_runs tfr
                WHERE tfr.rg_id = prg.rg_id AND tfr.is_best = 1
                  AND tfr.fit_kind = 'round3_constrained'
            ) AS constrained_site_count
        FROM probe_reaction_groups prg
        JOIN probe_reactions pr ON pr.rg_id = prg.rg_id
        JOIN meta_constructs mc ON mc.id = pr.construct_id
        JOIN meta_buffers mb ON mb.id = pr.buffer_id
        JOIN probe_fmod_values fv ON fv.rxn_id = pr.id
        GROUP BY prg.rg_id
        ORDER BY COALESCE(prg.rg_label, ''), prg.rg_id
        """
    ).fetchall())
    for group in reaction_groups:
        group["valtypes"] = _csv_values(group.get("valtypes"))
        group["fit_valtypes"] = _csv_values(group.get("fit_valtypes"))

    return {
        "constructs": constructs,
        "fmod_runs": fmod_runs,
        "reaction_groups": reaction_groups,
    }


def modification_rates(conn: Any, run_ids: Sequence[int], valtype: str) -> Dict[str, Any]:
    selected = list(dict.fromkeys(int(run_id) for run_id in run_ids))
    if not selected:
        raise ValueError("Choose at least one ShapeMapper run.")
    normalized_valtype = str(valtype or "").strip()
    if not normalized_valtype:
        raise ValueError("Choose a data type.")

    placeholders = ",".join("?" for _ in selected)
    rows = _dict_rows(conn.execute(
        f"""
        SELECT
            fv.fmod_run_id,
            s.sample_name,
            fv.nt_id,
            mn.site,
            UPPER(mn.base) AS base,
            AVG(fv.fmod_val) AS fmod_val,
            MAX(fv.read_depth) AS read_depth,
            MAX(fv.outlier) AS outlier,
            COUNT(*) AS source_rows
        FROM probe_fmod_values fv
        JOIN probe_fmod_runs fr ON fr.id = fv.fmod_run_id
        JOIN sequencing_samples s ON s.id = fr.s_id
        JOIN meta_nucleotides mn ON mn.id = fv.nt_id
        WHERE fv.fmod_run_id IN ({placeholders})
          AND fv.valtype = ?
          AND fv.fmod_val IS NOT NULL
        GROUP BY fv.fmod_run_id, fv.nt_id
        ORDER BY mn.site, mn.id, fv.fmod_run_id
        """,
        (*selected, normalized_valtype),
    ).fetchall())
    for row in rows:
        row["site_base"] = f"{row['site']}{row['base']}"
    return {"run_ids": selected, "valtype": normalized_valtype, "values": rows}


def timecourse_options(conn: Any, rg_id: int) -> Dict[str, Any]:
    rows = _dict_rows(conn.execute(
        """
        SELECT DISTINCT
            fv.nt_id,
            mn.site,
            UPPER(mn.base) AS base,
            fv.valtype
        FROM probe_reactions pr
        JOIN probe_fmod_values fv ON fv.rxn_id = pr.id
        JOIN meta_nucleotides mn ON mn.id = fv.nt_id
        WHERE pr.rg_id = ? AND fv.fmod_val IS NOT NULL
        ORDER BY mn.site, mn.id, fv.valtype
        """,
        (int(rg_id),),
    ).fetchall())
    sites: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        entry = sites.setdefault(row["nt_id"], {
            "nt_id": row["nt_id"],
            "site": row["site"],
            "base": row["base"],
            "site_base": f"{row['site']}{row['base']}",
            "valtypes": [],
        })
        entry["valtypes"].append(row["valtype"])
    return {"rg_id": int(rg_id), "sites": list(sites.values())}


def timecourse_observations(
    conn: Any, rg_id: int, nt_ids: Sequence[int], valtype: str
) -> List[Dict[str, Any]]:
    """fmod observations of the given sites in one reaction group, all runs."""
    selected = [int(nt_id) for nt_id in nt_ids]
    placeholders = ",".join("?" for _ in selected)
    rows = _dict_rows(conn.execute(
        f"""
        SELECT
            fv.nt_id,
            mn.site,
            UPPER(mn.base) AS base,
            pr.id AS reaction_id,
            pr.reaction_time,
            CASE WHEN pr.treated = 0 THEN 0.0 ELSE pr.reaction_time END AS plot_time,
            pr.treated,
            pr.temperature,
            pr.replicate,
            s.sample_name,
            s.to_drop,
            fv.fmod_run_id,
            fv.fmod_val,
            fv.read_depth,
            fv.outlier
        FROM probe_reactions pr
        JOIN sequencing_samples s ON s.id = pr.s_id
        JOIN probe_fmod_values fv ON fv.rxn_id = pr.id
        JOIN meta_nucleotides mn ON mn.id = fv.nt_id
        WHERE pr.rg_id = ?
          AND fv.nt_id IN ({placeholders})
          AND fv.valtype = ?
          AND fv.fmod_val IS NOT NULL
        ORDER BY mn.site, plot_time, pr.id, fv.fmod_run_id
        """,
        (int(rg_id), *selected, str(valtype)),
    ).fetchall())
    for row in rows:
        row["site_base"] = f"{row['site']}{row['base']}"
    return rows
