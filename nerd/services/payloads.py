"""What a result holds, by step, for the review (B3b): payloads, k_deg, residuals and k_deg candidates.

Everything here reads an experiment reader (:func:`nerd.read.open_project_reader`)
and writes nothing. Units follow the store: seconds, M, °C, 1/s, kcal/mol.

* :func:`payload`: a result's ``payload`` (``GET /results/{id}``):

  - mut_count: ``reactivity`` per valtype (``site[]``, ``base``, one value
    list per valtype, ``depth[]``), ``metrics`` (the result's
    ``mut_count_metrics``: ``{name, value, units, description}`` in the
    dictionary's order; a metric the tool did not report is absent) and ``qc``;
  - timecourse: ``temperature_c``, ``sites`` (each site's best fit, with
    ``kappa`` and ``fmod0`` beside ``kdeg_per_s``: :func:`model_params`),
    ``rounds`` (each round's status, note, metrics and per-site params),
    ``best_round`` and ``kdeg`` (:func:`kdeg_summary`);
  - tempgrad: ``series`` and ``sites`` as in the fixtures;
  - nmr_kinetic_fit: ``k_per_s``, ``k_err_per_s``, ``species`` (and the
    model, units and R²) and ``trace`` (:func:`nmr_trace`: the data the fit
    read and the fitted curve, or None).

* :func:`kdeg_summary` (S5): the global k_deg of a timecourse result, its
  95 % interval, sites, reduced χ² and the review checks with their
  threshold sources (D4).
* :func:`residuals` (S4): a time point × site grid of residuals in SDs.
* :func:`kdeg_context` (S5, D5): every k_deg in the experiment a person
  may choose as the group's reference. nerd never picks one.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from nerd import qc as nerd_qc
from nerd.steps import timecourse as tc

#: Rounds in fit order, with the names the review shows.
ROUND_NAMES = {"round1_free": "free", "round2_global": "global", "round2_global_profiled": "global_profiled",
               "round3_constrained": "constrained"}
ROUND_RANK = {"round1_free": 1, "round2_global": 2, "round2_global_profiled": 2, "round3_constrained": 3}
LN2 = math.log(2.0)
Z95 = 1.959963984540054


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _num(value: Any) -> Optional[float]:
    return float(value) if _finite(value) else None


def _json(text: Any) -> Any:
    try:
        return json.loads(text) if text else {}
    except (TypeError, ValueError):
        return {}


# ---------------------------------------------------------------------------
# QC rows and review thresholds
# ---------------------------------------------------------------------------

_LEVELS = {"pass": "ok", "warn": "warn", "fail": "fail", "not_configured": "none"}


def qc_block(conn, result_id: str, status: str) -> Dict[str, Any]:
    """``{status, checks: [{name, item, value, warn, fail, level, message}]}`` from result_qc."""
    checks = []
    for row in conn.execute(
            "SELECT check_name, item, status, observed_numeric, observed_text, warn, fail, message "
            "FROM temp.result_qc WHERE result_id = ? ORDER BY check_name, item", (result_id,)):
        checks.append({"name": row["check_name"], "item": row["item"],
                       "value": row["observed_numeric"] if row["observed_numeric"] is not None
                       else row["observed_text"],
                       "warn": row["warn"], "fail": row["fail"], "level": _LEVELS.get(row["status"], row["status"]),
                       "message": row["message"]})
    return {"status": status, "checks": checks}


def review_thresholds(settings: Any, workflow: str = "timecourse") -> Dict[str, Dict[str, Any]]:
    """Each review check's levels and where they came from (``experiment``, ``lab`` or ``default``)."""
    out: Dict[str, Dict[str, Any]] = {}
    for check in nerd_qc.REVIEW_CHECKS.get(workflow, ()):
        if settings is not None:
            levels, source, origin = settings.qc_levels(workflow, check)
        else:
            levels, source, origin = nerd_qc.default_levels(workflow, check), "default", "nerd"
        spec = nerd_qc.CHECKS[workflow][check]
        out[check] = {"warn": levels.get("warn"), "fail": levels.get("fail"), "source": source or None,
                      "origin": origin or None, "comparator": spec.comparator,
                      "placeholder": (workflow, check) in nerd_qc.PLACEHOLDERS and source == "default"}
    return out


def _judge(name: str, value: Optional[float], thresholds: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    entry = thresholds.get(name) or {}
    levels = {k: entry[k] for k in ("warn", "fail") if entry.get(k) is not None}
    if value is None:
        level = "none"
    else:
        (check,) = nerd_qc.evaluate("timecourse", [nerd_qc.observe(name, value)], {name: levels})
        level = "none" if check.status == "not_configured" else _LEVELS.get(check.status, check.status)
    return {"name": name, "value": value, "warn": entry.get("warn"), "fail": entry.get("fail"), "level": level,
            "source": entry.get("source"), "comparator": entry.get("comparator"),
            "placeholder": bool(entry.get("placeholder"))}


# ---------------------------------------------------------------------------
# Timecourse fits
# ---------------------------------------------------------------------------

def fits(conn, result_id: str) -> List[Dict[str, Any]]:
    """Every fit of a timecourse result: fit_index, round, site, valtype, model, is_best and its params."""
    rows: Dict[int, Dict[str, Any]] = {}
    for row in conn.execute(
            "SELECT f.fit_index, f.fit_kind, f.site, f.valtype, f.model, f.is_best, p.param_name, p.param_numeric, "
            "p.param_text FROM temp.timecourse_fits f LEFT JOIN temp.timecourse_params p ON p.result_id = f.result_id "
            "AND p.fit_index = f.fit_index WHERE f.result_id = ? ORDER BY f.fit_index", (result_id,)):
        fit = rows.setdefault(int(row["fit_index"]), {
            "fit_index": int(row["fit_index"]), "round": row["fit_kind"], "site": row["site"],
            "valtype": row["valtype"], "model": row["model"], "is_best": bool(row["is_best"]), "params": {}})
        if row["param_name"] is not None:
            fit["params"][row["param_name"]] = (row["param_numeric"] if row["param_numeric"] is not None
                                                else row["param_text"])
    return list(rows.values())


def _bases(conn, result_id: str) -> Dict[int, str]:
    found: Dict[int, str] = {}
    for fit in fits(conn, result_id):
        meta = _json(fit["params"].get("metadata")) if isinstance(fit["params"].get("metadata"), str) else {}
        if fit["site"] is not None and meta.get("base"):
            found[int(fit["site"])] = str(meta["base"])
    return found


def model_params(params: Mapping[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """``(kappa, kdeg, fmod0)`` of a fit's params for fmod(t) = 1 - exp(-kappa (1 - exp(-kdeg t))) + fmod0.

    The log-scale params win when present (the engine fits those); kappa
    falls back to kobs / kdeg. Each is None when the fit does not give it.
    """
    log_kappa, log_kdeg, log_fmod0 = (_num(params.get(k)) for k in ("log_kappa", "log_kdeg", "log_fmod0"))
    kdeg = math.exp(log_kdeg) if log_kdeg is not None else _num(params.get("kdeg"))
    kappa = math.exp(log_kappa) if log_kappa is not None else _num(params.get("kappa"))
    if kappa is None and _num(params.get("kobs")) is not None and kdeg:
        kappa = float(params["kobs"]) / kdeg
    fmod0 = math.exp(log_fmod0) if log_fmod0 is not None else _num(params.get("fmod0"))
    return kappa, kdeg, fmod0


def _site_row(fit: Mapping[str, Any], base: str) -> Dict[str, Any]:
    p = fit["params"]
    kappa, _, fmod0 = model_params(p)
    return {"site": fit["site"], "base": base, "valtype": fit["valtype"], "round": ROUND_NAMES.get(fit["round"],
                                                                                                 fit["round"]),
            "model": fit["model"], "kobs_per_s": _num(p.get("kobs")), "kobs_err_per_s": _num(p.get("kobs_err")),
            "log_kobs": _num(p.get("log_kobs")), "log_kobs_err": _num(p.get("log_kobs_err")),
            "kdeg_per_s": _num(p.get("kdeg")), "kappa": kappa, "fmod0": fmod0, "r2": _num(p.get("diag:r2")),
            "status": p.get("diag:status") or p.get("status")}


def best_sites(conn, result_id: str) -> Dict[Tuple[int, Optional[str]], Dict[str, Any]]:
    """(site, valtype) -> the site's best fit (the round marked is_best), as a :func:`_site_row`."""
    bases = _bases(conn, result_id)
    out = {}
    for fit in fits(conn, result_id):
        if fit["site"] is not None and fit["is_best"]:
            out[(int(fit["site"]), fit["valtype"])] = dict(_site_row(fit, bases.get(int(fit["site"]), "")),
                                                          params=fit["params"], round_id=fit["round"])
    return out


def _round_blocks(conn, result_id: str) -> List[Dict[str, Any]]:
    bases = _bases(conn, result_id)
    rounds: Dict[str, Dict[str, Any]] = {}
    for fit in fits(conn, result_id):
        block = rounds.setdefault(fit["round"], {"round": ROUND_NAMES.get(fit["round"], fit["round"]),
                                                 "round_id": fit["round"], "status": None, "note": None,
                                                 "metrics": {}, "kdeg_per_s": None, "log_kdeg_err": None,
                                                 "sites": []})
        p = fit["params"]
        if fit["site"] is None:
            block["status"] = p.get("status")
            block["note"] = p.get("note")
            block["metrics"] = {k[3:]: v for k, v in p.items() if k.startswith("qc:")}
            block["kdeg_per_s"] = _num(p.get("kdeg"))
            block["log_kdeg_err"] = _num(p.get("log_kdeg_err"))
        else:
            block["sites"].append(_site_row(fit, bases.get(int(fit["site"]), "")))
    return sorted(rounds.values(), key=lambda b: (ROUND_RANK.get(b["round_id"], 9), b["round_id"]))


def median_r2(conn, result_id: str) -> Optional[float]:
    values = [row["r2"] for row in best_sites(conn, result_id).values() if row["r2"] is not None]
    return statistics.median(values) if values else None


# ---------------------------------------------------------------------------
# k_deg (S5)
# ---------------------------------------------------------------------------

def _group_conditions(conn, group_id: str) -> Dict[str, Any]:
    row = conn.execute("SELECT rg_id, rg_label, temperature_c, probe_id, probe, buffer_id, buffer, "
                       "probe_concentration_m, construct_id, construct FROM temp.v_reaction_groups WHERE rg_id = ?",
                       (group_id,)).fetchone()
    return dict(row) if row is not None else {}


def _result_temperature(conn, header: Mapping[str, Any]) -> Optional[float]:
    settings = _json(header.get("settings_json"))
    meta = settings.get("global_metadata") or {}
    group = _group_conditions(conn, header["subject_id"])
    for value in (group.get("temperature_c"), meta.get("temperature_c")):
        if _finite(value):
            return float(value)
    for fit in fits(conn, header["result_id"]):
        if fit["site"] is None and _finite(_json(fit["params"].get("metadata") or "{}").get("temperature_c")):
            return float(_json(fit["params"]["metadata"])["temperature_c"])
    return None


def seed_use(conn, result_id: str) -> Optional[Dict[str, Any]]:
    """The result's ``kdeg_seed`` use (the reference it was seeded from), with the used result's step."""
    row = conn.execute("SELECT used_id, used_step, used_owner, used_version FROM temp.v_result_uses "
                       "WHERE result_id = ? AND role = 'kdeg_seed' AND used_kind = 'result'", (result_id,)).fetchone()
    return dict(row) if row is not None else None


def _seed_kdeg(conn, header: Mapping[str, Any], seed: Mapping[str, Any]) -> Optional[float]:
    """The reference k_deg (1/s) a seed gives at the result's temperature, as the fit was seeded."""
    settings = _json(header.get("settings_json"))
    for source in (settings.get("engine_options") or {}, settings.get("global_metadata") or {}):
        if _finite(source.get("initial_kdeg")):
            return float(source["initial_kdeg"])
        if _finite(source.get("initial_log_kdeg")):
            return math.exp(float(source["initial_log_kdeg"]))
    return None


def kdeg_summary(conn, header: Mapping[str, Any], thresholds: Mapping[str, Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """The global k_deg card of a timecourse result, or None when no global round completed.

    ``value_per_s``, ``se_per_s`` (first order: k × se(ln k)), ``half_life_s``,
    ``ci95`` (``[low, high]`` from ln k ± 1.96 se), ``ci95_rel`` (1.96 se of
    ln k), ``n_sites``, ``n_sites_total``, ``chi2_red``, ``round``,
    ``reference`` (the ``kdeg_seed`` the person chose, with ``ratio`` =
    k_deg / reference), ``nmr_ratio`` (that ratio when the reference is an
    NMR measurement), ``checks`` (each review check with its level and
    threshold source) and ``flags`` (the checks at warn or fail).
    """
    found = tc.group_kdeg(conn, header["result_id"])
    if found is None:
        return None
    kdeg = float(found["kdeg"])
    err = found.get("log_kdeg_err")
    n_sites = _num(found.get("n_sites"))
    n_total = _num(found.get("n_sites_total"))
    chi2 = _num(found.get("chi2_red"))
    out: Dict[str, Any] = {
        "round": ROUND_NAMES.get(found["round"], found["round"]), "value_per_s": kdeg,
        "log_kdeg": found["log_kdeg"], "log_kdeg_err": err,
        "se_per_s": kdeg * err if err is not None else None, "half_life_s": LN2 / kdeg if kdeg > 0 else None,
        "ci95": [kdeg * math.exp(-Z95 * err), kdeg * math.exp(Z95 * err)] if err is not None else None,
        "ci95_rel": Z95 * err if err is not None else None,
        "n_sites": int(n_sites) if n_sites is not None else None,
        "n_sites_total": int(n_total) if n_total is not None else None,
        "chi2_red": chi2, "reference": None, "nmr_ratio": None,
    }
    seed = seed_use(conn, header["result_id"])
    fold = None
    if seed is not None:
        reference = _seed_kdeg(conn, header, seed)
        ratio = kdeg / reference if reference else None
        nmr = seed["used_step"] == "nmr_kinetic_fit" or (
            seed["used_step"] == "tempgrad" and _tempgrad_source(conn, seed["used_id"]) == "nmr")
        out["reference"] = {"result_id": seed["used_id"], "step": seed["used_step"], "kdeg_per_s": reference,
                            "ratio": ratio, "nmr": nmr}
        if ratio:
            out["nmr_ratio"] = ratio if nmr else None
            fold = max(ratio, 1.0 / ratio)
    # which sites the shared kdeg was fitted to (the card's R² strip marks them); the fraction is shown, not judged
    out["sites_used"], out["sites_used_from"] = _global_sites(conn, header, found)
    out["checks"] = [
        _judge("kdeg_ci95_rel", out["ci95_rel"], thresholds),
        _judge("global_chi2_red", chi2, thresholds),
        _judge("kdeg_reference_fold", fold, thresholds),
    ]
    out["flags"] = [check["name"] for check in out["checks"] if check["level"] in ("warn", "fail")]
    return out


def _global_sites(conn, header: Mapping[str, Any], found: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """([{site, valtype}], "fit" | "settings" | None): the sites the global round fitted.

    A fit from nerd 0.3.12 on records them (``global_sites``). For an older
    one they are worked out as the engine chose them: round 1's sites with a
    fit, of the bases the settings name (``global_filters.bases``, else
    ``global_selection``), with round-1 R² at least ``r2_threshold``. That
    leaves out only the rare site dropped for mismatched time points.
    """
    recorded = found.get("global_sites")
    if recorded:
        return [{"site": int(s), "valtype": v} for s, v in recorded], "fit"
    settings = _json(header.get("settings_json")) if isinstance(header.get("settings_json"), str) else {}
    options = dict((settings or {}).get("engine_options") or {})
    filters = dict(options.get("global_filters") or {})
    mode = str(options.get("global_selection") or "").strip().lower()
    bases = {"ac_only": {"A", "C"}, "a_c": {"A", "C"}, "ac": {"A", "C"}, "acg_only": {"A", "C", "G"},
             "acg": {"A", "C", "G"}}.get(mode)
    if filters.get("bases"):
        bases = {str(b).upper() for b in filters["bases"]}
    r2_min = _num(filters.get("r2_threshold")) if "r2_threshold" in filters else None
    base_of = _bases(conn, header["result_id"])
    sites = []
    for fit in fits(conn, header["result_id"]):
        if fit["round"] != "round1_free" or fit["site"] is None:
            continue
        p = fit["params"]
        if _num(p.get("kobs")) is None:
            continue
        if bases and base_of.get(int(fit["site"]), "").upper().replace("T", "U") not in bases:
            continue
        r2 = _num(p.get("diag:r2"))
        if r2_min is not None and (r2 is None or r2 < r2_min):
            continue
        sites.append({"site": int(fit["site"]), "valtype": fit["valtype"]})
    if not sites:
        return [], None
    return sorted(sites, key=lambda s: (s["site"], s["valtype"] or "")), "settings"


def _tempgrad_source(conn, result_id: str) -> Optional[str]:
    row = conn.execute("SELECT series_source FROM temp.v_tempgrad_fits_all WHERE result_id = ? LIMIT 1",
                       (result_id,)).fetchone()
    return str(row[0]) if row is not None and row[0] is not None else None


# ---------------------------------------------------------------------------
# Payloads by step
# ---------------------------------------------------------------------------

def mut_count_payload(conn, header: Mapping[str, Any]) -> Dict[str, Any]:
    result_id = header["result_id"]
    values: Dict[str, Dict[int, Tuple[Optional[float], Optional[float]]]] = {}
    for row in conn.execute("SELECT valtype, site, fmod, read_depth FROM temp.mut_count_values "
                            "WHERE result_id = ? ORDER BY valtype, site", (result_id,)):
        values.setdefault(str(row["valtype"]), {})[int(row["site"])] = (row["fmod"], row["read_depth"])
    construct = conn.execute("SELECT construct_id FROM temp.v_samples WHERE sample_id = ?",
                             (header["subject_id"],)).fetchone()
    bases: Dict[int, str] = {}
    if construct is not None:
        bases = {int(r[0]): str(r[1]) for r in conn.execute(
            "SELECT site, base FROM temp.nucleotides WHERE construct_id = ?", (construct[0],))}
    sites = sorted({site for by_site in values.values() for site in by_site})
    reactivity: Dict[str, Any] = {"site": sites, "base": "".join(bases.get(site, "N") for site in sites)}
    depth_from = "modrate" if "modrate" in values else (next(iter(values)) if values else None)
    for valtype, by_site in values.items():
        reactivity[valtype] = [by_site.get(site, (None, None))[0] for site in sites]
    reactivity["depth"] = [values[depth_from].get(site, (None, None))[1] for site in sites] if depth_from else []
    from nerd.store.dictionary import MUT_COUNT_METRICS

    order = {name: index for index, name in enumerate(MUT_COUNT_METRICS)}
    metrics = sorted(
        ({"name": str(row["name"]), "value": row["value"], "units": row["units"],
          "description": MUT_COUNT_METRICS.get(str(row["name"]), (None, None))[1]}
         for row in conn.execute("SELECT name, value, units FROM temp.mut_count_metrics WHERE result_id = ?",
                                 (result_id,))),
        key=lambda m: (order.get(m["name"], len(order)), m["name"]))
    return {"reactivity": reactivity, "valtypes": sorted(values), "metrics": metrics,
            "histograms": mutation_histograms(conn, result_id),
            "qc": qc_block(conn, result_id, header["status"])}


def mutation_histograms(conn, result_id: str) -> Optional[Dict[str, List[Dict[str, float]]]]:
    """Mutations per read (``--per-read-histograms``): valtype -> ``[{mutations, fraction}]``, or None.

    Read from the run's ``per_read_histogram.txt`` (``.txtga`` for G→A,
    with ``--N7``) next to the sample's profile, or else from ShapeMapper's
    log; None when the run did not ask for them or its files are not on
    this computer.
    """
    from nerd.pipeline.plugins.mutcount import outputs

    try:
        row = conn.execute("SELECT output_dir FROM temp.mut_count_details WHERE result_id = ?", (result_id,)).fetchone()
    except Exception:
        return None
    if row is None or not row[0]:
        return None
    sample_dir = Path(str(row[0]))
    found: Dict[str, List[Tuple[int, float]]] = {}
    for valtype, name in (("modrate", "per_read_histogram.txt"), ("GAmodrate", "per_read_histogram.txtga")):
        path = sample_dir / name
        if not path.is_file():
            continue
        rows = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
            parts = line.split()
            try:
                rows.append((int(parts[0]), float(parts[1])))
            except (IndexError, ValueError):
                continue
        if rows:
            found[valtype] = rows
    if not found:
        log = outputs.find_shapemapper_log(sample_dir.parent.parent, sample_dir, sample_dir.name)
        if log is not None and log.is_file():
            found = outputs.extract_mutation_histograms(
                log.read_text(encoding="utf-8", errors="replace").splitlines())
    if not found:
        return None
    return {valtype: [{"mutations": b, "fraction": f} for b, f in rows] for valtype, rows in found.items()}


def timecourse_payload(conn, header: Mapping[str, Any], thresholds: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    result_id = header["result_id"]
    best = best_sites(conn, result_id)
    sites = [{k: v for k, v in row.items() if k not in ("params", "round_id")}
             for _, row in sorted(best.items(), key=lambda item: (str(item[0][1]), item[0][0]))]
    reached = [row["round_id"] for row in best.values()]
    best_round = ROUND_NAMES.get(max(reached, key=lambda r: ROUND_RANK.get(r, 0))) if reached else None
    return {"temperature_c": _result_temperature(conn, header), "sites": sites,
            "rounds": _round_blocks(conn, result_id), "best_round": best_round,
            "kdeg": kdeg_summary(conn, header, thresholds),
            "qc": qc_block(conn, result_id, header["status"])}


def tempgrad_payload(conn, header: Mapping[str, Any]) -> Dict[str, Any]:
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM temp.v_tempgrad_fits_all WHERE result_id = ? ORDER BY fit_index", (header["result_id"],))]
    first = rows[0] if rows else {}
    uses = [str(r[0]) for r in conn.execute(
        "SELECT role FROM temp.result_uses WHERE result_id = ? AND role LIKE 'point:%' ORDER BY role",
        (header["result_id"],))]
    sites = []
    for row in rows:
        entry = {"site": row["site"], "base": row["base"], "valtype": row["valtype"], "fit_kind": row["fit_kind"],
                 "target_label": row["target_label"], "r2": row["r2"]}
        if row["fit_kind"] == "two_state_melt":
            entry.update({"tm_c": row["tm_c"], "tm_err_c": row["tm_err_c"], "dh_kcal_per_mol": row["dh_kcal_per_mol"],
                          "dh_err_kcal_per_mol": row["dh_err_kcal_per_mol"]})
        else:
            entry.update({"activation_energy_kcal_per_mol": row["ea_kcal_per_mol"],
                          "activation_energy_err_kcal_per_mol": row["ea_err_kcal_per_mol"],
                          "ln_prefactor": row["intercept_ln_per_s"], "slope_k": row["slope_k"]})
        sites.append(entry)
    return {"series": {"construct": first.get("construct_id"), "source": first.get("series_source"),
                       "temperatures_c": uses},
            "sites": sites, "qc": qc_block(conn, header["result_id"], header["status"])}


#: Points a trace keeps; a longer trace is subsampled evenly (first and last kept).
TRACE_POINTS = 500
#: NMR fit plugin -> (the plugin's trace role, the signal column, the signal's units).
#: The columns are the ones the plugin reads (``time`` is seconds).
NMR_TRACES = {
    "lmfit_deg": ("decay_trace", "peak_integral", "a.u."),
    "ode_lsq_ntp_add": ("peak_trace", "peak", "fraction"),
}


def _nmr_params(conn, result_id: str) -> Dict[str, Any]:
    return {str(row[0]): (row[1] if row[1] is not None else row[2]) for row in conn.execute(
        "SELECT param_name, param_numeric, param_text FROM temp.nmr_params WHERE result_id = ? AND fit_index = "
        "(SELECT MIN(fit_index) FROM temp.nmr_params WHERE result_id = ?)", (result_id, result_id))}


def _load_nmr_trace(plugin: str, path: Path):
    """The trace as the plugin reads it (pandas; checks the plugin's columns)."""
    if plugin == "lmfit_deg":
        from nerd.pipeline.plugins.nmr_fit_kinetics.lmfit_deg import _load_trace

        return _load_trace(str(path))
    from nerd.pipeline.plugins.nmr_fit_kinetics.ode_lsq_ntp_add import _load_trace

    return _load_trace(str(path), name="NTP reporter")


def _nmr_fitted(plugin: str, times: Sequence[float], params: Mapping[str, Any],
                reaction: Mapping[str, Any]) -> Optional[List[Optional[float]]]:
    """The fitted model at ``times``, or None when the params do not give it.

    lmfit_deg: ``amplitude · exp(-t / tau)`` (lmfit's ExponentialModel).
    ode_lsq_ntp_add: the unreacted fraction U(t) / [NTP]0 of the plugin's ODE
    (dU/dt = -k_add U S, dS/dt = -k_add U S - k_deg S, U0 = [NTP]0 =
    substrate_concentration_m, S0 = probe_concentration_m).
    """
    if plugin == "lmfit_deg":
        amplitude, tau = _num(params.get("amplitude")), _num(params.get("tau"))
        if tau is None and _num(params.get("k_value")):
            tau = 1.0 / float(params["k_value"])
        if amplitude is None or not tau:
            return None
        return [_num(amplitude * math.exp(-t / tau)) for t in times]
    k_add, k_deg = _num(params.get("k_value")), _num(params.get("k_deg"))
    u0, s0 = _num(reaction.get("substrate_concentration_m")), _num(reaction.get("probe_concentration_m"))
    if k_add is None or k_deg is None or not u0 or s0 is None or not times:
        return None
    from scipy.integrate import solve_ivp

    def system(_t, y):
        u, s, _m = y
        return [-k_add * u * s, -k_add * u * s - k_deg * s, k_add * u * s]

    order = sorted(set(float(t) for t in times))
    if order[0] < 0:
        return None
    solved = solve_ivp(system, [0.0, max(order[-1], 0.0)], [u0, s0, 0.0], t_eval=order, rtol=1e-8, atol=1e-12)
    if not solved.success:
        return None
    at = dict(zip(order, solved.y[0]))
    return [_num(at[float(t)] / u0) for t in times]


def nmr_trace(conn, header: Mapping[str, Any], fit: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The reaction's trace the fit read, ``{t_s, values, species, fitted, units}``, or None.

    The trace is the file of the plugin's role (``decay_trace`` for
    lmfit_deg, ``peak_trace`` for ode_lsq_ntp_add, through the result's
    ``trace_roles``) in ``nmr_trace_files``, read as the plugin reads it.
    ``fitted`` is the model at ``t_s`` from the stored params (None when they
    do not give it). At most :data:`TRACE_POINTS` points. None when the file
    cannot be read here (not synced, moved, another plugin).
    """
    try:
        return _nmr_trace(conn, header, fit)
    except Exception:  # noqa: BLE001 - a trace that cannot be read here is simply not shown
        return None


def _nmr_trace(conn, header: Mapping[str, Any], fit: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    from nerd.inputs.paths import resolve_input_path

    settings = _json(header.get("settings_json"))
    plugin = str(settings.get("plugin") or fit.get("plugin") or "")
    if plugin not in NMR_TRACES or getattr(conn, "project_root", None) is None:
        return None
    role, column, units = NMR_TRACES[plugin]
    stored_role = (settings.get("trace_roles") or {}).get(role, role)
    trace = conn.execute("SELECT path, species FROM temp.nmr_trace_files WHERE nmr_reaction_id = ? AND role = ?",
                         (header["subject_id"], stored_role)).fetchone()
    if trace is None:
        return None
    path = resolve_input_path(conn.project_root, str(trace["path"]))
    if not path.is_file():
        return None
    frame = _load_nmr_trace(plugin, path)
    times = [float(t) for t in frame["time"]]
    values = [_num(float(v)) for v in frame[column]]
    if len(times) > TRACE_POINTS:
        step = (len(times) - 1) / (TRACE_POINTS - 1)
        keep = sorted({int(round(i * step)) for i in range(TRACE_POINTS)})
        times, values = [times[i] for i in keep], [values[i] for i in keep]
    reaction = conn.execute("SELECT * FROM temp.nmr_reactions WHERE id = ?", (header["subject_id"],)).fetchone()
    try:
        fitted = _nmr_fitted(plugin, times, _nmr_params(conn, header["result_id"]),
                             dict(reaction) if reaction is not None else {})
    except Exception:  # noqa: BLE001 - the trace is still worth showing without its curve
        fitted = None
    return {"t_s": times, "values": values, "species": trace["species"] or fit.get("species") or None,
            "fitted": fitted, "units": units}


def nmr_payload(conn, header: Mapping[str, Any]) -> Dict[str, Any]:
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM temp.v_nmr_rates_all WHERE result_id = ? ORDER BY fit_index", (header["result_id"],))]
    first = rows[0] if rows else {}
    return {"k_per_s": first.get("k_value"), "k_err_per_s": first.get("k_error"), "k_units": first.get("k_units"),
            "species": first.get("species"), "model": first.get("model"), "plugin": first.get("plugin"),
            "r2": first.get("r2"), "reaction_type": first.get("reaction_type"),
            "temperature_c": first.get("temperature_c"),
            "fits": [{k: row.get(k) for k in ("fit_index", "plugin", "model", "species", "k_value", "k_error",
                                                 "k_units", "r2", "fit_status")} for row in rows],
            "trace": nmr_trace(conn, header, first) if rows else None,
            "qc": qc_block(conn, header["result_id"], header["status"])}


def payload(conn, header: Mapping[str, Any], thresholds: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    step = header["step"]
    if step == "mut_count":
        return mut_count_payload(conn, header)
    if step == "timecourse":
        return timecourse_payload(conn, header, thresholds)
    if step == "tempgrad":
        return tempgrad_payload(conn, header)
    if step == "nmr_kinetic_fit":
        return nmr_payload(conn, header)
    return {}


def changes(conn, header: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A refit's ``changes``: what it dropped, median R² before and after, sites whose k_obs moved > 1.5×.

    Computed at read time from ``settings.notes.refit_of`` (the version the
    refit started from); None for a result that is not a refit.
    """
    notes = (_json(header.get("settings_json")).get("notes") or {})
    base = notes.get("refit_of")
    if not base:
        return None
    before = best_sites(conn, base)
    after = best_sites(conn, header["result_id"])
    moved = []
    for key, row in after.items():
        old = before.get(key)
        if old is None or not (old["kobs_per_s"] and row["kobs_per_s"]) or old["kobs_per_s"] <= 0 \
                or row["kobs_per_s"] <= 0:
            continue
        fold = row["kobs_per_s"] / old["kobs_per_s"]
        if fold > 1.5 or fold < 1 / 1.5:
            moved.append({"site": key[0], "valtype": key[1], "kobs_before_per_s": old["kobs_per_s"],
                          "kobs_after_per_s": row["kobs_per_s"], "fold": fold})
    return {"refit_of": base, "dropped": list(notes.get("drops") or []), "kdeg_seed": notes.get("kdeg_seed"),
            "median_r2_before": median_r2(conn, base), "median_r2_after": median_r2(conn, header["result_id"]),
            "n_sites_moved": len(moved), "moved": sorted(moved, key=lambda m: (str(m["valtype"]), m["site"]))}


# ---------------------------------------------------------------------------
# Residuals (S4)
# ---------------------------------------------------------------------------

def _model(t: float, params: Mapping[str, Any]) -> Optional[float]:
    """fmod(t) = 1 - exp(-kappa (1 - exp(-kdeg t))) + fmod0 from a fit's params, or None."""
    kappa, kdeg, fmod0 = model_params(params)
    if kappa is None or kdeg is None or fmod0 is None:
        return None
    return 1.0 - math.exp(-kappa * (1.0 - math.exp(-kdeg * float(t)))) + fmod0


def residuals(conn, header: Mapping[str, Any], threshold: Mapping[str, Any],
              valtype: Optional[str] = None) -> Dict[str, Any]:
    """The time point × site grid of a timecourse result (see the module docstring).

    Rows are the group's samples by time (untreated at t = 0); a sample the
    fit left out (``excluded``) has a row of nulls. Each cell is the residual
    (observed - fitted) in SDs: the pooled residual SD of the group's best
    fits, sqrt(sum r² / (N - parameters)). A point is suggested when its
    absolute residual exceeds ``threshold['warn']`` and the fit used it.
    """
    result_id = header["result_id"]
    settings = _json(header.get("settings_json"))
    valtypes = list(settings.get("valtypes") or ["modrate"])
    chosen = valtype or valtypes[0]
    group_id = header["subject_id"]
    counts = {str(r["used_subject_id"]): str(r["used_id"]) for r in conn.execute(
        "SELECT used_id, used_subject_id FROM temp.v_result_uses WHERE result_id = ? AND role = 'counts'",
        (result_id,))}
    excluded = {str(r[0]) for r in conn.execute(
        "SELECT used_id FROM temp.result_uses WHERE result_id = ? AND role = 'excluded'", (result_id,))}
    members = [dict(r) for r in conn.execute(
        "SELECT s.id AS sample_id, s.sample_name, s.reaction_time_s, s.treated FROM temp.reaction_group_members m "
        "JOIN temp.samples s ON s.id = m.sample_id WHERE m.group_id = ?", (group_id,))]
    for row in members:
        row["time_s"] = float(row["reaction_time_s"]) if int(row["treated"]) else 0.0
        row["excluded"] = row["sample_id"] in excluded
    members.sort(key=lambda r: (r["time_s"], str(r["sample_name"]), r["sample_id"]))
    outliers = set()
    for raw in settings.get("outliers") or []:
        try:
            _, sample_ref, site, _, kind = tc._parse_outlier(raw)
        except Exception:  # noqa: BLE001 - a malformed spec cannot match a cell
            continue
        sample_id = next((m["sample_id"] for m in members if sample_ref in (m["sample_id"], m["sample_name"])), None)
        if sample_id:
            outliers.add((sample_id, site, kind))

    best = {site: row for (site, vt), row in best_sites(conn, result_id).items() if vt == chosen}
    sites = sorted(best)
    observed: List[List[Optional[float]]] = []
    fitted: List[List[Optional[float]]] = []
    raw: List[List[Optional[float]]] = []
    for member in members:
        obs_row, fit_row, res_row = [], [], []
        values: Dict[int, float] = {}
        count_id = counts.get(member["sample_id"])
        if count_id and not member["excluded"]:
            values = {int(r[0]): float(r[1]) for r in conn.execute(
                "SELECT site, fmod FROM temp.mut_count_values WHERE result_id = ? AND valtype = ? "
                "AND fmod IS NOT NULL AND outlier = 0", (count_id, chosen))}
        for site in sites:
            value = values.get(site)
            model = _model(member["time_s"], best[site]["params"]) if value is not None else None
            obs_row.append(value)
            fit_row.append(model)
            left_out = (member["sample_id"], site, chosen) in outliers
            res_row.append(value - model if value is not None and model is not None and not left_out else None)
        observed.append(obs_row)
        fitted.append(fit_row)
        raw.append(res_row)
    used = [r for row in raw for r in row if r is not None]
    n_params = sum(3 if best[site]["round_id"] == "round1_free" else 2 for site in sites)
    dof = len(used) - n_params
    sd = math.sqrt(sum(r * r for r in used) / dof) if dof > 0 and used else None
    cells = [[(r / sd) if (r is not None and sd) else None for r in row] for row in raw]
    limit = threshold.get("warn")
    suggested = []
    if limit is not None and sd:
        for member, row in zip(members, cells):
            for site, z in zip(sites, row):
                if z is not None and abs(z) > float(limit):
                    suggested.append({"sample_id": member["sample_id"], "sample_name": member["sample_name"],
                                      "site": site, "base": best[site]["base"], "valtype": chosen, "resid_sd": z})
    return {
        "result_id": result_id, "group_id": group_id, "valtype": chosen, "valtypes": valtypes,
        "times": [m["time_s"] for m in members],
        "samples": [{k: m[k] for k in ("sample_id", "sample_name", "time_s", "treated", "excluded")} for m in members],
        "sites": [{"site": site, "base": best[site]["base"], "round": best[site]["round"]} for site in sites],
        "cells": cells, "observed": observed, "fitted": fitted, "residual_sd": sd,
        "left_out": [{"sample_id": s, "site": site, "valtype": v} for s, site, v in sorted(outliers)],
        "threshold": dict(threshold), "suggested": suggested,
    }


# ---------------------------------------------------------------------------
# k_deg candidates (S5, D5)
# ---------------------------------------------------------------------------

def saved_candidates(conn, group: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """k_deg references from results saved to the lab (A6), which will also count as candidates.

    The lab store does not exist yet, so there are none. Other experiments'
    personal results files are never read: experiments are compared only
    through saved results.
    """
    return []


def _match(group: Mapping[str, Any], probe_id: Any, buffer_id: Any, conc: Any, temperature: Any) -> Dict[str, Any]:
    return {
        "same_probe": bool(probe_id) and probe_id == group.get("probe_id"),
        "same_buffer": bool(buffer_id) and buffer_id == group.get("buffer_id"),
        "probe_concentration_diff_m": abs(float(conc) - float(group["probe_concentration_m"]))
        if _finite(conc) and _finite(group.get("probe_concentration_m")) else None,
        "temperature_diff_c": abs(float(temperature) - float(group["temperature_c"]))
        if _finite(temperature) and _finite(group.get("temperature_c")) else None,
    }


def _rank(candidate: Mapping[str, Any]) -> Tuple:
    m = candidate["match"]
    return (not (m["same_probe"] and m["same_buffer"]), not m["same_probe"], not m["same_buffer"],
            m["temperature_diff_c"] if m["temperature_diff_c"] is not None else 1e9,
            m["probe_concentration_diff_m"] if m["probe_concentration_diff_m"] is not None else 1e9,
            candidate["kind"], candidate["seed"])


def kdeg_context(conn, header: Mapping[str, Any], thresholds: Mapping[str, Mapping[str, Any]],
                 chosen_rows: Mapping[Tuple[str, str], Mapping[str, Any]]) -> Dict[str, Any]:
    """Every k_deg a person may choose as this group's reference, and the k_deg of every time group.

    ``chosen_rows``: (step, subject_id) -> the result the default selection
    reads for that subject (everyone's most recent usable result).
    Candidates are (a) the global k_deg of the other time groups' timecourse
    results and (b) NMR degradation rates: each nmr_kinetic_fit result of a
    ``deg`` reaction, and each tempgrad Arrhenius fit of NMR rates (k at this
    group's temperature). Each says how it matches the group (same probe and
    buffer, distance in probe concentration and temperature) and its
    ``seed``, the value of ``kdeg_seed`` that chooses it; they are sorted by
    match. nerd never picks one.
    """
    result_id = header["result_id"]
    group = _group_conditions(conn, header["subject_id"])
    if not _finite(group.get("temperature_c")):
        temperature = _result_temperature(conn, header)
        if temperature is not None:
            group["temperature_c"] = temperature
    own = kdeg_summary(conn, header, thresholds)
    own_k = own["value_per_s"] if own else None
    seed = seed_use(conn, result_id)
    free = []
    for fit in fits(conn, result_id):
        if fit["round"] == "round1_free" and fit["site"] is not None and _finite(fit["params"].get("kdeg")):
            free.append({"site": fit["site"], "valtype": fit["valtype"], "kdeg_per_s": float(fit["params"]["kdeg"]),
                         "r2": _num(fit["params"].get("diag:r2"))})

    groups: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    for row in conn.execute("SELECT rg_id, rg_label, temperature_c, probe_id, probe, buffer_id, buffer, "
                            "probe_concentration_m FROM temp.v_reaction_groups WHERE varies = 'time' "
                            "ORDER BY temperature_c, rg_label"):
        chosen = chosen_rows.get(("timecourse", row["rg_id"]))
        if chosen is None:
            continue
        found = tc.group_kdeg(conn, chosen["result_id"])
        if found is None:
            continue
        err = found.get("log_kdeg_err")
        entry = {"group_id": row["rg_id"], "label": row["rg_label"], "temperature_c": row["temperature_c"],
                 "kdeg_per_s": found["kdeg"], "se": found["kdeg"] * err if err is not None else None,
                 "result_id": chosen["result_id"], "owner": chosen["owner"], "version": chosen["version"],
                 "this_group": row["rg_id"] == header["subject_id"]}
        groups.append(entry)
        if row["rg_id"] == header["subject_id"]:
            continue
        candidates.append({
            "kind": "timecourse", "seed": chosen["result_id"], "result_id": chosen["result_id"],
            "label": "%s global k_deg" % row["rg_label"], "kdeg_per_s": found["kdeg"], "se_per_s": entry["se"],
            "temperature_c": row["temperature_c"], "probe": row["probe"], "probe_id": row["probe_id"],
            "buffer": row["buffer"], "buffer_id": row["buffer_id"],
            "probe_concentration_m": row["probe_concentration_m"], "owner": chosen["owner"],
            "version": chosen["version"],
            "match": _match(group, row["probe_id"], row["buffer_id"], row["probe_concentration_m"],
                            row["temperature_c"])})

    nmr_points = []
    for row in conn.execute("SELECT * FROM temp.v_nmr_rates WHERE reaction_type = 'deg' AND k_value > 0 "
                            "ORDER BY temperature_c, nmr_label"):
        point = {"temperature_c": row["temperature_c"], "k_per_s": row["k_value"], "se": row["k_error"],
                 "result_id": row["result_id"], "nmr_reaction_id": row["nmr_reaction_id"],
                 "label": row["nmr_label"]}
        nmr_points.append(point)
        candidates.append({
            "kind": "nmr", "seed": row["result_id"], "result_id": row["result_id"],
            "label": "NMR %s" % row["nmr_label"], "kdeg_per_s": row["k_value"], "se_per_s": row["k_error"],
            "temperature_c": row["temperature_c"], "probe": row["probe"], "probe_id": row["probe_id"],
            "buffer": row["buffer"], "buffer_id": row["buffer_id"],
            "probe_concentration_m": row["probe_concentration_m"], "owner": row["owner"], "version": row["version"],
            "match": _match(group, row["probe_id"], row["buffer_id"], row["probe_concentration_m"],
                            row["temperature_c"])})

    nmr_fit = None
    if _finite(group.get("temperature_c")):
        temp_k = float(group["temperature_c"]) + 273.15
        for row in conn.execute("SELECT * FROM temp.v_tempgrad_fits WHERE fit_kind = 'arrhenius' "
                                "AND series_source = 'nmr' ORDER BY created_at DESC"):
            slope, intercept = _num(row["slope_k"]), _num(row["intercept_ln_per_s"])
            if slope is None or intercept is None:
                continue
            k_here = math.exp(slope / temp_k + intercept)
            reactions = [dict(r) for r in conn.execute(
                "SELECT DISTINCT n.probe_id, n.buffer_id, n.probe_concentration_m FROM temp.v_result_uses u "
                "JOIN temp.nmr_reactions n ON n.id = u.used_subject_id WHERE u.result_id = ?", (row["result_id"],))]
            probe_ids = {r["probe_id"] for r in reactions}
            buffer_ids = {r["buffer_id"] for r in reactions}
            concs = [r["probe_concentration_m"] for r in reactions if _finite(r["probe_concentration_m"])]
            fit = {"result_id": row["result_id"], "target_label": row["target_label"],
                   "ea_kcal_per_mol": row["ea_kcal_per_mol"], "ln_a": intercept, "slope_k": slope}
            nmr_fit = nmr_fit or fit
            candidates.append({
                "kind": "nmr_arrhenius", "seed": "%s:%s" % (row["result_id"], row["target_label"]),
                "result_id": row["result_id"], "label": "NMR Arrhenius %s" % row["target_label"],
                "kdeg_per_s": k_here, "se_per_s": None, "temperature_c": group["temperature_c"],
                "probe": None, "probe_id": next(iter(probe_ids)) if len(probe_ids) == 1 else None,
                "buffer": None, "buffer_id": next(iter(buffer_ids)) if len(buffer_ids) == 1 else None,
                "probe_concentration_m": statistics.median(concs) if concs else None, "owner": row["owner"],
                "version": row["version"], "ea_kcal_per_mol": row["ea_kcal_per_mol"],
                "match": _match(group, next(iter(probe_ids)) if len(probe_ids) == 1 else None,
                                next(iter(buffer_ids)) if len(buffer_ids) == 1 else None,
                                statistics.median(concs) if concs else None, group["temperature_c"])})

    candidates.extend(saved_candidates(conn, group))
    for candidate in candidates:
        candidate["ratio"] = own_k / candidate["kdeg_per_s"] if own_k and candidate["kdeg_per_s"] else None
        candidate["chosen"] = seed is not None and seed["used_id"] == candidate["result_id"]
    candidates.sort(key=_rank)
    return {
        "result_id": result_id, "group_id": header["subject_id"], "temperature_c": group.get("temperature_c"),
        "probe_id": group.get("probe_id"), "buffer_id": group.get("buffer_id"),
        "probe_concentration_m": group.get("probe_concentration_m"),
        "kdeg": own, "free_round_kdeg": free, "groups": groups, "nmr": nmr_points, "nmr_fit": nmr_fit,
        "candidates": candidates, "chosen": seed["used_id"] if seed else None,
    }


__all__ = [
    "payload", "mut_count_payload", "timecourse_payload", "tempgrad_payload", "nmr_payload", "kdeg_summary",
    "residuals", "kdeg_context", "saved_candidates", "changes", "review_thresholds", "qc_block", "fits",
    "best_sites", "median_r2", "seed_use", "model_params", "nmr_trace",
]
