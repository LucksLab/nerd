"""The timecourse step: one result per time-axis reaction group.

* :func:`select_timecourse` picks, for every member sample of a group, the
  mut_count result it fits: by default the most recent completed one from
  anyone (across every results file), or the one named in ``results``.
  Samples named in ``exclude`` are left out and recorded as uses with role
  ``excluded``, which replaces 0.2's ``drop``.
* :func:`run_timecourse` runs the timecourse engine on the group.
* :func:`record_timecourse` writes the engine's rounds as
  ``timecourse_fits`` and ``timecourse_params``, as 0.2 wrote
  ``probe_tc_fit_runs``, and stores the round choice in
  ``timecourse_fits.is_best``.

**Round choice.** For each site and valtype, among the per-site fits with a
finite ``kobs``, the best is the most advanced round (constrained > global
or global_profiled > free); a tie goes to the later fit. This is 0.2's rule
within one result; across results the default is the most recent result.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from nerd.errors import ConfigError, SelectionError
from nerd.pipeline.plugins.timecourse import (
    NucleotideSeries, TimecourseRequest, TimecourseResult, available_timecourse_engines,
    load_timecourse_engine,
)
from nerd.pipeline.plugins.timecourse import qc as tc_qc
from nerd.pipeline.plugins.timecourse.baseline import ROUND_CONSTRAINED, ROUND_FREE, ROUND_GLOBAL
from nerd.specs import model_errors
from nerd.specs.base import NoOptions, suggest
from nerd.steps.common import (
    Recorded, Unit, choose_result, entries_from_mapping, group_samples, insert_params, mark_existing,
    members_by_ref, normalize_overrides, nucleotides, record, resolve_groups, threshold_param,
)
from nerd.steps.stores import Workspace
from nerd.store import results as R

STEP = "timecourse"
QC_WORKFLOW = "timecourse"
DEFAULT_ENGINE = "python_baseline"
DEFAULT_ROUNDS: Tuple[str, ...] = (ROUND_FREE, ROUND_GLOBAL, ROUND_CONSTRAINED)
PARAM_DOMAIN = "timecourse"


@dataclass
class TimecourseInput:
    """What the engine gets for one reaction group."""

    group_id: str
    label: str
    series: List[NucleotideSeries]
    global_metadata: Dict[str, Any]
    options: Dict[str, Any]
    rounds: Tuple[str, ...]
    engine: str
    min_points_skipped: int = 0
    counts: Dict[str, str] = field(default_factory=dict)  # sample ID -> mut_count result ID


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def _engine_options(engine: str, options: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    engines = available_timecourse_engines()
    cls = engines.get(engine)
    if cls is None:
        raise ConfigError("Unknown timecourse engine %r.%s" % (engine, suggest(engine, engines)),
                          hint="Available: %s." % ", ".join(sorted(engines)))
    if not getattr(cls, "available", True):
        raise ConfigError("Timecourse engine %r is not implemented yet." % engine,
                          hint="Use %s." % DEFAULT_ENGINE)
    options = {key: value for key, value in dict(options or {}).items() if value is not None}
    problems = model_errors(getattr(cls, "OPTIONS", NoOptions), options, "timecourse.engine_options")
    if problems:
        raise ConfigError(problems[0], hint="See 'nerd describe --engine %s'." % engine)
    if options.get("initialize_kdeg_arrhenius") not in (None, ""):
        # 0.2 looked an Arrhenius fit up by its target label; results have no such label.
        raise ConfigError("engine_options.initialize_kdeg_arrhenius is not supported by the timecourse step yet.",
                          hint="Set initial_kdeg or initial_log_kdeg instead.")
    return options


def _parse_outlier(raw: str) -> Tuple[Optional[str], str, int, str, str]:
    """``[GROUP:]SAMPLE:SITE_BASE:VALTYPE`` -> (group, sample, site, base, valtype)."""
    text = str(raw).strip()
    parts = text.split(":")
    if len(parts) not in (3, 4) or "_" not in parts[-2]:
        raise ConfigError("Outlier %r is not SAMPLE:SITE_BASE:VALTYPE." % text,
                          hint="For example sample_t3:42_A:modrate, or prefix a reaction group: grp:sample:42_A:modrate.")
    group = parts[0].strip() if len(parts) == 4 else None
    sample, site_base, valtype = (part.strip() for part in parts[-3:])
    site_text, base = site_base.split("_", 1)
    try:
        site = int(site_text)
    except ValueError:
        raise ConfigError("Outlier %r has site %r, which is not a whole number." % (text, site_text),
                          hint="Write the site as a number, such as 42_A.") from None
    if not sample or not base.strip() or not valtype:
        raise ConfigError("Outlier %r leaves a part empty." % text, hint="Write SAMPLE:SITE_BASE:VALTYPE.")
    return group, sample, site, base.strip().upper(), valtype


# ---------------------------------------------------------------------------
# Select
# ---------------------------------------------------------------------------

def _unique(values: Iterable[Any]) -> Optional[Any]:
    found = {value for value in values if value is not None}
    return next(iter(found)) if len(found) == 1 else None


def select_timecourse(
    ws: Workspace,
    *,
    reaction_groups: Iterable[str],
    results: Optional[Mapping[str, str]] = None,
    exclude: Iterable[str] = (),
    owner: Optional[str] = None,
    engine: str = DEFAULT_ENGINE,
    engine_options: Optional[Mapping[str, Any]] = None,
    rounds: Optional[Sequence[str]] = None,
    valtypes: Sequence[str] = ("modrate",),
    min_points: int = 3,
    sites: Optional[Iterable[int]] = None,
    outliers: Iterable[str] = (),
    global_metadata: Optional[Mapping[str, Any]] = None,
    notes: Optional[Mapping[str, Any]] = None,
) -> List[Unit]:
    """One unit per time-axis reaction group.

    ``results`` maps a sample (name or ID) to the mut_count result ID it
    uses instead of the most recent one; ``owner`` limits the default to
    one person's results. ``exclude`` names samples to leave out. Every
    sample named in ``results``, ``exclude`` or ``outliers`` must be a
    member of a chosen group. ``notes`` go into the settings under
    ``notes``, which the settings hash leaves out (D3).
    """
    engine = str(engine or DEFAULT_ENGINE).strip().lower()
    options = _engine_options(engine, engine_options)
    round_list = tuple(str(r) for r in (rounds or DEFAULT_ROUNDS) if str(r).strip())
    valtype_list = list(dict.fromkeys(str(v) for v in valtypes if str(v).strip()))
    if not valtype_list:
        raise ConfigError("timecourse needs at least one valtype.", hint="Use modrate.")
    if int(min_points) < 1:
        raise ConfigError("min_points must be at least 1.", hint="The default is 3.")
    site_filter = sorted({int(s) for s in sites}) if sites else None
    groups = resolve_groups(ws.inputs, reaction_groups, varies="time")
    if not groups:
        raise SelectionError("timecourse selected no reaction groups.", hint="Name time-axis reaction groups.")

    members_of = {str(g["id"]): group_samples(ws.inputs, str(g["id"])) for g in groups}
    everyone = [row for rows in members_of.values() for row in rows]
    where = "the chosen reaction groups"
    excluded = members_by_ref(everyone, exclude, what="exclude", where=where)
    overrides = {}
    for ref, result_id in normalize_overrides(results).items():
        sample_id = next(iter(members_by_ref(everyone, [ref], what="results", where=where)))
        if sample_id in excluded:
            raise SelectionError("Sample %s is both excluded and given a result." % ref,
                                 hint="Remove it from exclude or from results.")
        overrides[sample_id] = result_id
    parsed_outliers = [(_parse_outlier(raw), str(raw).strip()) for raw in outliers]
    outlier_sample: Dict[str, str] = {}
    for (group_ref, sample_ref, _, _, _), raw in parsed_outliers:
        outlier_sample[raw] = next(iter(members_by_ref(everyone, [sample_ref], what="Outlier %s" % raw,
                                                       where=where)))
        if group_ref is not None:
            resolve_groups(ws.inputs, [group_ref])

    units = []
    for group in groups:
        group_id = str(group["id"])
        label = str(group["label"])
        members = members_of[group_id]
        if not members:
            raise SelectionError("Reaction group %s has no samples." % label, hint="Add samples to it first.")
        kept = [row for row in members if str(row["id"]) not in excluded]
        if not kept:
            raise SelectionError("Every sample of reaction group %s is excluded." % label,
                                 hint="Keep at least one sample.")
        member_ids = {str(row["id"]) for row in members}
        # Only this group's outliers are its settings, so flagging a value in
        # another group does not version this one.
        group_outliers = sorted(
            raw for (group_ref, _, _, _, _), raw in parsed_outliers
            if (group_ref is None or group_ref in (group_id, label)) and outlier_sample[raw] in member_ids
        )
        settings = {
            "engine": engine,
            "engine_options": options,
            "rounds": list(round_list),
            "valtypes": valtype_list,
            "min_points": int(min_points),
            "sites": site_filter,
            "outliers": group_outliers,
            "global_metadata": dict(global_metadata or {}),
        }
        if notes:
            settings["notes"] = dict(notes)
        flagged = [(parsed[2], parsed[3], parsed[4], raw, outlier_sample[raw])
                   for parsed, raw in parsed_outliers if raw in group_outliers]
        unit = _group_unit(ws, group, kept, [row for row in members if str(row["id"]) in excluded],
                           settings, overrides, owner, flagged)
        units.append(mark_existing(ws, unit))
    return units


def _group_unit(ws: Workspace, group, kept, excluded_rows, settings, overrides, owner,
                outlier_specs) -> Unit:
    """``outlier_specs`` are (site, base, valtype, spec text, sample ID) of this group."""
    group_id, label = str(group["id"]), str(group["label"])
    constructs = {str(row["construct_id"]) for row in kept}
    if len(constructs) != 1:
        raise SelectionError("Reaction group %s mixes constructs %s." % (label, ", ".join(sorted(constructs))),
                             hint="A timecourse fits one construct; exclude the other samples.")
    construct_id = constructs.pop()
    bases = {nt["site"]: nt["base"].upper() for nt in nucleotides(ws.inputs, construct_id)}

    counts: Dict[str, str] = {}
    uses: List[R.Use] = []
    series_map: Dict[Tuple[int, str], Dict[str, Any]] = {}
    outlier_hits: Dict[str, int] = {}
    valtypes = settings["valtypes"]
    site_filter = set(settings["sites"] or [])
    for row in kept:
        sample_id, name = str(row["id"]), str(row["sample_name"])
        found = choose_result(
            ws, "mut_count", "sample", sample_id, label="Sample %s" % name,
            override=overrides.get(sample_id), owner=owner,
            hint="Run mut_count for it, choose a result for it, or exclude it.")
        counts[sample_id] = found.id
        uses.append(R.Use("result", found.id, "counts"))
        flagged = {(site, base, valtype, raw) for site, base, valtype, raw, owner_id in outlier_specs
                   if owner_id == sample_id}
        time_s = float(row["reaction_time_s"]) if int(row["treated"]) else 0.0
        placeholders = ",".join("?" for _ in valtypes)
        values = found.conn.execute(
            "SELECT valtype, site, fmod FROM mut_count_values WHERE result_id = ? AND fmod IS NOT NULL "
            "AND outlier = 0 AND valtype IN (%s) ORDER BY valtype, site" % placeholders,
            [found.id] + list(valtypes),
        ).fetchall()
        for valtype, site, fmod in values:
            site = int(site)
            if site_filter and site not in site_filter:
                continue
            base = bases.get(site, "")
            hit = next((raw for s, b, v, raw in flagged if s == site and b == base and v == valtype), None)
            if hit is not None:
                outlier_hits[hit] = outlier_hits.get(hit, 0) + 1
                continue
            entry = series_map.setdefault((site, valtype), {
                "points": [], "metadata": {"site": site, "base": base, "valtype": valtype, "counts": set()}})
            entry["points"].append((time_s, float(fmod)))
            entry["metadata"]["counts"].add(found.id)
    uses.extend(R.Use("sample", str(row["id"]), "excluded") for row in excluded_rows)
    for raw in settings["outliers"]:
        if raw not in outlier_hits:
            raise SelectionError("Outlier %s matches no value in reaction group %s." % (raw, label),
                                 hint="Check the sample, site, base and valtype.")

    series: List[NucleotideSeries] = []
    skipped = 0
    for (site, valtype), entry in sorted(series_map.items(), key=lambda item: (item[0][1], item[0][0])):
        points = sorted(entry["points"], key=lambda point: point[0])
        if len(points) < settings["min_points"]:
            skipped += 1
            continue
        metadata = dict(entry["metadata"])
        metadata["counts"] = sorted(metadata["counts"])
        series.append(NucleotideSeries(nt_id=site, timepoints=[p[0] for p in points],
                                       fmod_values=[p[1] for p in points], metadata=metadata))

    treated = [row for row in kept if int(row["treated"])]
    temperature = group["temperature_c"]
    if temperature is None:
        temperature = _unique(round(float(row["temperature_c"]), 6) for row in treated or kept)
    buffer_ids = {str(row["buffer_id"]) for row in kept}
    buffer_ph = None
    if len(buffer_ids) == 1:
        found_ph = ws.inputs.execute("SELECT pH FROM buffers WHERE id = ?", (next(iter(buffer_ids)),)).fetchone()
        buffer_ph = float(found_ph[0]) if found_ph is not None else None
    metadata: Dict[str, Any] = dict(settings["global_metadata"])
    metadata.update({"rg_id": group_id, "rg_label": label, "valtypes": list(valtypes)})
    site_bases = sorted({"%s_%s" % (s.metadata["site"], s.metadata["base"]) for s in series
                         if s.metadata.get("base")})
    if site_bases:
        metadata["selected_site_bases"] = site_bases
    for key, value in (("temperature_c", temperature), ("buffer_pH", buffer_ph),
                       ("done_by", sorted({str(row["done_by"]) for row in kept})),
                       ("rt_protocol", sorted({str(row["rt_protocol"]) for row in kept}))):
        if value is not None and key not in settings["global_metadata"]:
            metadata[key] = value
    if outlier_hits:
        metadata["outliers_applied"] = sum(outlier_hits.values())
        metadata["outlier_specs"] = sorted(outlier_hits)

    data = TimecourseInput(group_id, label, series, metadata, dict(settings["engine_options"]),
                           tuple(settings["rounds"]), settings["engine"], skipped, counts)
    return Unit(STEP, "reaction_group", group_id, label, settings, tuple(uses), data)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run_timecourse(unit: Unit) -> TimecourseResult:
    """Run the engine on one group; keep only the rounds asked for, as 0.2 did."""
    data: TimecourseInput = unit.data
    if not data.series:
        raise SelectionError("Reaction group %s has no site with %d or more time points." % (
            data.label, unit.settings["min_points"]), hint="Lower min_points or add time points.")
    engine = load_timecourse_engine(data.engine, **dict(data.options))
    request = TimecourseRequest(rg_id=data.group_id, rounds=list(data.rounds), nucleotides=data.series,
                                global_metadata=dict(data.global_metadata), options=dict(data.options))
    result = engine.run(request)
    wanted = {str(r).strip().lower() for r in data.rounds}
    rounds = tuple(r for r in result.rounds if str(r.round_id).strip().lower() in wanted)
    metadata = dict(result.metadata or {})
    metadata.setdefault("rg_id", data.group_id)
    for key in ("selected_site_bases", "outliers_applied", "outlier_specs", "done_by", "rt_protocol"):
        if key in data.global_metadata and key not in metadata:
            metadata[key] = data.global_metadata[key]
    metadata.pop("valtype", None)
    return TimecourseResult(engine=result.engine, engine_version=result.engine_version, metadata=metadata,
                            rounds=rounds, artifacts=dict(result.artifacts or {}))


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------

#: Round statuses that mean the round produced fits (as 0.2 counted them).
SUCCEEDED_ROUNDS = frozenset({"completed", "success", "succeeded", "ok"})


def _round_rank(round_id: str) -> int:
    return tc_qc.ROUND_RANK.get(tc_qc.ROUND_LETTER.get(str(round_id).strip().lower(), ""), 0)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def fit_rows(result: TimecourseResult, *, model: str) -> List[Dict[str, Any]]:
    """The fits of one result as rows: fit_index, fit_kind, site, valtype, model, is_best, entries.

    Rows follow 0.2's ``_persist_result``: per round, a group-level row
    (site NULL) when the round has global parameters or QC metrics, then
    one row per site; a round with neither gets a group-level row holding
    just its status and note (0.2's ``update_probe_tc_best``).
    """
    meta = dict(result.metadata or {})
    rows: List[Dict[str, Any]] = []
    for round_result in result.rounds:
        round_id = str(round_result.round_id)
        base = [{"param_name": "status", "param_text": round_result.status},
                {"param_name": "engine", "param_text": result.engine},
                {"param_name": "engine_version", "param_text": result.engine_version}]
        note = [{"param_name": "note", "param_text": str(round_result.notes)}] if round_result.notes else []
        if round_result.global_params or round_result.qc_metrics:
            entries = list(base)
            if isinstance(meta.get("valtypes"), (list, tuple)) and meta.get("valtypes"):
                entries.extend(entries_from_mapping({"valtypes": list(meta["valtypes"])}))
            for key in ("selected_site_bases", "outlier_specs"):
                if meta.get(key):
                    entries.extend(entries_from_mapping({key: sorted(meta[key])}))
            if meta.get("outliers_applied") not in (None, ""):
                entries.extend(entries_from_mapping({"outliers_applied": meta["outliers_applied"]}))
            entries += note
            entries.extend(entries_from_mapping(round_result.global_params))
            entries.extend(entries_from_mapping(round_result.qc_metrics, prefix="qc:"))
            rows.append({"fit_kind": round_id, "site": None, "valtype": None, "model": model,
                         "entries": entries})
        else:
            rows.append({"fit_kind": round_id, "site": None, "valtype": None, "model": None,
                         "entries": [{"param_name": "status", "param_text": round_result.status}] + note})
        for per_nt in round_result.per_nt:
            entries = list(base) + note
            entries.extend(entries_from_mapping(per_nt.params))
            entries.extend(entries_from_mapping(per_nt.diagnostics, prefix="diag:"))
            rows.append({"fit_kind": round_id, "site": int(per_nt.nt_id),
                         "valtype": per_nt.valtype or None, "model": model, "entries": entries,
                         "kobs": (per_nt.params or {}).get("kobs")})
    best: Dict[Tuple[int, Optional[str]], Tuple[int, int]] = {}
    for index, row in enumerate(rows, start=1):
        row["fit_index"] = index
        row["is_best"] = 0
        if row["site"] is None or not _finite(row.get("kobs")):
            continue
        key = (row["site"], row["valtype"])
        rank = (_round_rank(row["fit_kind"]), index)
        if key not in best or rank > best[key]:
            best[key] = rank
    for rank_index in best.values():
        rows[rank_index[1] - 1]["is_best"] = 1
    return rows


def record_timecourse(
    ws: Workspace,
    unit: Unit,
    result: Optional[TimecourseResult],
    *,
    error: Optional[str] = None,
    thresholds: Optional[Mapping[str, Mapping[str, float]]] = None,
    task_id: Optional[str] = None,
    force: bool = False,
) -> Recorded:
    """Record one group's engine result (or ``error``, a failed result)."""
    data: TimecourseInput = unit.data
    if error is not None or result is None:
        return record(ws, unit, workflow=QC_WORKFLOW, failure=error or "The engine returned no result.",
                      task_id=task_id, force=force)
    if not any(str(r.status).strip().lower() in SUCCEEDED_ROUNDS for r in result.rounds):
        # Nothing was fitted: a completed result would make the same config a
        # cache hit, so the group is a failed result that a rerun retries.
        notes = [str(r.notes) for r in result.rounds if r.notes]
        return record(ws, unit, workflow=QC_WORKFLOW, task_id=task_id, force=force, failure=(
            "No fit round succeeded (%d skipped)%s. Check that the group has usable fmod values and "
            "that engine %r can fit them." % (len(result.rounds), ": %s" % notes[0] if notes else "",
                                              result.engine)))
    rows = fit_rows(result, model=data.engine)
    observations, _, _, _ = tc_qc.group_qc(
        data.group_id, data.label, data.series, result,
        floor=threshold_param(thresholds, "r2_floor_fraction", "floor"),
        min_points_skipped=data.min_points_skipped,
    )

    def payload(conn, result_id: str) -> None:
        conn.executemany(
            "INSERT INTO timecourse_fits (result_id, fit_index, fit_kind, site, valtype, model, is_best) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(result_id, row["fit_index"], row["fit_kind"], row["site"], row["valtype"], row["model"],
              row["is_best"]) for row in rows],
        )
        for row in rows:
            insert_params(conn, "timecourse_params", result_id, row["fit_index"], row["entries"], PARAM_DOMAIN)

    return record(ws, unit, workflow=QC_WORKFLOW, payload=payload, observations=observations,
                  thresholds=thresholds, task_id=task_id, force=force)


# ---------------------------------------------------------------------------
# Read back
# ---------------------------------------------------------------------------

#: Group-level rounds that fit one kdeg, most preferred first (the engine
#: feeds the profiled round's kdeg into round 3 when both ran).
GLOBAL_ROUNDS: Tuple[str, ...] = ("round2_global_profiled", ROUND_GLOBAL)


def group_kdeg(conn: sqlite3.Connection, result_id: str) -> Optional[Dict[str, Any]]:
    """The global kdeg of a timecourse result, or None when no global round completed.

    Reads ``timecourse_fits``/``timecourse_params`` on ``conn`` (a results
    store, or a reader whose TEMP views carry those names). Returns the
    preferred round's ``round``, ``log_kdeg``, ``log_kdeg_err`` (None when
    the fit gave none), ``kdeg`` (1/s) and its ``qc:`` metrics without the
    prefix (``n_sites``, ``n_sites_total``, ``chi2_red``, ``r2``, ...).
    """
    marks = ",".join("?" for _ in GLOBAL_ROUNDS)
    rows = conn.execute(
        "SELECT f.fit_kind, p.param_name, p.param_numeric, p.param_text FROM timecourse_fits f "
        "JOIN timecourse_params p ON p.result_id = f.result_id AND p.fit_index = f.fit_index "
        "WHERE f.result_id = ? AND f.site IS NULL AND f.fit_kind IN (" + marks + ")",
        [result_id] + list(GLOBAL_ROUNDS)).fetchall()
    rounds: Dict[str, Dict[str, Any]] = {}
    for fit_kind, name, numeric, text in rows:
        rounds.setdefault(str(fit_kind), {})[str(name)] = numeric if numeric is not None else text
    for round_id in GLOBAL_ROUNDS:
        fitted = rounds.get(round_id)
        if not fitted or fitted.get("status") != "completed" or not _finite(fitted.get("log_kdeg")):
            continue
        log_kdeg = float(fitted["log_kdeg"])
        err = fitted.get("log_kdeg_err")
        out: Dict[str, Any] = {"round": round_id, "log_kdeg": log_kdeg,
                               "log_kdeg_err": float(err) if _finite(err) else None,
                               "kdeg": math.exp(log_kdeg)}
        for name, value in fitted.items():
            if name.startswith("qc:"):
                out[name[3:]] = value
        if isinstance(fitted.get("global_sites"), str):
            try:
                out["global_sites"] = [(int(s), v) for s, v in json.loads(fitted["global_sites"])]
            except (ValueError, TypeError):
                pass
        return out
    return None


__all__ = [
    "STEP", "QC_WORKFLOW", "DEFAULT_ENGINE", "DEFAULT_ROUNDS", "GLOBAL_ROUNDS", "TimecourseInput",
    "select_timecourse", "run_timecourse", "fit_rows", "record_timecourse", "group_kdeg",
]
