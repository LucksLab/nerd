"""The tempgrad step: one result per temperature series.

A series is one set of conditions measured at several temperatures. Its
points come from one of three sources, each point defaulting to the most
recent completed result (from anyone) and overridable by result ID:

* ``timecourse``: the timecourse results of several time-axis reaction
  groups, one per temperature. The data is each site's best ``kobs``
  (``timecourse_fits.is_best``, or one round named by ``fit_kind``).
* ``endpoint``: the mut_count results of the samples of one
  temperature-axis reaction group, all reacted for one fixed time. Two views
  are assembled and stored: the reactivity f against temperature, and the
  rate ``-ln(1 - f) / t``. When the group has untreated controls, the
  control at the same temperature (else the group's only control
  temperature) is subtracted from f first. Samples can be excluded.
* ``nmr``: nmr_kinetic_fit results, one per reaction; the data is k.

Every point is a use with role ``point:<T> C``; endpoint controls use
``background:<T> C`` and excluded samples ``excluded``.

The assembled data is always stored (``tempgrad_fits.fit_kind = 'data'``,
one row per view and site, the points in ``meta:points``). Engines run only
for the ``fits`` the caller names: Arrhenius on the value (y = k > 0, with
sigma of ln k as the weights), or the two-state melt on ln(value).

**Series key** (``results.subject_id``): fields joined by ``|`` (a ``|``
inside a value becomes ``/``), numbers with up to 6 significant digits::

    timecourse|<construct>|<buffer id>|<probe id>@<conc>M|<rt protocol>|<additives>|rep<r>[+<r>...]|<T1>,<T2>,...C
    endpoint|<construct>|<buffer id>|<probe id>@<conc>M|<rt protocol>|<additives>|t<time>s|rep...|<temps>C
    nmr|<reaction type>|<substrate>@<conc>M|<buffer id>|<probe id>@<conc>M|<additives>|rep...|<temps>C

for example
``timecourse|4U_wt=con_0123456789abcdef|buf_schwalbe-bistris|prb_dms@0.0158527M|MRT|-|rep1|25,37,45C``.
The construct is ``<display name>=<construct id>``: the name to read, the
ID to stay unique. Additives are ``<additive id>@<conc><unit>`` joined by
``+`` (``-`` for none). Replicates are those of the points' treated
samples (or NMR reactions). Temperatures are the series' distinct
temperatures in ascending order, so the same conditions over a different
set of temperatures are a different series. The conditions must be the
same at every point. A fit (mode, view, engine) is a setting, not part of
the key: refitting a series makes a new version of the same series.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from nerd import ids, qc
from nerd.errors import ConfigError, SelectionError
from nerd.pipeline.plugins.tempgrad import (
    TempgradRequest, TempgradResult, TempgradSeries, available_tempgrad_engines, load_tempgrad_engine,
)
from nerd.pipeline.plugins.tempgrad import qc as tg_qc
from nerd.specs import model_errors
from nerd.specs.base import suggest
from nerd.steps.common import (
    Recorded, Unit, choose_result, entries_from_mapping, fmt_number, group_samples,
    insert_params, mark_existing, members_by_ref, normalize_overrides, point_role, record,
    resolve_groups, sample_additives,
)
from nerd.steps.stores import Found, Workspace
from nerd.store import results as R

STEP = "tempgrad"
QC_WORKFLOW = "tempgrad"
SOURCES: Tuple[str, ...] = ("timecourse", "endpoint", "nmr")
MODES: Tuple[str, ...] = ("arrhenius", "two_state_melt")
DEFAULT_ENGINES: Dict[str, str] = {"arrhenius": "arrhenius_python", "two_state_melt": "two_state_melt"}
MELT_MODELS: Tuple[str, ...] = ("free_kadd", "global_kadd")
#: The views each source assembles (``tempgrad_fits.data_source``).
VIEWS: Dict[str, Tuple[str, ...]] = {
    "timecourse": ("timecourse_kobs",),
    "endpoint": ("endpoint_reactivity", "endpoint_rate"),
    "nmr": ("nmr_k",),
}
DATA_FIT_KIND = "data"


# ---------------------------------------------------------------------------
# What select builds
# ---------------------------------------------------------------------------

@dataclass
class Curve:
    """One view of one site (or one NMR species) across the series' temperatures.

    Each point is a dict with ``temperature_c``, ``value`` (k, reactivity
    or rate; None when it cannot be computed), ``ln_sigma`` (sigma of
    ln value, when known) and the values it was computed from.
    """

    view: str
    target_label: str
    site: Optional[int]
    valtype: Optional[str]
    points: List[Dict[str, Any]]

    def fit_points(self) -> List[Dict[str, Any]]:
        """Points an engine can take: a finite, positive value."""
        return [p for p in self.points
                if isinstance(p.get("value"), (int, float)) and math.isfinite(p["value"]) and p["value"] > 0]


@dataclass
class TempgradInput:
    source: str
    series_key: str
    conditions: Dict[str, Any]
    curves: List[Curve]
    fits: List[Dict[str, Any]]
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Series key
# ---------------------------------------------------------------------------

def _field(value: Any) -> str:
    text = str(value if value is not None else "").strip()
    return text.replace("|", "/") or "-"


def _additives_text(additives: Sequence[Tuple[str, float, str]]) -> str:
    return "+".join("%s@%s%s" % (a, fmt_number(c), u) for a, c, u in sorted(additives)) or "-"


def _reps_text(replicates: Iterable[int]) -> str:
    return "rep" + "+".join(str(r) for r in sorted({int(r) for r in replicates}))


def _temps_text(temperatures: Iterable[float]) -> str:
    return ",".join(fmt_number(t) for t in sorted({round(float(t), 6) for t in temperatures})) + "C"


def series_key(source: str, conditions: Mapping[str, Any]) -> str:
    """The deterministic, readable key of a series (see the module docstring).

    ``conditions`` holds: ``construct`` (``name=id``), ``buffer_id``,
    ``probe_id``, ``probe_concentration_m``, ``rt_protocol``, ``additives``
    ((id, concentration, unit) triples), ``replicates`` and
    ``temperatures``; ``reaction_time_s`` for an endpoint series; and for
    NMR ``reaction_type``, ``substrate`` and ``substrate_concentration_m``
    instead of the construct and RT protocol.
    """
    probe = "%s@%sM" % (_field(conditions["probe_id"]), fmt_number(conditions["probe_concentration_m"]))
    additives = _additives_text(conditions.get("additives") or ())
    reps = _reps_text(conditions.get("replicates") or ())
    temps = _temps_text(conditions["temperatures"])
    if source == "nmr":
        substrate = "%s@%sM" % (_field(conditions["substrate"]), fmt_number(conditions["substrate_concentration_m"]))
        fields = ["nmr", _field(conditions["reaction_type"]), substrate, _field(conditions["buffer_id"]),
                  probe, additives, reps, temps]
    else:
        fields = [source, _field(conditions["construct"]), _field(conditions["buffer_id"]), probe,
                  _field(conditions["rt_protocol"]), additives]
        if source == "endpoint":
            fields.append("t%ss" % fmt_number(conditions["reaction_time_s"]))
        fields += [reps, temps]
    return "|".join(fields)


def _uniform(rows: Sequence[Mapping[str, Any]], key: str, what: str, series: str) -> Any:
    values = {row[key] for row in rows}
    if len(values) != 1:
        raise SelectionError("The points of %s differ in %s (%s)." % (
            series, what, ", ".join(sorted(_field(v) for v in values))),
            hint="A series holds one set of conditions; choose points that share them.")
    return values.pop()


def _sample_conditions(ws: Workspace, treated: Sequence[Mapping[str, Any]], series: str) -> Dict[str, Any]:
    rows = [dict(row, additives=sample_additives(ws.inputs, str(row["id"]))) for row in treated]
    construct_id = _uniform(rows, "construct_id", "construct", series)
    name = ws.inputs.execute("SELECT disp_name FROM constructs WHERE id = ?", (construct_id,)).fetchone()
    return {
        "construct": "%s=%s" % (name[0], construct_id) if name is not None else construct_id,
        "construct_id": construct_id,
        "buffer_id": _uniform(rows, "buffer_id", "buffer", series),
        "probe_id": _uniform(rows, "probe_id", "probe", series),
        "probe_concentration_m": _uniform(rows, "probe_concentration_m", "probe concentration", series),
        "rt_protocol": _uniform(rows, "rt_protocol", "RT protocol", series),
        "additives": [list(a) for a in _uniform(rows, "additives", "additives", series)],
        "replicates": sorted({int(row["replicate"]) for row in rows}),
    }


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def _views_named(source: str) -> Dict[str, str]:
    names = {view: view for view in VIEWS[source]}
    names.update({view.split("_", 1)[1]: view for view in VIEWS[source] if "_" in view})
    return names


def _fit_settings(source: str, fits: Optional[Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    engines = available_tempgrad_engines()
    normalized = []
    for raw in fits or ():
        spec = dict(raw)
        unknown = set(spec) - {"mode", "view", "engine", "engine_options", "model"}
        if unknown:
            key = sorted(unknown)[0]
            raise ConfigError("Unknown tempgrad fit key %r.%s" % (key, suggest(key, ["mode", "view", "engine",
                                                                                     "engine_options", "model"])),
                              hint="A fit takes mode, view, engine, engine_options and model.")
        mode = str(spec.get("mode") or "").strip().lower()
        if mode not in MODES:
            raise ConfigError("A tempgrad fit's mode must be arrhenius or two_state_melt, not %r." % spec.get("mode"),
                              hint="Name the model to fit in each entry of fits.")
        views = _views_named(source)
        view_text = str(spec.get("view") or "").strip().lower()
        if not view_text and len(VIEWS[source]) == 1:
            view_text = VIEWS[source][0]
        if view_text not in views:
            raise ConfigError("A %s fit needs a view: %s, not %r." % (source, " or ".join(VIEWS[source]),
                                                                      spec.get("view")),
                              hint="Endpoint series hold two views; say which one to fit.")
        engine = str(spec.get("engine") or DEFAULT_ENGINES[mode]).strip().lower()
        cls = engines.get(engine)
        if cls is None:
            raise ConfigError("Unknown tempgrad engine %r.%s" % (engine, suggest(engine, engines)),
                              hint="Available: %s." % ", ".join(sorted(engines)))
        options = {k: v for k, v in dict(spec.get("engine_options") or {}).items() if v is not None}
        problems = model_errors(cls.OPTIONS, options, "tempgrad.fits.engine_options")
        if problems:
            raise ConfigError(problems[0], hint="See 'nerd describe --engine %s'." % engine)
        entry = {"mode": mode, "view": views[view_text], "engine": engine, "engine_options": options}
        if spec.get("model"):
            entry["model"] = str(spec["model"]).strip().lower()
            if mode != "two_state_melt" or entry["model"] not in MELT_MODELS:
                raise ConfigError("model %r applies to two_state_melt fits only, as %s." % (
                    spec["model"], " or ".join(MELT_MODELS)), hint="Leave model out of Arrhenius fits.")
        if entry in normalized:
            raise ConfigError("The fit %s on %s is listed twice." % (mode, entry["view"]), hint="List each fit once.")
        normalized.append(entry)
    if not normalized and source != "endpoint":
        raise ConfigError("A %s series needs a fit: mode arrhenius or two_state_melt." % source,
                          hint="Endpoint series may store their data without a fit; others are fitted.")
    return normalized


# ---------------------------------------------------------------------------
# Select
# ---------------------------------------------------------------------------

def select_tempgrad(
    ws: Workspace,
    *,
    source: str,
    reaction_groups: Iterable[str] = (),
    nmr_reactions: Iterable[str] = (),
    reaction_type: Optional[str] = None,
    substrate: Optional[str] = None,
    buffer: Optional[str] = None,
    results: Optional[Mapping[str, str]] = None,
    exclude: Iterable[str] = (),
    owner: Optional[str] = None,
    fits: Optional[Sequence[Mapping[str, Any]]] = None,
    valtypes: Sequence[str] = ("modrate",),
    fit_kind: str = "best",
    min_points: int = 3,
    sites: Optional[Iterable[int]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Unit:
    """The unit of one temperature series.

    * ``timecourse``: ``reaction_groups`` names time-axis groups, one per
      temperature; ``results`` maps a group to a timecourse result ID.
    * ``endpoint``: ``reaction_groups`` names one temperature-axis group;
      ``results`` maps a sample to a mut_count result ID and ``exclude``
      names samples to leave out.
    * ``nmr``: ``nmr_reactions`` names reactions (IDs or kinetic data
      folders), or ``reaction_type`` (with optional ``substrate`` and
      ``buffer``) takes every matching reaction; ``results`` maps a
      reaction to an nmr_kinetic_fit result ID.

    ``fits`` lists the engine fits to run (``mode``, ``view``, ``engine``,
    ``engine_options``, ``model``). Sites with fewer than ``min_points``
    usable temperatures are stored but not fitted.
    """
    source = str(source or "").strip().lower()
    if source not in SOURCES:
        raise ConfigError("tempgrad source must be timecourse, endpoint or nmr, not %r.%s" % (
            source, suggest(source, SOURCES)), hint="Name where the series' points come from.")
    if int(min_points) < 2:
        raise ConfigError("min_points must be at least 2.", hint="A temperature fit needs two points or more.")
    fit_list = _fit_settings(source, fits)
    exclude = list(exclude)
    if exclude and source != "endpoint":
        raise ConfigError("exclude applies to endpoint series.",
                          hint="Leave the reaction group or NMR reaction out of the series instead.")
    valtype_list = list(dict.fromkeys(str(v) for v in valtypes if str(v).strip())) or ["modrate"]
    site_filter = sorted({int(s) for s in sites}) if sites else None
    settings: Dict[str, Any] = {"source": source, "fits": fit_list, "min_points": int(min_points),
                                "metadata": dict(metadata or {})}
    if source != "nmr":
        settings.update({"valtypes": valtype_list, "sites": site_filter})
    if source == "timecourse":
        settings["fit_kind"] = str(fit_kind or "best")
        built = _timecourse_points(ws, list(reaction_groups), normalize_overrides(results), owner, settings)
    elif source == "endpoint":
        built = _endpoint_points(ws, list(reaction_groups), normalize_overrides(results), exclude, owner, settings)
    else:
        built = _nmr_points(ws, list(nmr_reactions), reaction_type, substrate, buffer,
                            normalize_overrides(results), owner)
    conditions, curves, uses = built
    key = series_key(source, conditions)
    data = TempgradInput(source, key, conditions, curves, fit_list, dict(metadata or {}))
    unit = Unit(STEP, "series", key, key, settings, tuple(uses), data)
    return mark_existing(ws, unit)


def _group_temperature(group, treated, label: str) -> float:
    if group["temperature_c"] is not None:
        return float(group["temperature_c"])
    temps = {round(float(row["temperature_c"]), 6) for row in treated}
    if len(temps) != 1:
        raise SelectionError("Reaction group %s has no single temperature." % label,
                             hint="Give the group a temperature, or use time-axis groups at one temperature.")
    return temps.pop()


def _param(conn, table: str, result_id: str, fit_index: int, name: str) -> Optional[float]:
    row = conn.execute("SELECT param_numeric FROM %s WHERE result_id = ? AND fit_index = ? AND param_name = ?"
                       % table, (result_id, fit_index, name)).fetchone()
    return float(row[0]) if row is not None and row[0] is not None else None


def _timecourse_points(ws: Workspace, refs, overrides, owner, settings):
    groups = resolve_groups(ws.inputs, refs, varies="time")
    if len(groups) < 2:
        raise SelectionError("A timecourse series needs two or more time-axis reaction groups.",
                             hint="Name one group per temperature.")
    known = {str(g["id"]) for g in groups} | {str(g["label"]) for g in groups}
    for ref in overrides:
        if ref not in known:
            raise SelectionError("results names reaction group %r, which is not in the series.%s" % (
                ref, suggest(ref, known)), hint="Map the series' groups to timecourse result IDs.")
    # Conditions first: a mixed series is wrong whatever results exist.
    treated_rows, temperature_of = [], {}
    for group in groups:
        members = group_samples(ws.inputs, str(group["id"]))
        treated = [row for row in members if int(row["treated"])] or members
        temperature_of[str(group["id"])] = _group_temperature(group, treated, str(group["label"]))
        treated_rows.extend(treated)
    temperatures = sorted({round(t, 6) for t in temperature_of.values()})
    if len(temperatures) < 2:
        raise SelectionError("The reaction groups of the series are all at %s C." % fmt_number(temperatures[0]),
                             hint="A series needs two or more temperatures.")
    conditions = _sample_conditions(ws, treated_rows, "the series")
    conditions["temperatures"] = temperatures

    uses, by_curve = [], {}
    for group in groups:
        group_id, label = str(group["id"]), str(group["label"])
        temperature = temperature_of[group_id]
        found = choose_result(ws, "timecourse", "reaction_group", group_id, label="Reaction group %s" % label,
                              override=overrides.get(group_id) or overrides.get(label), owner=owner,
                              hint="Run timecourse for it, or choose a result for it.")
        uses.append(R.Use("result", found.id, point_role(temperature)))
        _read_kobs(found, group_id, temperature, settings, by_curve, label=label)
    return conditions, _sorted_curves(by_curve), uses


def _read_kobs(found: Found, group_id: str, temperature: float, settings, by_curve, *,
               label: Optional[str] = None) -> None:
    fit_kind = settings["fit_kind"]
    where = "is_best = 1" if fit_kind == "best" else "fit_kind = ?"
    params: List[Any] = [found.id] + ([] if fit_kind == "best" else [fit_kind])
    rows = found.conn.execute(
        "SELECT fit_index, fit_kind, site, valtype FROM timecourse_fits WHERE result_id = ? "
        "AND site IS NOT NULL AND %s ORDER BY site, valtype" % where, params).fetchall()
    if not rows and fit_kind != "best":
        # Without this the temperature would silently drop out of every curve.
        raise SelectionError(
            "Timecourse result %s of reaction group %s has no %s fits." % (found.id, label or group_id, fit_kind),
            hint="Choose a result with that round in uses, or leave fit_kind out to use each site's best fit.")
    site_filter = set(settings["sites"] or [])
    for fit_index, kind, site, valtype in rows:
        if valtype not in settings["valtypes"] or (site_filter and int(site) not in site_filter):
            continue
        values = {name: _param(found.conn, "timecourse_params", found.id, fit_index, name)
                  for name in ("kobs", "log_kobs", "log_kobs_err", "log_kdeg", "log_kappa")}
        point = {"temperature_c": temperature, "value": values["kobs"], "ln_sigma": values["log_kobs_err"],
                 "result_id": found.id, "reaction_group": group_id, "fit_kind": kind, **values}
        curve = by_curve.setdefault(("timecourse_kobs", valtype, int(site)), [])
        curve.append(point)


def _sorted_curves(by_curve) -> List[Curve]:
    curves = []
    for (view, valtype, site), points in sorted(by_curve.items(), key=lambda item: (
            item[0][0], str(item[0][1]), item[0][2] if item[0][2] is not None else -1)):
        points = sorted(points, key=lambda p: (p["temperature_c"], str(p.get("result_id"))))
        if site is None:
            label = "%s|%s" % (view, valtype)
        else:
            label = "%s|%s|site%d" % (view, valtype, site)
        curves.append(Curve(view, label, site, valtype if site is not None else None, points))
    return curves


def _endpoint_points(ws: Workspace, refs, overrides, exclude, owner, settings):
    groups = resolve_groups(ws.inputs, refs, varies="temperature")
    if len(groups) != 1:
        raise SelectionError("An endpoint series is one temperature-axis reaction group, not %d." % len(groups),
                             hint="Name exactly one group that varies temperature.")
    group = groups[0]
    label = str(group["label"])
    members = group_samples(ws.inputs, str(group["id"]))
    where = "reaction group %s" % label
    excluded = members_by_ref(members, exclude, what="exclude", where=where)
    chosen = {}
    for ref, result_id in overrides.items():
        sample_id = next(iter(members_by_ref(members, [ref], what="results", where=where)))
        if sample_id in excluded:
            raise SelectionError("Sample %s is both excluded and given a result." % ref,
                                 hint="Remove it from exclude or from results.")
        chosen[sample_id] = result_id
    kept = sorted((row for row in members if str(row["id"]) not in excluded),
                  key=lambda row: (float(row["temperature_c"]), str(row["id"])))
    treated = [row for row in kept if int(row["treated"])]
    controls = [row for row in kept if not int(row["treated"])]
    if not treated:
        raise SelectionError("Reaction group %s has no treated samples left." % label,
                             hint="Keep at least two treated samples at different temperatures.")
    times = {round(float(row["reaction_time_s"]), 6) for row in treated}
    time_s = float(group["reaction_time_s"]) if group["reaction_time_s"] is not None else None
    if time_s is None:
        if len(times) != 1:
            raise SelectionError("The treated samples of %s were reacted for different times." % label,
                                 hint="An endpoint series has one reaction time; exclude the others.")
        time_s = times.pop()
    if not time_s or time_s <= 0:
        raise SelectionError("Reaction group %s has reaction time %s s." % (label, time_s),
                             hint="An endpoint rate needs a positive reaction time.")
    temperatures = sorted({round(float(row["temperature_c"]), 6) for row in treated})
    if len(temperatures) < 2:
        raise SelectionError("The treated samples of %s are all at %s C." % (label, fmt_number(temperatures[0])),
                             hint="A series needs two or more temperatures.")
    conditions = _sample_conditions(ws, treated, "reaction group %s" % label)
    conditions.update({"reaction_time_s": time_s, "temperatures": temperatures,
                       "reaction_group": str(group["id"])})
    control_temps: Dict[float, List[str]] = {}
    for row in controls:
        control_temps.setdefault(round(float(row["temperature_c"]), 6), []).append(str(row["id"]))
    background_of = {str(row["id"]): _background_for(round(float(row["temperature_c"]), 6), control_temps, label)
                     for row in treated}

    uses: List[R.Use] = [R.Use("sample", str(row["id"]), "excluded")
                         for row in members if str(row["id"]) in excluded]
    values: Dict[str, Dict[Tuple[str, int], float]] = {}
    found_of: Dict[str, str] = {}
    for row in treated + controls:
        sample_id = str(row["id"])
        found = choose_result(ws, "mut_count", "sample", sample_id, label="Sample %s" % row["sample_name"],
                              override=chosen.get(sample_id), owner=owner,
                              hint="Run mut_count for it, choose a result for it, or exclude it.")
        found_of[sample_id] = found.id
        role = point_role(row["temperature_c"]) if int(row["treated"]) else \
            "background:%s C" % fmt_number(row["temperature_c"])
        uses.append(R.Use("result", found.id, role))
        placeholders = ",".join("?" for _ in settings["valtypes"])
        values[sample_id] = {
            (str(v), int(s)): float(f) for v, s, f in found.conn.execute(
                "SELECT valtype, site, fmod FROM mut_count_values WHERE result_id = ? AND fmod IS NOT NULL "
                "AND outlier = 0 AND valtype IN (%s)" % placeholders, [found.id] + list(settings["valtypes"]))
        }

    site_filter = set(settings["sites"] or [])
    by_curve: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    for row in treated:
        sample_id, temperature = str(row["id"]), round(float(row["temperature_c"]), 6)
        background_ids = background_of[sample_id]
        for (valtype, site), fmod in sorted(values[sample_id].items()):
            if site_filter and site not in site_filter:
                continue
            background = None
            if background_ids:
                found_bg = [values[c].get((valtype, site)) for c in background_ids]
                found_bg = [v for v in found_bg if v is not None]
                background = sum(found_bg) / len(found_bg) if found_bg else None
            if background_ids and background is None:
                f = None  # a control exists but has no value here, so f cannot be corrected
            else:
                f = fmod - (background or 0.0)
            rate = None
            if f is not None and f < 1.0:
                rate = -math.log(1.0 - f) / time_s
            base = {"temperature_c": temperature, "sample_id": sample_id, "result_id": found_of[sample_id],
                    "fmod": fmod, "background": background,
                    "background_results": [found_of[c] for c in background_ids], "f": f,
                    "reaction_time_s": time_s}
            by_curve.setdefault(("endpoint_reactivity", valtype, site), []).append(
                dict(base, value=f, ln_sigma=None))
            by_curve.setdefault(("endpoint_rate", valtype, site), []).append(
                dict(base, value=rate, ln_sigma=None))
    return conditions, _sorted_curves(by_curve), uses


def _background_for(temperature: float, control_temps: Mapping[float, List[str]], label: str) -> List[str]:
    """Controls subtracted from a treated sample: same temperature, else the only control temperature."""
    if not control_temps:
        return []
    if temperature in control_temps:
        return control_temps[temperature]
    if len(control_temps) == 1:
        return next(iter(control_temps.values()))
    raise SelectionError("Reaction group %s has untreated controls, but none at %s C." % (
        label, fmt_number(temperature)),
        hint="Add a control at that temperature, or exclude the controls to fit without background.")


def _nmr_rows(ws: Workspace, refs, reaction_type, substrate, buffer):
    if refs:
        rows = []
        for ref in refs:
            text = str(ref).strip()
            column = "id" if ids.is_id(text, "nmr_reaction") else "kinetic_data_dir"
            row = ws.inputs.execute("SELECT * FROM nmr_reactions WHERE %s = ?" % column, (text,)).fetchone()
            if row is None and column == "kinetic_data_dir":
                row = ws.inputs.execute("SELECT * FROM nmr_reactions WHERE kinetic_data_dir LIKE ?",
                                        ("%/" + text,)).fetchone()
            if row is None:
                raise SelectionError("No NMR reaction %r in the inputs." % text,
                                     hint="Use an nmr_ ID or the reaction's kinetic data folder name.")
            rows.append(row)
        return list({str(r["id"]): r for r in rows}.values())
    if not reaction_type:
        raise ConfigError("An nmr series needs nmr_reactions or a reaction_type.",
                          hint="For example reaction_type: deg.")
    sql, params = "SELECT * FROM nmr_reactions WHERE reaction_type = ?", [str(reaction_type)]
    if substrate:
        sql += " AND substrate = ?"
        params.append(str(substrate))
    if buffer:
        text = str(buffer).strip()
        buffer_id = text if ids.is_id(text, "buffer") else None
        if buffer_id is None:
            row = ws.inputs.execute("SELECT id FROM buffers WHERE name = ? OR disp_name = ?", (text, text)).fetchone()
            if row is None:
                names = [r[0] for r in ws.inputs.execute("SELECT name FROM buffers")]
                raise SelectionError("No buffer %r in the inputs.%s" % (text, suggest(text, names)),
                                     hint="Use a buffer name or buf_ ID.")
            buffer_id = str(row[0])
        sql += " AND buffer_id = ?"
        params.append(buffer_id)
    rows = ws.inputs.execute(sql + " ORDER BY temperature_c, replicate, id", params).fetchall()
    if not rows:
        raise SelectionError("No NMR reactions match reaction_type %s%s%s." % (
            reaction_type, ", substrate %s" % substrate if substrate else "", ", buffer %s" % buffer if buffer else ""),
            hint="Check the filters against the NMR reactions in the inputs.")
    return rows


def _nmr_points(ws: Workspace, refs, reaction_type, substrate, buffer, overrides, owner):
    rows = _nmr_rows(ws, refs, reaction_type, substrate, buffer)
    known = {str(r["id"]) for r in rows} | {str(r["kinetic_data_dir"]) for r in rows}
    for ref in overrides:
        if ref not in known:
            raise SelectionError("results names NMR reaction %r, which is not in the series." % ref,
                                 hint="Map the series' reactions to nmr_kinetic_fit result IDs.")
    # Conditions first: a mixed series is wrong whatever results exist.
    condition_rows = [dict(row, additives=tuple(
        (str(a), float(c), str(u)) for a, c, u in ws.inputs.execute(
            "SELECT additive_id, concentration, unit FROM nmr_reaction_additives WHERE nmr_reaction_id = ? "
            "ORDER BY additive_id", (str(row["id"]),)))) for row in rows]
    temperatures = sorted({round(float(r["temperature_c"]), 6) for r in rows})
    if len(temperatures) < 2:
        raise SelectionError("The NMR reactions of the series are all at %s C." % fmt_number(temperatures[0]),
                             hint="A series needs two or more temperatures.")
    what = "the series"
    conditions = {
        "reaction_type": _uniform(condition_rows, "reaction_type", "reaction type", what),
        "substrate": _uniform(condition_rows, "substrate", "substrate", what),
        "substrate_concentration_m": _uniform(condition_rows, "substrate_concentration_m",
                                              "substrate concentration", what),
        "buffer_id": _uniform(condition_rows, "buffer_id", "buffer", what),
        "probe_id": _uniform(condition_rows, "probe_id", "probe", what),
        "probe_concentration_m": _uniform(condition_rows, "probe_concentration_m", "probe concentration", what),
        "additives": [list(a) for a in _uniform(condition_rows, "additives", "additives", what)],
        "replicates": sorted({int(r["replicate"]) for r in rows}),
        "temperatures": temperatures,
    }

    uses, by_curve = [], {}
    for row in rows:
        reaction_id = str(row["id"])
        found = choose_result(ws, "nmr_kinetic_fit", "nmr_reaction", reaction_id,
                              label="NMR reaction %s" % row["kinetic_data_dir"],
                              override=overrides.get(reaction_id) or overrides.get(str(row["kinetic_data_dir"])),
                              owner=owner, hint="Run nmr_kinetic_fit for it, or choose a result for it.")
        temperature = round(float(row["temperature_c"]), 6)
        uses.append(R.Use("result", found.id, point_role(temperature)))
        fit = found.conn.execute("SELECT fit_index, species FROM nmr_fits WHERE result_id = ? "
                                 "ORDER BY fit_index LIMIT 1", (found.id,)).fetchone()
        k_value = _param(found.conn, "nmr_params", found.id, int(fit[0]), "k_value") if fit else None
        k_error = _param(found.conn, "nmr_params", found.id, int(fit[0]), "k_error") if fit else None
        # sigma of ln k, which is what the Arrhenius engine reads as weights.
        ln_sigma = k_error / k_value if k_value and k_error is not None and k_value > 0 else None
        species = str(fit[1]) if fit is not None and fit[1] else "k"
        by_curve.setdefault(("nmr_k", species, None), []).append({
            "temperature_c": temperature, "value": k_value, "ln_sigma": ln_sigma, "k_value": k_value,
            "k_error": k_error, "result_id": found.id, "nmr_reaction": reaction_id})
    return conditions, _sorted_curves(by_curve), uses


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

@dataclass
class FitRun:
    """One engine run over the curves of one view."""

    spec: Dict[str, Any]
    series: List[TempgradSeries]
    result: Optional[TempgradResult]
    dropped: List[Tuple[str, str]]


def engine_series(curve: Curve, spec: Mapping[str, Any], data: TempgradInput) -> TempgradSeries:
    """A curve as the engine takes it: y = value (Arrhenius) or ln(value) (two-state)."""
    points = curve.fit_points()
    temps = [float(p["temperature_c"]) for p in points]
    sigmas = [p.get("ln_sigma") for p in points]
    have_sigma = all(isinstance(s, (int, float)) and math.isfinite(s) and s > 0 for s in sigmas)
    metadata: Dict[str, Any] = {
        "temperature_unit": "c", "source": data.source, "view": curve.view, "series_key": data.series_key,
        "site": curve.site, "valtype": curve.valtype, "temperatures_used_c": sorted(set(temps)),
    }
    if spec["mode"] == "arrhenius":
        # The engine reads weights as sigma of ln k.
        return TempgradSeries(curve.target_label, temps, [float(p["value"]) for p in points],
                              weights=[float(s) for s in sigmas] if have_sigma else None, metadata=metadata)
    metadata["log_kobs_err"] = [float(s) if isinstance(s, (int, float)) else float("nan") for s in sigmas]
    if spec.get("model"):
        metadata["model"] = spec["model"]
    return TempgradSeries(curve.target_label, temps, [math.log(float(p["value"])) for p in points],
                          weights=None, metadata=metadata)


def run_tempgrad(unit: Unit) -> List[FitRun]:
    """Run every fit the unit's settings name; curves with too few points are dropped, not fitted."""
    data: TempgradInput = unit.data
    runs = []
    for spec in data.fits:
        series, dropped = [], []
        for curve in data.curves:
            if curve.view != spec["view"]:
                continue
            usable = len({p["temperature_c"] for p in curve.fit_points()})
            if usable < unit.settings["min_points"]:
                dropped.append((curve.target_label, "%d usable temperature(s), fewer than min_points=%d" % (
                    usable, unit.settings["min_points"])))
                continue
            series.append(engine_series(curve, spec, data))
        result = None
        if series:
            options = dict(spec.get("engine_options") or {})
            if spec.get("model"):
                options["model"] = spec["model"]
            engine = load_tempgrad_engine(spec["engine"], **options)
            result = engine.run(TempgradRequest(mode=spec["mode"], series=series, options=options,
                                                metadata=dict(data.metadata, series_key=data.series_key)))
        runs.append(FitRun(dict(spec), series, result, dropped))
    return runs


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------

def _rows(data: TempgradInput, runs: Sequence[FitRun]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for curve in data.curves:
        rows.append({
            "fit_kind": DATA_FIT_KIND, "data_source": curve.view, "target_label": curve.target_label,
            "site": curve.site, "entries": entries_from_mapping({
                "points": curve.points, "n_points": len(curve.points),
                "n_fit_points": len(curve.fit_points()), "valtype": curve.valtype}, prefix="meta:"),
        })
    curve_of = {c.target_label: c for c in data.curves}
    for run in runs:
        if run.result is None:
            continue
        series_of = {s.series_id: s for s in run.series}
        for fit in run.result.series_results:
            series = series_of.get(fit.series_id)
            curve = curve_of.get(fit.series_id)
            entries = entries_from_mapping(fit.params)
            entries += entries_from_mapping(fit.diagnostics, prefix="diag:")
            entries += entries_from_mapping(series.metadata if series else {}, prefix="meta:")
            entries += entries_from_mapping(run.result.metadata or {}, prefix="request:")
            entries += entries_from_mapping({"engine": run.result.engine,
                                             "engine_version": run.result.engine_version})
            rows.append({"fit_kind": run.spec["mode"], "data_source": run.spec["view"],
                         "target_label": fit.series_id, "site": curve.site if curve else None,
                         "entries": entries})
    for index, row in enumerate(rows, start=1):
        row["fit_index"] = index
    return rows


def record_tempgrad(
    ws: Workspace,
    unit: Unit,
    runs: Optional[Sequence[FitRun]],
    *,
    error: Optional[str] = None,
    thresholds: Optional[Mapping[str, Mapping[str, float]]] = None,
    task_id: Optional[str] = None,
    force: bool = False,
) -> Recorded:
    """Record a series: the assembled data, the fits that ran, and their QC."""
    data: TempgradInput = unit.data
    if error is not None or runs is None:
        return record(ws, unit, workflow=QC_WORKFLOW, failure=error or "The engines returned nothing.",
                      task_id=task_id, force=force)
    rows = _rows(data, runs)
    observations: List[Dict[str, Any]] = []
    dropped: List[Tuple[str, str]] = []
    for run in runs:
        dropped.extend(run.dropped)
        if run.result is None:
            continue
        order = {s.series_id: s for s in run.series}
        series = [order[fit.series_id] for fit in run.result.series_results if fit.series_id in order]
        found, _, _ = tg_qc.series_qc(run.spec["mode"], series, run.result)
        observations.extend(found)
    observations.append(qc.observe(
        "series_dropped", len(dropped),
        message="; ".join("%s: %s" % item for item in dropped[:10]) or None))

    def payload(conn, result_id: str) -> None:
        conn.executemany(
            "INSERT INTO tempgrad_fits (result_id, fit_index, fit_kind, data_source, target_label, site) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [(result_id, row["fit_index"], row["fit_kind"], row["data_source"], row["target_label"], row["site"])
             for row in rows],
        )
        for row in rows:
            insert_params(conn, "tempgrad_params", result_id, row["fit_index"], row["entries"],
                          "tempgrad.%s" % row["fit_kind"])

    return record(ws, unit, workflow=QC_WORKFLOW, payload=payload, observations=observations,
                  thresholds=thresholds, task_id=task_id, force=force)


def stored_points(conn, result_id: str, target_label: str) -> List[Dict[str, Any]]:
    """The assembled points of one curve of a tempgrad result."""
    row = conn.execute(
        "SELECT p.param_text FROM tempgrad_fits f JOIN tempgrad_params p ON p.result_id = f.result_id "
        "AND p.fit_index = f.fit_index AND p.param_name = 'meta:points' WHERE f.result_id = ? "
        "AND f.fit_kind = ? AND f.target_label = ?", (result_id, DATA_FIT_KIND, target_label)).fetchone()
    return json.loads(row[0]) if row is not None else []


__all__ = [
    "STEP", "QC_WORKFLOW", "SOURCES", "MODES", "VIEWS", "DATA_FIT_KIND", "Curve", "TempgradInput", "FitRun",
    "series_key", "select_tempgrad", "engine_series", "run_tempgrad", "record_tempgrad", "stored_points",
]
