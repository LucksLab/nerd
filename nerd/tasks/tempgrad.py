"""The tempgrad task: one tempgrad result per temperature series.

Name the series' members (``reaction_groups`` or ``nmr_reactions``) and the
task makes that one series. Name none, and ``filters`` choose: every
candidate that matches and has a usable upstream result becomes a point,
and candidates that share their conditions form one series, so one task can
make several results (0.2's ``group_by``, now always every condition):

* ``nmr``: reactions of ``reaction_type`` (required), with optional
  ``substrate`` (the reaction's substrate; ``none`` for degradation) and
  ``buffer``; a series shares substrate and its concentration, buffer,
  probe and its concentration, and additives;
* ``timecourse``: time-axis groups with a usable timecourse result, with
  optional ``construct``, ``buffer``, ``probe``, ``probe_concentration``,
  ``rt_protocol`` and ``done_by``; a series shares construct, buffer, probe
  and its concentration, RT protocol and additives;
* ``endpoint``: each temperature-axis group matching the same filters is
  its own series.

``temperature_min`` and ``temperature_max`` bound the points. A series
needs two temperatures or more; one with fewer is skipped and reported.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from nerd import ids
from nerd.errors import ConfigError, SelectionError
from nerd.pipeline.plugins.tempgrad import qc as tg_qc
from nerd.steps import tempgrad as tg
from nerd.steps.common import (
    Recorded, Unit, group_samples, normalize_overrides, resolve_groups, sample_additives,
)
from nerd.steps.stores import Workspace
from nerd.store import schema
from nerd.tasks.base import Skipped, StepTask, TaskRun
from nerd.specs.base import suggest
from nerd.specs.workflows import TempgradFilters, TempgradOptions as TempgradTaskOptions, as_list


def _lookup(ws: Workspace, table: str, kind: str, text: str, columns: Sequence[str]) -> str:
    """An ID of a registry row from its ID or one of ``columns`` (an exact match, else ignoring case)."""
    value = str(text).strip()
    if ids.is_id(value, kind):
        return value
    what = kind.replace("_", " ")
    for template in ("%s = ?", "LOWER(%s) = LOWER(?)"):
        where = " OR ".join(template % column for column in columns)
        found = sorted({str(row[0]) for row in ws.inputs.execute(
            "SELECT id FROM %s WHERE %s" % (table, where), [value] * len(columns))})
        if len(found) == 1:
            return found[0]
        if found:
            raise SelectionError("%r names %d %ss in the inputs: %s." % (value, len(found), what, ", ".join(found)),
                                 hint="Use the %s's ID." % what)
    names = sorted({str(row[0]) for row in ws.inputs.execute(
        "SELECT %s FROM %s" % (columns[0], table)) if row[0] is not None})
    shown = ", ".join(names[:8]) + (", ..." if len(names) > 8 else "")
    raise SelectionError("No %s %r in the inputs.%s" % (what, value, suggest(value, names)),
                         hint="Known %ss: %s." % (what, shown or "none"))


def _in_range(temperature: float, f: TempgradFilters) -> bool:
    if f.temperature_min is not None and temperature < float(f.temperature_min) - 1e-9:
        return False
    if f.temperature_max is not None and temperature > float(f.temperature_max) + 1e-9:
        return False
    return True


def _close(a: Any, b: Any) -> bool:
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))


class TempgradTask(StepTask):
    workflow = "tempgrad"
    step = "tempgrad"
    options: TempgradTaskOptions

    def engine_name(self) -> Optional[str]:
        engines = sorted({str(spec.get("engine") or tg.DEFAULT_ENGINES.get(str(spec.get("mode")), ""))
                          for spec in self.options.fit_specs()})
        return ",".join(item for item in engines if item) or None

    # -- select ---------------------------------------------------------------

    def select(self, ws: Workspace) -> List[Unit]:
        o = self.options
        f = o.filters or TempgradFilters()
        source = o.source
        common = {
            "source": source, "fits": o.fit_specs(), "owner": o.owner, "metadata": o.metadata,
            "valtypes": as_list(f.valtypes) or ["modrate"], "fit_kind": f.fit_kind,
            "min_points": int(f.min_points) if f.min_points is not None else 3,
            "sites": [int(s) for s in (f.sites if isinstance(f.sites, list) else [f.sites])] if f.sites else None,
        }
        overrides = normalize_overrides(o.uses)
        if source == "nmr":
            series = [as_list(o.nmr_reactions)] if o.nmr_reactions else self._nmr_series(ws, f)
            refs_key = "nmr_reactions"
        else:
            named = as_list(o.reaction_groups)
            if named:
                series = [named] if source == "timecourse" else [[ref] for ref in named]
            elif source == "timecourse":
                series = self._timecourse_series(ws, f)
            else:
                series = self._endpoint_series(ws, f)
            refs_key = "reaction_groups"
        explicit = bool(o.nmr_reactions or o.reaction_groups)
        if not series:
            raise SelectionError("tempgrad selected no series.",
                                 hint=" ".join(item.reason for item in self.skipped[:3]) or
                                 "Name the groups or reactions, or loosen the filters.")
        used_keys: set = set()
        units: List[Unit] = []
        for refs in series:
            own = self._overrides_for(ws, source, refs, overrides)
            used_keys.update(own)
            try:
                unit = tg.select_tempgrad(ws, **{refs_key: refs}, results=own,
                                          exclude=as_list(o.exclude), **common)
            except SelectionError as exc:
                if explicit:
                    raise
                self.skipped.append(Skipped(", ".join(refs), str(exc)))
                continue
            units.append(unit)
        unknown = sorted(set(overrides) - used_keys)
        if unknown:
            raise SelectionError("uses names %s, which is in no series." % ", ".join(unknown),
                                 hint="Map the series' groups, reactions or samples to result IDs.")
        if not units:
            raise SelectionError("tempgrad selected no series it could assemble.",
                                 hint=" ".join(item.reason for item in self.skipped[:3]))
        return units

    def _overrides_for(self, ws: Workspace, source: str, refs: Sequence[str],
                       overrides: Mapping[str, str]) -> Dict[str, str]:
        """The ``uses`` entries that name a member of this series."""
        if not overrides:
            return {}
        names: set = set(refs)
        if source == "nmr":
            for ref in refs:
                row = ws.inputs.execute("SELECT id, kinetic_data_dir FROM nmr_reactions WHERE id = ? OR "
                                        "kinetic_data_dir = ? OR kinetic_data_dir LIKE ?",
                                        (ref, ref, "%/" + str(ref))).fetchone()
                if row is not None:
                    names.update({str(row[0]), str(row[1])})
        else:
            for group in resolve_groups(ws.inputs, refs):
                names.update({str(group["id"]), str(group["label"])})
                if source == "endpoint":
                    for row in group_samples(ws.inputs, str(group["id"])):
                        names.update({str(row["id"]), str(row["sample_name"])})
        return {key: value for key, value in overrides.items() if key in names}

    def _has_result(self, ws: Workspace, step: str, kind: str, subject_id: str) -> bool:
        return ws.results.latest(step, kind, subject_id, owner=self.options.owner) is not None

    def _nmr_series(self, ws: Workspace, f: TempgradFilters) -> List[List[str]]:
        if not f.reaction_type:
            raise ConfigError("An nmr tempgrad needs nmr_reactions or filters.reaction_type.",
                              hint="For example filters: {reaction_type: deg}.")
        sql, params = "SELECT * FROM nmr_reactions WHERE reaction_type = ?", [str(f.reaction_type)]
        if f.substrate:
            sql += " AND substrate = ?"
            params.append(str(f.substrate))
        if f.buffer:
            sql += " AND buffer_id = ?"
            params.append(_lookup(ws, "buffers", "buffer", f.buffer, ("name", "disp_name")))
        rows = ws.inputs.execute(sql + " ORDER BY temperature_c, replicate, id", params).fetchall()
        if not rows:
            raise SelectionError("No NMR reactions match reaction_type %s%s%s." % (
                f.reaction_type, ", substrate %s" % f.substrate if f.substrate else "",
                ", buffer %s" % f.buffer if f.buffer else ""),
                hint="Check the filters against the NMR reactions in the inputs (deg reactions have substrate none).")
        series: Dict[Tuple[Any, ...], List[Any]] = {}
        for row in rows:
            label = str(row["kinetic_data_dir"])
            if not _in_range(float(row["temperature_c"]), f):
                continue
            if not self._has_result(ws, "nmr_kinetic_fit", "nmr_reaction", str(row["id"])):
                self.skipped.append(Skipped(label, "NMR reaction %s has no completed nmr_kinetic_fit result." % label,
                                            "nmr_reaction", str(row["id"])))
                continue
            additives = tuple(tuple(r) for r in ws.inputs.execute(
                "SELECT additive_id, concentration, unit FROM nmr_reaction_additives WHERE nmr_reaction_id = ? "
                "ORDER BY additive_id", (str(row["id"]),)))
            key = (row["substrate"], round(float(row["substrate_concentration_m"]), 12), row["buffer_id"],
                   row["probe_id"], round(float(row["probe_concentration_m"]), 12), additives)
            series.setdefault(key, []).append(row)
        return self._enough_temperatures(series, lambda r: str(r["id"]), lambda r: float(r["temperature_c"]))

    def _enough_temperatures(self, series: Mapping[Tuple[Any, ...], List[Any]], ref_of, temperature_of
                             ) -> List[List[str]]:
        chosen = []
        for rows in series.values():
            temps = {round(temperature_of(r), 6) for r in rows}
            if len(temps) < 2:
                self.skipped.append(Skipped(", ".join(ref_of(r) for r in rows),
                                            "Only one temperature (%s C) has these conditions; a series needs two."
                                            % tg.fmt_number(temps.pop())))
                continue
            chosen.append([ref_of(r) for r in rows])
        return chosen

    def _group_matches(self, ws: Workspace, group, f: TempgradFilters) -> Tuple[Optional[Tuple[Any, ...]],
                                                                                Optional[float], Optional[str]]:
        """(conditions key, temperature, why not) of a group against the filters."""
        members = group_samples(ws.inputs, str(group["id"]))
        treated = [row for row in members if int(row["treated"])] or members
        if not treated:
            return None, None, "it has no samples"
        def one(column: str) -> Any:
            values = {row[column] for row in treated}
            return values.pop() if len(values) == 1 else None
        construct, buffer_id, probe_id = one("construct_id"), one("buffer_id"), one("probe_id")
        conc, rt = one("probe_concentration_m"), one("rt_protocol")
        additives = {sample_additives(ws.inputs, str(row["id"])) for row in treated}
        if None in (construct, buffer_id, probe_id, conc, rt) or len(additives) != 1:
            return None, None, "its samples differ in their conditions"
        temperature = group["temperature_c"]
        if temperature is None:
            temps = {round(float(row["temperature_c"]), 6) for row in treated}
            temperature = temps.pop() if len(temps) == 1 else None
        if f.construct:
            wanted = {_lookup(ws, "constructs", "construct", c, ("disp_name", "name")) for c in as_list(f.construct)}
            if construct not in wanted:
                return None, None, "construct differs"
        if f.buffer and buffer_id != _lookup(ws, "buffers", "buffer", f.buffer, ("name", "disp_name")):
            return None, None, "buffer differs"
        if f.probe and probe_id != _lookup(ws, "probes", "probe", f.probe, ("name", "disp_name")):
            return None, None, "probe differs"
        if f.probe_concentration is not None and not _close(conc, f.probe_concentration):
            return None, None, "probe concentration differs"
        if f.rt_protocol and str(rt).lower() != str(f.rt_protocol).lower():
            return None, None, "RT protocol differs"
        if f.done_by:
            allowed = {item.lower() for item in as_list(f.done_by)}
            if any(str(row["done_by"] or "").lower() not in allowed for row in treated):
                return None, None, "done_by differs"
        if group["varies"] == "time" and (temperature is None or not _in_range(float(temperature), f)):
            return None, None, "temperature out of range"
        key = (construct, buffer_id, probe_id, round(float(conc), 12), rt, tuple(additives.pop()))
        return key, (float(temperature) if temperature is not None else None), None

    def _timecourse_series(self, ws: Workspace, f: TempgradFilters) -> List[List[str]]:
        groups = ws.inputs.execute("SELECT * FROM reaction_groups WHERE varies = 'time' ORDER BY label").fetchall()
        series: Dict[Tuple[Any, ...], List[Tuple[str, float]]] = {}
        for group in groups:
            key, temperature, why = self._group_matches(ws, group, f)
            if key is None:
                continue  # not a candidate; filters left it out
            label = str(group["label"])
            if not self._has_result(ws, "timecourse", "reaction_group", str(group["id"])):
                self.skipped.append(Skipped(label, "Reaction group %s has no completed timecourse result." % label,
                                            "reaction_group", str(group["id"])))
                continue
            series.setdefault(key, []).append((label, float(temperature)))
        return self._enough_temperatures(series, lambda item: item[0], lambda item: item[1])

    def _endpoint_series(self, ws: Workspace, f: TempgradFilters) -> List[List[str]]:
        groups = ws.inputs.execute(
            "SELECT * FROM reaction_groups WHERE varies = 'temperature' ORDER BY label").fetchall()
        chosen = []
        for group in groups:
            key, _, why = self._group_matches(ws, group, f)
            if key is not None:
                chosen.append([str(group["label"])])
        return chosen

    def describe(self, unit: Unit) -> Dict[str, Any]:
        data: tg.TempgradInput = unit.data
        return {"series": data.series_key, "points": len(unit.uses),
                "curves": len(data.curves), "fits": [spec["mode"] for spec in data.fits]}

    # -- run -----------------------------------------------------------------

    def run_unit(self, run: TaskRun, unit: Unit) -> Recorded:
        try:
            runs = tg.run_tempgrad(unit)
        except Exception as exc:  # an engine failure is this series' failed result
            return tg.record_tempgrad(run.ws, unit, None, error="%s: %s" % (type(exc).__name__, exc),
                                      thresholds=run.thresholds, task_id=run.task_id, force=run.force)
        recorded = tg.record_tempgrad(run.ws, unit, runs, thresholds=run.thresholds, task_id=run.task_id,
                                      force=run.force)
        for fit_run in runs:
            if fit_run.result is None:
                continue
            try:
                order = {s.series_id: s for s in fit_run.series}
                series = [order[fit.series_id] for fit in fit_run.result.series_results if fit.series_id in order]
                _, _, plots = tg_qc.series_qc(fit_run.spec["mode"], series, fit_run.result)
                self.plots.extend(plots)
            except Exception:
                pass  # plots are a convenience of the report
        return recorded


__all__ = ["TempgradTask"]
