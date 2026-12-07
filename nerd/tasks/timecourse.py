"""The timecourse task: one timecourse result per time-axis reaction group.

Besides what :func:`nerd.steps.timecourse.select_timecourse` does, the task
ports three 0.2 selection features:

* ``done_by`` and ``rt_protocol`` keep only the samples whose value is in
  the list (case-insensitive); every other member of a group is excluded,
  so each result lists it with role ``excluded``. A group left with no
  sample is skipped.
* ``engine_options.initialize_kdeg_arrhenius`` seeds each group's kdeg from
  an Arrhenius fit of a tempgrad result: ``ln kdeg = slope / T + intercept``
  at the group's temperature (T in K) gives ``initial_log_kdeg`` and
  ``initial_kdeg``. The value names the fit: a tempgrad result ID with one
  Arrhenius fit, ``res_...:<target label>``, or a target label alone (such
  as ``nmr_k|dms``), which takes the most recent usable tempgrad result with
  that Arrhenius fit (from anyone, or from ``owner``). The seeding result is
  a use with role ``kdeg_seed``, so a refit of the seed is a new version.
* ``kdeg_seed`` (B3b) seeds kdeg the same way from a result chosen among
  the review's kdeg candidates: a timecourse result (its global kdeg), an
  nmr_kinetic_fit degradation result (its k), or a tempgrad result with an
  Arrhenius fit (as above). It is the same ``kdeg_seed`` use, so a refit
  that keeps the seed keeps its settings. Only one of ``kdeg_seed`` and
  ``initialize_kdeg_arrhenius`` may be given.
* ``missing_only`` skips groups that already have a timecourse result
  (usable, or claimed by a running task).

With no ``reaction_groups`` named, every time-axis group is tried, and a
group that cannot be selected (such as one with a sample not yet counted)
is skipped with its reason; a named group that cannot be selected is an
error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from nerd.errors import ConfigError, SelectionError
from nerd.ids import is_id
from nerd.pipeline.plugins.timecourse import qc as tc_qc
from nerd.steps import timecourse as tc
from nerd.steps.common import (
    Recorded, Unit, group_samples, mark_existing, members_by_ref, normalize_overrides, resolve_groups,
    threshold_param,
)
from nerd.steps.stores import Workspace
from nerd.store import results as R
from nerd.store import schema
from nerd.tasks.base import Skipped, StepTask, TaskRun
from nerd.specs.workflows import TimecourseOptions as TimecourseTaskOptions, as_list
from nerd.qc import observe

SEED_ROLE = "kdeg_seed"
SEED_OPTION = "initialize_kdeg_arrhenius"
ACTIVE_STATUSES = tuple(schema.USABLE_STATUSES) + ("pending", "running")


@dataclass(frozen=True)
class ArrheniusSeed:
    """An Arrhenius fit (ln k = slope / T_K + intercept) that seeds kdeg."""

    result_id: str
    target_label: str
    slope: float
    intercept: float

    def log_kdeg(self, temperature_c: float, label: str) -> float:
        temp_k = float(temperature_c) + 273.15
        if temp_k <= 0:
            raise SelectionError("Reaction group %s is at %s C, below absolute zero." % (label, temperature_c),
                                 hint="Check the group's temperature.")
        value = self.slope / temp_k + self.intercept
        if not math.isfinite(value) or not math.isfinite(math.exp(value)):
            raise SelectionError("The Arrhenius fit %s (%s) gives no finite kdeg at %s C." % (
                self.result_id, self.target_label, temperature_c), hint="Choose another fit, or set initial_kdeg.")
        return value


@dataclass(frozen=True)
class ConstantSeed:
    """A kdeg taken as it is from a timecourse or nmr_kinetic_fit result (1/s)."""

    result_id: str
    target_label: str
    kdeg: float

    def log_kdeg(self, temperature_c: float, label: str) -> float:
        return math.log(self.kdeg)


#: Timecourse kdeg sources: what ``initial_kdeg_source`` says for each seed kind.
SEED_SOURCES = {"tempgrad": "arrhenius", "timecourse": "timecourse", "nmr_kinetic_fit": "nmr"}


def _nmr_kdeg(ws: Workspace, found) -> float:
    reaction = ws.inputs.execute("SELECT reaction_type FROM nmr_reactions WHERE id = ?",
                                 (found.result.subject_id,)).fetchone()
    if reaction is None or str(reaction[0]) != "deg":
        raise SelectionError("nmr_kinetic_fit result %s is not a degradation fit, so it cannot seed kdeg."
                             % found.result.id, hint="Choose the result of a deg reaction.")
    row = found.conn.execute(
        "SELECT p.param_numeric FROM nmr_fits f JOIN nmr_params p ON p.result_id = f.result_id "
        "AND p.fit_index = f.fit_index WHERE f.result_id = ? AND p.param_name = 'k_value' "
        "AND p.param_numeric > 0 ORDER BY f.fit_index LIMIT 1", (found.result.id,)).fetchone()
    if row is None:
        raise SelectionError("nmr_kinetic_fit result %s has no k_value." % found.result.id,
                             hint="Choose a fit that converged.")
    return float(row[0])


def resolve_kdeg_seed(ws: Workspace, value: str, owner: Optional[str] = None):
    """The seed ``kdeg_seed`` names: a timecourse, nmr_kinetic_fit or tempgrad result (see the docstring)."""
    text = str(value).strip()
    result_id = text.partition(":")[0]
    if not is_id(result_id, "result"):
        raise ConfigError("kdeg_seed %r is not a result ID." % text,
                          hint="Use the res_... ID of a timecourse, nmr_kinetic_fit or tempgrad result.")
    found = ws.results.get(result_id)
    if found is None:
        raise SelectionError("kdeg_seed names %s, which is not a result of this experiment." % result_id,
                             hint="Choose one of the kdeg candidates the review lists.")
    step = found.result.step
    if step == "tempgrad":
        return resolve_seed(ws, text, owner)
    if ":" in text:
        raise ConfigError("kdeg_seed %r names a target label, which only a tempgrad result has." % text,
                          hint="Give the result ID alone.")
    if found.result.status not in schema.USABLE_STATUSES:
        raise SelectionError("Result %s is %s, so it cannot seed kdeg." % (result_id, found.result.status),
                             hint="Choose a completed result.")
    if step == "timecourse":
        kdeg = tc.group_kdeg(found.conn, result_id)
        if kdeg is None:
            raise SelectionError("Timecourse result %s has no completed global round, so it has no kdeg."
                                 % result_id, hint="Choose a result whose global fit completed.")
        return ConstantSeed(result_id, result_id, float(kdeg["kdeg"]))
    if step == "nmr_kinetic_fit":
        return ConstantSeed(result_id, result_id, _nmr_kdeg(ws, found))
    raise SelectionError("kdeg_seed names a %s result (%s), which has no kdeg." % (step, result_id),
                         hint="Choose a timecourse, nmr_kinetic_fit or tempgrad result.")


def _fit_param(conn, result_id: str, fit_index: int, name: str) -> Optional[float]:
    row = conn.execute("SELECT param_numeric FROM tempgrad_params WHERE result_id = ? AND fit_index = ? "
                       "AND param_name = ?", (result_id, fit_index, name)).fetchone()
    return float(row[0]) if row is not None and row[0] is not None else None


def resolve_seed(ws: Workspace, value: str, owner: Optional[str] = None) -> ArrheniusSeed:
    """The Arrhenius fit ``initialize_kdeg_arrhenius`` names (see the module docstring)."""
    text = str(value).strip()
    result_id, _, label = text.partition(":") if text.startswith("res_") else ("", "", text)
    candidates: List[Tuple[str, str, Any, int, str]] = []  # (created_at, result_id, conn, fit_index, label)
    if result_id:
        if not is_id(result_id, "result"):
            raise ConfigError("%s %r is not a result ID." % (SEED_OPTION, result_id),
                              hint="Use res_..., res_...:<target label>, or a target label such as nmr_k|dms.")
        found = ws.results.get(result_id)
        if found is None or found.result.step != "tempgrad":
            raise SelectionError("%s names %s, which is not a tempgrad result of this experiment." % (
                SEED_OPTION, result_id), hint="Use the ID of a tempgrad result with an Arrhenius fit.")
        if found.result.status not in schema.USABLE_STATUSES:
            raise SelectionError("Tempgrad result %s is %s, so it cannot seed kdeg." % (
                result_id, found.result.status), hint="Choose a completed result.")
        sql = "SELECT fit_index, target_label FROM tempgrad_fits WHERE result_id = ? AND fit_kind = 'arrhenius'"
        params: List[Any] = [result_id]
        if label:
            sql += " AND target_label = ?"
            params.append(label)
        rows = found.conn.execute(sql + " ORDER BY fit_index", params).fetchall()
        if len(rows) != 1:
            labels = [r[1] for r in found.conn.execute(
                "SELECT target_label FROM tempgrad_fits WHERE result_id = ? AND fit_kind = 'arrhenius'",
                (result_id,))]
            raise SelectionError("Tempgrad result %s has %s Arrhenius fit%s%s." % (
                result_id, len(rows) or "no", "" if len(rows) == 1 else "s",
                " named %s" % label if label else ""),
                hint=("Name one: %s." % ", ".join("%s:%s" % (result_id, item) for item in labels))
                if labels else "Fit the series with mode arrhenius first.")
        candidates.append((found.result.created_at, result_id, found.conn, int(rows[0][0]), str(rows[0][1])))
    else:
        if not label:
            raise ConfigError("%s is empty." % SEED_OPTION, hint="Name a tempgrad result or a target label.")
        for file_owner, _, conn in ws.results.files():
            if owner is not None and file_owner != schema.person_id(owner):
                continue
            row = conn.execute(
                "SELECT r.created_at, r.id, f.fit_index FROM results r JOIN tempgrad_fits f ON f.result_id = r.id "
                "WHERE r.step = 'tempgrad' AND r.status IN (%s) AND f.fit_kind = 'arrhenius' "
                "AND f.target_label = ? ORDER BY r.created_at DESC, r.id DESC LIMIT 1"
                % ",".join("?" for _ in schema.USABLE_STATUSES), list(schema.USABLE_STATUSES) + [label]).fetchone()
            if row is not None:
                candidates.append((str(row[0]), str(row[1]), conn, int(row[2]), label))
        if not candidates:
            raise SelectionError("No completed tempgrad result has an Arrhenius fit named %r%s." % (
                label, " by %s" % schema.person_id(owner) if owner else ""),
                hint="Fit it with tempgrad first, or name a result: res_...:<target label>.")
    _, result_id, conn, fit_index, target = max(candidates, key=lambda item: (item[0], item[1]))
    slope = _fit_param(conn, result_id, fit_index, "slope")
    intercept = _fit_param(conn, result_id, fit_index, "intercept")
    if slope is None or intercept is None:
        raise SelectionError("The Arrhenius fit %s of %s has no slope and intercept." % (target, result_id),
                             hint="Choose a fit that converged.")
    return ArrheniusSeed(result_id, target, slope, intercept)


def _group_temperature(group, members) -> Optional[float]:
    if group["temperature_c"] is not None:
        return float(group["temperature_c"])
    treated = [row for row in members if int(row["treated"])] or list(members)
    temps = {round(float(row["temperature_c"]), 6) for row in treated if row["temperature_c"] is not None}
    return temps.pop() if len(temps) == 1 else None


def _matches(value: Any, allowed: Sequence[str]) -> bool:
    return str(value or "").strip().lower() in {item.lower() for item in allowed}


class TimecourseTask(StepTask):
    workflow = "timecourse"
    step = "timecourse"
    options: TimecourseTaskOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.engine_failures = 0
        self.seed: Optional[Any] = None
        self.seed_source = "arrhenius"

    def engine_name(self) -> Optional[str]:
        return str(self.options.engine or tc.DEFAULT_ENGINE).strip().lower()

    # -- select ---------------------------------------------------------------

    def _groups(self, ws: Workspace) -> List[Any]:
        refs = as_list(self.options.reaction_groups)
        if refs:
            return resolve_groups(ws.inputs, refs, varies="time")
        rows = ws.inputs.execute(
            "SELECT g.* FROM reaction_groups g WHERE g.varies = 'time' AND EXISTS "
            "(SELECT 1 FROM reaction_group_members m WHERE m.group_id = g.id) ORDER BY g.label").fetchall()
        if not rows:
            raise SelectionError("The inputs have no time-axis reaction groups.",
                                 hint="Import samples with a time-axis reaction group first.")
        return rows

    def select(self, ws: Workspace) -> List[Unit]:
        o = self.options
        engine_options = dict(o.engine_options or {})
        seed_value = engine_options.pop(SEED_OPTION, None)
        if seed_value not in (None, "") and o.kdeg_seed:
            raise ConfigError("timecourse has both kdeg_seed and engine_options.%s." % SEED_OPTION,
                              hint="Keep one: they both seed kdeg.")
        if seed_value not in (None, ""):
            self.seed = resolve_seed(ws, str(seed_value), o.owner)
        elif o.kdeg_seed:
            self.seed = resolve_kdeg_seed(ws, o.kdeg_seed, o.owner)
            found = ws.results.get(self.seed.result_id)
            self.seed_source = SEED_SOURCES.get(found.result.step if found else "tempgrad", "arrhenius")
        named = bool(as_list(o.reaction_groups))
        groups = self._groups(ws)
        members_of = {str(g["id"]): group_samples(ws.inputs, str(g["id"])) for g in groups}
        everyone = [row for rows in members_of.values() for row in rows]
        where = "the chosen reaction groups"
        excluded = members_by_ref(everyone, as_list(o.exclude), what="exclude", where=where)
        overrides: Dict[str, str] = {}
        for ref, result_id in normalize_overrides(o.uses).items():
            sample_id = next(iter(members_by_ref(everyone, [ref], what="uses", where=where)))
            overrides[sample_id] = result_id
        outliers = as_list(o.outliers)
        outlier_sample: Dict[str, str] = {}
        for raw in outliers:
            _, sample_ref, _, _, _ = tc._parse_outlier(raw)
            outlier_sample[raw] = next(iter(members_by_ref(everyone, [sample_ref], what="Outlier %s" % raw,
                                                           where=where)))
        done_by, rt_protocol = as_list(o.done_by), as_list(o.rt_protocol)

        units: List[Unit] = []
        for group in groups:
            group_id, label = str(group["id"]), str(group["label"])
            members = members_of[group_id]
            member_ids = {str(row["id"]) for row in members}
            filtered = [row for row in members
                        if (done_by and not _matches(row["done_by"], done_by))
                        or (rt_protocol and not _matches(row["rt_protocol"], rt_protocol))]
            if filtered and len(filtered) == len(members):
                why = " and ".join(part for part in (
                    "done_by in %s" % ", ".join(done_by) if done_by else "",
                    "rt_protocol in %s" % ", ".join(rt_protocol) if rt_protocol else "") if part)
                self.skipped.append(Skipped(label, "No sample of reaction group %s has %s." % (label, why),
                                            "reaction_group", group_id))
                continue
            if o.missing_only and ws.results.latest("timecourse", "reaction_group", group_id, owner=o.owner,
                                                    statuses=ACTIVE_STATUSES) is not None:
                self.skipped.append(Skipped(label, "Reaction group %s already has a timecourse result." % label,
                                            "reaction_group", group_id))
                continue
            group_exclude = sorted(({sid for sid in excluded if sid in member_ids}
                                    | {str(row["id"]) for row in filtered}))
            group_options = dict(engine_options)
            metadata = dict(o.global_metadata or {})
            if self.seed is not None:
                temperature = _group_temperature(group, members)
                if temperature is None:
                    raise SelectionError("Reaction group %s has no single temperature, so %s cannot seed its kdeg."
                                         % (label, SEED_OPTION), hint="Give the group a temperature.")
                log_kdeg = self.seed.log_kdeg(temperature, label)
                group_options.update({"initial_log_kdeg": log_kdeg, "initial_kdeg": math.exp(log_kdeg)})
                metadata.update({"initial_log_kdeg": log_kdeg, "initial_kdeg": math.exp(log_kdeg),
                                 "initial_kdeg_source": "%s:%s" % (self.seed_source, self.seed.target_label)})
            try:
                unit = tc.select_timecourse(
                    ws, reaction_groups=[group_id],
                    results={sid: rid for sid, rid in overrides.items() if sid in member_ids},
                    exclude=group_exclude, owner=o.owner, engine=o.engine, engine_options=group_options,
                    rounds=as_list(o.rounds) or None, valtypes=as_list(o.valtype) or ["modrate"],
                    min_points=o.min_points, sites=_sites(o.sites),
                    outliers=[raw for raw in outliers if outlier_sample[raw] in member_ids
                              and tc._parse_outlier(raw)[0] in (None, group_id, label)],
                    global_metadata=metadata, notes=o.notes)[0]
            except SelectionError as exc:
                if named:
                    raise
                # With no groups named, a group that is not ready (a sample
                # not yet counted) is skipped, not the whole run.
                self.skipped.append(Skipped(label, str(exc), "reaction_group", group_id))
                continue
            if self.seed is not None:
                unit.uses = unit.uses + (R.Use("result", self.seed.result_id, SEED_ROLE),)
                unit.existing = None
                mark_existing(ws, unit)
            units.append(unit)
        if not units:
            raise SelectionError("timecourse selected no reaction groups to fit.",
                                 hint=" ".join(item.reason for item in self.skipped[:3]) or
                                 "Name time-axis reaction groups.")
        return units

    def describe(self, unit: Unit) -> Dict[str, Any]:
        data: tc.TimecourseInput = unit.data
        return {"reaction_group": data.label, "samples": len(data.counts),
                "excluded": len(unit.uses_with_role("excluded")), "sites": len(data.series),
                "initial_kdeg": data.options.get("initial_kdeg")}

    # -- run -----------------------------------------------------------------

    def run_unit(self, run: TaskRun, unit: Unit) -> Recorded:
        data: tc.TimecourseInput = unit.data
        try:
            result = tc.run_timecourse(unit)
        except Exception as exc:  # an engine failure is this group's failed result, not the task's
            self.engine_failures += 1
            return tc.record_timecourse(run.ws, unit, None, error="%s: %s" % (type(exc).__name__, exc),
                                        thresholds=run.thresholds, task_id=run.task_id, force=run.force)
        recorded = tc.record_timecourse(run.ws, unit, result, thresholds=run.thresholds, task_id=run.task_id,
                                        force=run.force)
        try:
            _, _, _, plots = tc_qc.group_qc(
                data.group_id, data.label, data.series, result,
                floor=threshold_param(run.thresholds, "r2_floor_fraction", "floor"),
                min_points_skipped=data.min_points_skipped)
            self.plots.extend(plots)
        except Exception:
            pass  # plots are a convenience of the report
        return recorded

    def task_observations(self, run: TaskRun) -> List[Dict[str, Any]]:
        return [observe("engine_failures", self.engine_failures, item="task")]


def _sites(value: Any) -> Optional[List[int]]:
    if value in (None, "", []):
        return None
    items = value if isinstance(value, (list, tuple)) else [value]
    return [int(item) for item in items]


__all__ = ["TimecourseTask", "ArrheniusSeed", "ConstantSeed", "resolve_seed", "resolve_kdeg_seed", "SEED_ROLE"]
