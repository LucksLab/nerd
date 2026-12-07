"""Quality-control checks: catalog, thresholds, evaluation and per-run files.

Each workflow reports *observations*: a named check, the value nerd observed,
and the item it describes (a reaction group, sample, reaction or series).
This module compares them with the thresholds the user configured and turns
them into :class:`~nerd.reporting.summary.QCCheck` records.

No check a task observes ships with a threshold. A check without one
reports its observed value with status ``not_configured``. Thresholds come
from two places, the later winning per check and level:

* ``[qc.<workflow>.<check>]`` tables in ``.nerd/experiment.toml`` (experiment-wide);
* a ``qc:`` mapping inside the workflow block of the YAML config.

The review checks (:data:`REVIEW_CHECKS`) are the exception (D4): the web
review computes them when it shows a result, no task observes them (so they
never change a result's status), and each has a packaged threshold in
:data:`DEFAULTS` that ``nerd lab init`` writes into ``lab.toml`` ``[qc]``.
An experiment's or the lab's ``[qc.timecourse.<check>]`` replaces it.

Each check accepts ``warn`` and/or ``fail``; a few also take a parameter that
defines what they observe (for example ``floor`` for a fraction-below-floor
check). A ``warn`` result makes the run ``completed_with_warnings``; a
``fail`` result makes it ``failed_qc``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from nerd.errors import QCError
from nerd.specs.base import suggest as _suggest
from nerd.reporting.summary import QCCheck, _json_value
from nerd.store.schema import utc_now

QC_SCHEMA_VERSION = "1.0"
QC_FILE = "qc.json"
REPORT_FILE = "report.html"
LEVELS = ("warn", "fail")


@dataclass(frozen=True)
class CheckSpec:
    """A check's identity: its direction and what it observes."""

    name: str
    comparator: str  # ">=" higher passes, "<=" lower passes
    observes: str
    params: Tuple[str, ...] = ()


def _specs(*items: CheckSpec) -> Dict[str, CheckSpec]:
    return {item.name: item for item in items}


CHECKS: Dict[str, Dict[str, CheckSpec]] = {
    "create": _specs(
        CheckSpec("group_time_points", ">=",
                  "Distinct treated reaction times in each reaction group touched by the import."),
        CheckSpec("group_untreated_controls", ">=",
                  "Untreated (treated = 0) reactions in each reaction group touched by the import."),
        CheckSpec("fastq_missing_or_empty", "<=",
                  "Local FASTQ files in the import that are missing or 0 bytes."),
    ),
    "mut_count": _specs(
        CheckSpec("read_depth_median", ">=",
                  "Median per-site read depth of each sample (mut_count_values.read_depth)."),
        CheckSpec("read_depth_min", ">=", "Minimum per-nucleotide read depth of each sample."),
        CheckSpec("zero_depth_fraction", "<=",
                  "Fraction of a sample's nucleotides with read depth 0."),
        CheckSpec("below_depth_floor_fraction", "<=",
                  "Fraction of a sample's nucleotides with read depth below `floor` "
                  "(set `floor`; without it nothing is observed).", params=("floor",)),
        CheckSpec("untreated_to_treated_rate_ratio", "<=",
                  "Median untreated mutation rate divided by median treated mutation rate "
                  "in each reaction group (modrate, latest run per sample)."),
        CheckSpec("sequence_mismatches", "<=",
                  "Profiles skipped because their sequence did not match the construct."),
        CheckSpec("samples_skipped", "<=",
                  "Requested samples whose results were not ingested."),
    ),
    "timecourse": _specs(
        CheckSpec("round_success_rate", ">=",
                  "Fraction of a group's sites fitted successfully in a per-site round."),
        CheckSpec("r2_median", ">=", "Median per-site R^2 in a per-site round."),
        CheckSpec("r2_floor_fraction", ">=",
                  "Fraction of a round's sites with R^2 >= `floor` "
                  "(set `floor`; without it nothing is observed).", params=("floor",)),
        CheckSpec("global_fit_r2", ">=", "R^2 of a round's global fit (qc:r2)."),
        CheckSpec("kdeg_rel_error", "<=",
                  "Relative error of the round's global kdeg (log_kdeg_err, the first-order "
                  "relative error of kdeg)."),
        CheckSpec("kdeg_error_missing", "<=",
                  "1 when a round produced a global kdeg without a finite error, else 0."),
        CheckSpec("kdeg_max", "<=", "Largest kdeg (global or per site) produced by a round."),
        CheckSpec("kobs_max", "<=", "Largest per-site kobs produced by a round."),
        CheckSpec("profiled_kdeg_at_bound", "<=",
                  "1 when the profiled round's log_kdeg landed on its search bound, else 0."),
        CheckSpec("sites_skipped_min_points", "<=",
                  "Sites of a group skipped because they had fewer than min_points time points."),
        CheckSpec("sites_best_before_constrained", "<=",
                  "Sites of a group whose most advanced finite-kobs fit is not the constrained "
                  "round (free or global only, or no finite kobs)."),
        CheckSpec("engine_failures", "<=", "Reaction groups whose engine run raised an error."),
        # Review checks (D4): the web review observes these, never a task.
        CheckSpec("residual_outlier_sd", "<=",
                  "Review: absolute residual of one point, in residual SDs of its group's fit; a point "
                  "past `warn` is suggested as an outlier (S4)."),
        CheckSpec("kdeg_ci95_rel", "<=",
                  "Review: half-width of the global kdeg's 95% interval relative to kdeg "
                  "(1.96 x log_kdeg_err)."),
        CheckSpec("global_sites_fraction", ">=",
                  "Review: fraction of the group's sites the global round fitted "
                  "(qc:n_sites / qc:n_sites_total)."),
        CheckSpec("global_chi2_red", "<=",
                  "Review: reduced chi-squared of the global round over the free round's pooled "
                  "residual variance (qc:chi2_red; ~1 when one kdeg fits every site)."),
        CheckSpec("kdeg_reference_fold", "<=",
                  "Review: fold difference between the global kdeg and the reference chosen as its "
                  "kdeg_seed (max(r, 1/r); 2 means outside 0.5-2x)."),
    ),
    "nmr_kinetic_fit": _specs(
        CheckSpec("fit_r2", ">=", "R^2 of each reaction's kinetic fit."),
        CheckSpec("k_rel_error", "<=", "k_error / |k_value| of each reaction's fit."),
        CheckSpec("fit_failures", "<=", "Reactions whose fit raised an error."),
        CheckSpec("missing_trace_failures", "<=",
                  "Reactions that could not be fitted because a trace file was missing."),
    ),
    "tempgrad": _specs(
        CheckSpec("fit_r2", ">=", "R^2 of each series' fit (for two-state melts, on log k)."),
        CheckSpec("ea_rel_error", "<=",
                  "Activation-energy error / |Ea| of each Arrhenius series."),
        CheckSpec("tm_outside_range_c", "<=",
                  "Degrees C by which a two-state Tm lies outside the series' measured "
                  "temperatures (0 when inside)."),
        CheckSpec("series_dropped", "<=",
                  "Series dropped before fitting (too few points or malformed input)."),
    ),
}


#: Checks the web review observes when it shows a result; no task observes them.
REVIEW_CHECKS: Dict[str, Tuple[str, ...]] = {
    "timecourse": ("residual_outlier_sd", "kdeg_ci95_rel", "global_sites_fraction", "global_chi2_red",
                   "kdeg_reference_fold"),
}

#: Packaged thresholds of the review checks (D4, the prototype's numbers).
#: ``nerd lab init`` writes them into lab.toml [qc]; a lab or experiment
#: table for the same check replaces the default.
DEFAULTS: Dict[str, Dict[str, Dict[str, float]]] = {
    "timecourse": {
        "residual_outlier_sd": {"warn": 3.0},
        "kdeg_ci95_rel": {"warn": 0.3},
        "global_sites_fraction": {"warn": 0.5},
        "global_chi2_red": {"warn": 1.5},
        "kdeg_reference_fold": {"warn": 2.0},
    },
}

#: Defaults that stand in until someone supplies a real number, with why.
PLACEHOLDERS: Dict[Tuple[str, str], str] = {
    ("timecourse", "residual_outlier_sd"): (
        "Placeholder: 3 residual SDs stands in until Edric supplies the outlier threshold; revise it here."),
}


def default_levels(workflow: str, check: str) -> Dict[str, float]:
    """The packaged threshold levels of a check (empty for a check without one)."""
    return dict(DEFAULTS.get(workflow, {}).get(check, {}))


#: 0.2 workflow names of a ``[qc]`` table, and the 0.3 name to use.
RENAMED_WORKFLOWS = {"probe_timecourse": "timecourse", "tempgrad_fit": "tempgrad"}


class QCConfigError(QCError):
    """A malformed QC threshold table."""


def observe(name: str, observed: Any, *, item: Optional[str] = None,
            entity: Any = None,
            message: Optional[str] = None,
            comparator: Optional[str] = None) -> Dict[str, Any]:
    """Build one observation a task returns under ``checks``.

    ``comparator`` is only needed for checks outside the catalog (third-party
    workflows); catalog checks always use their declared direction.
    """
    if isinstance(observed, float) and not math.isfinite(observed):
        observed = None
    payload: Dict[str, Any] = {"name": name, "observed": observed, "item": item}
    if entity is not None:
        # One (kind, key) pair, or a list of them when a check describes
        # several entities (a tempgrad series spanning reaction groups).
        pairs = entity if isinstance(entity, list) else [entity]
        payload["entities"] = [[str(kind), str(key)] for kind, key in pairs]
    if message:
        payload["message"] = message
    if comparator:
        payload["comparator"] = comparator
    return payload


def validate_block(workflow: str, block: Any, where: str) -> Dict[str, Dict[str, float]]:
    """Check one workflow's threshold mapping and return a normalized copy."""
    if block in (None, {}):
        return {}
    if not isinstance(block, Mapping):
        raise QCConfigError("%s must be a mapping of check name to {warn, fail}." % where)
    catalog = CHECKS.get(workflow, {})
    normalized: Dict[str, Dict[str, float]] = {}
    for name, levels in block.items():
        name = str(name)
        spec = catalog.get(name)
        if spec is None and workflow not in CHECKS:
            # A third-party workflow without a catalog: accept its names.
            spec = CheckSpec(name, ">=", "")
        if spec is None:
            raise QCConfigError(
                "%s has unknown check %r for %s.%s Known checks: %s." % (
                    where, name, workflow, _suggest(name, catalog), ", ".join(sorted(catalog)),
                )
            )
        if not isinstance(levels, Mapping):
            raise QCConfigError("%s.%s must be a mapping with warn and/or fail." % (where, name))
        allowed = set(LEVELS) | set(spec.params)
        entry: Dict[str, float] = {}
        for key, value in levels.items():
            if key not in allowed:
                raise QCConfigError("%s.%s has unknown key %r; allowed: %s." % (
                    where, name, key, ", ".join(sorted(allowed))))
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)):
                raise QCConfigError("%s.%s.%s must be a number." % (where, name, key))
            entry[str(key)] = float(value)
        normalized[name] = entry
    return normalized


def validate_project_qc(table: Any, where: str = "experiment.toml [qc]") -> Dict[str, Dict[str, Dict[str, float]]]:
    """Validate the whole ``[qc]`` table: workflow -> check -> levels."""
    if table in (None, {}):
        return {}
    if not isinstance(table, Mapping):
        raise QCConfigError("%s must be a table of workflows." % where)
    result: Dict[str, Dict[str, Dict[str, float]]] = {}
    for workflow, block in table.items():
        if workflow in RENAMED_WORKFLOWS:
            raise QCConfigError("%s.%s: `%s` was renamed `%s`." % (
                where, workflow, workflow, RENAMED_WORKFLOWS[workflow]))
        if workflow not in CHECKS:
            raise QCConfigError("%s has unknown workflow %r.%s" % (
                where, workflow, _suggest(str(workflow), CHECKS)))
        result[str(workflow)] = validate_block(str(workflow), block, "%s.%s" % (where, workflow))
    return result


def thresholds_for(cfg: Mapping[str, Any], workflow: str) -> Dict[str, Dict[str, float]]:
    """Merge experiment-wide and per-workflow thresholds for ``workflow``."""
    merged: Dict[str, Dict[str, float]] = {}
    project_level = cfg.get("qc") if isinstance(cfg, Mapping) else None
    if isinstance(project_level, Mapping):
        block = validate_block(workflow, project_level.get(workflow), "qc.%s" % workflow)
        for name, levels in block.items():
            merged.setdefault(name, {}).update(levels)
    workflow_block = cfg.get(workflow) if isinstance(cfg, Mapping) else None
    if isinstance(workflow_block, Mapping):
        block = validate_block(workflow, workflow_block.get("qc"), "%s.qc" % workflow)
        for name, levels in block.items():
            merged.setdefault(name, {}).update(levels)
    return merged


def evaluate(workflow: str, observations: Sequence[Mapping[str, Any]],
             thresholds: Mapping[str, Mapping[str, float]]) -> List[QCCheck]:
    """Compare observations with thresholds; unknown names are kept as-is."""
    catalog = CHECKS.get(workflow, {})
    checks: List[QCCheck] = []
    for obs in observations:
        name = str(obs["name"])
        spec = catalog.get(name)
        comparator = spec.comparator if spec else str(obs.get("comparator") or ">=")
        levels = {key: float(value) for key, value in (thresholds.get(name) or {}).items()
                  if key in LEVELS}
        observed = obs.get("observed")
        message = obs.get("message")
        if not levels:
            status = "not_configured"
        elif observed is None:
            status = "warn"
            message = message or "No value could be observed, so the threshold cannot be met."
        else:
            value = float(observed)

            def breaks(limit: float) -> bool:
                return value < limit if comparator == ">=" else value > limit

            if "fail" in levels and breaks(levels["fail"]):
                status = "fail"
            elif "warn" in levels and breaks(levels["warn"]):
                status = "warn"
            else:
                status = "pass"
        checks.append(QCCheck(
            name=name, status=status, observed=observed,
            threshold=levels or None, comparator=comparator,
            item=obs.get("item"), message=message,
        ))
    return checks


def combine_status(base: str, checks: Sequence[QCCheck]) -> str:
    """Fold QC results into a run status (failures outrank QC, QC outranks success)."""
    if base not in {"completed", "partial_success"}:
        return base
    statuses = {check.status for check in checks}
    if "fail" in statuses:
        return "failed_qc"
    if base == "partial_success":
        return base
    if "warn" in statuses:
        return "completed_with_warnings"
    return base


_RANK = {"pass": 0, "not_configured": 0, "warn": 1, "fail": 2}


def entity_statuses(observations: Sequence[Mapping[str, Any]], checks: Sequence[QCCheck],
                    entities: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Attach a pass/warn/fail QC status to each entity a run touched."""
    result: Dict[str, Dict[str, Dict[str, Any]]] = {
        kind: {str(key): dict(value) for key, value in items.items()}
        for kind, items in (entities or {}).items()
    }
    for obs, check in zip(observations, checks):
        for kind, key in obs.get("entities") or []:
            record = result.setdefault(str(kind), {}).setdefault(str(key), {})
            current = record.get("qc_status", "pass")
            if _RANK.get(check.status, 0) > _RANK.get(current, 0):
                current = check.status
            record["qc_status"] = current
    for items in result.values():
        for record in items.values():
            if record.get("failed"):
                record["qc_status"] = "fail"
            record.setdefault("qc_status", "pass")
    return result


def write_run_files(summary: Any, run_dir: Path, *,
                    thresholds: Mapping[str, Any], observations: Sequence[Mapping[str, Any]],
                    distributions: Optional[Mapping[str, Any]] = None,
                    entities: Optional[Mapping[str, Any]] = None,
                    plots: Optional[Sequence[Mapping[str, Any]]] = None) -> Tuple[Path, Path]:
    """Write ``qc.json`` and ``report.html`` into the run directory."""
    from nerd.reporting.html import render_report

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": QC_SCHEMA_VERSION,
        "workflow": summary.workflow,
        "task_id": summary.task_id,
        "label": summary.label,
        "status": summary.status,
        "generated_at": utc_now(),
        "thresholds": dict(thresholds),
        "checks": [check.to_dict() for check in summary.checks],
        "counts": dict(summary.counts),
        "distributions": dict(distributions or {}),
        "entities": entity_statuses(observations, summary.checks, entities or {}),
    }
    qc_path = run_dir / QC_FILE
    qc_path.write_text(json.dumps(_json_value(payload), indent=2, sort_keys=True,
                                  ensure_ascii=False) + "\n", encoding="utf-8")
    report_path = run_dir / REPORT_FILE
    report_path.write_text(render_report(summary, plots or []), encoding="utf-8")
    return qc_path, report_path


def load_qc_file(path: Any, task_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Read a task's qc.json, if it is still on disk and still the task's own."""
    if not path:
        return None
    path = Path(str(path))
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    # A rerun with the same config reuses the run directory; ignore a file
    # that a later task overwrote.
    if task_id is not None and payload.get("task_id") not in (None, task_id):
        return None
    payload["_path"] = str(path)
    return payload


def checks_from_payload(payload: Optional[Mapping[str, Any]]) -> List[QCCheck]:
    if not payload:
        return []
    fields = ("name", "status", "observed", "threshold", "comparator", "item", "message")
    return [QCCheck(**{key: item.get(key) for key in fields}) for item in payload.get("checks") or []]


def median(values: Sequence[float]) -> Optional[float]:
    data = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not data:
        return None
    mid = len(data) // 2
    return data[mid] if len(data) % 2 else (data[mid - 1] + data[mid]) / 2.0


def finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def catalog_markdown() -> str:
    """Render the check catalog (used to keep docs in step with code)."""
    lines = []
    for workflow, specs in CHECKS.items():
        lines.append("### %s\n" % workflow)
        lines.append("| Check | Passes when | Observes |")
        lines.append("|---|---|---|")
        for spec in specs.values():
            extra = " Parameter: %s." % ", ".join("`%s`" % p for p in spec.params) if spec.params else ""
            default = default_levels(workflow, spec.name)
            if default:
                extra += " Default: %s." % ", ".join("%s %g" % item for item in sorted(default.items()))
            lines.append("| `%s` | observed %s threshold | %s%s |" % (
                spec.name, spec.comparator, spec.observes, extra))
        lines.append("")
    return "\n".join(lines)
