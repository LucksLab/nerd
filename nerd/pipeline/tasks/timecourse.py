"""
Task for running probe timecourse fitting engines.
"""

from __future__ import annotations

import copy
import json
import math
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from nerd import qc
from nerd.errors import ConfigError, SelectionError
from nerd.db import api as db_api
from nerd.pipeline.plugins.timecourse import (
    NucleotideSeries,
    TimecourseRequest,
    TimecourseResult,
    available_timecourse_engines,
    load_timecourse_engine,
    ROUND_CONSTRAINED,
    ROUND_FREE,
    ROUND_GLOBAL,
    ROUND_GLOBAL_PROFILED,
)
from nerd.pipeline.tasks.base import Selection, NoWorkPerformedError, Task, TaskContext, TaskScope, TaskScopeMember, WorkUnit
from nerd.reporting.summary import TaskIssue
from nerd.utils.logging import get_logger

log = get_logger(__name__)


class ProbeTimecourseTask(Task):
    """
    Execute a configured timecourse engine for one or more reaction groups.
    """

    name = "probe_timecourse"
    scope_kind = "rg_batch"

    _DEFAULT_ROUNDS: Tuple[str, ...] = (ROUND_FREE, ROUND_GLOBAL, ROUND_CONSTRAINED)

    def prepare(self, cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if self.name not in cfg:
            raise ValueError(f"Configuration must contain a '{self.name}' section.")

        block = dict(cfg[self.name])
        block["engine"] = str(block.get("engine") or "python_baseline")
        engines = available_timecourse_engines()
        engine_cls = engines.get(block["engine"].strip().lower())
        if engine_cls is not None and not getattr(engine_cls, "available", True):
            usable = sorted(name for name, cls in engines.items() if getattr(cls, "available", True))
            raise ValueError(
                "engine '%s' is not implemented yet; available: %s"
                % (block["engine"], ", ".join(usable))
            )

        rounds_raw = block.get("rounds")
        if not rounds_raw:
            rounds = list(self._DEFAULT_ROUNDS)
        elif isinstance(rounds_raw, (list, tuple)):
            rounds = [str(r) for r in rounds_raw if r is not None]
        else:
            rounds = [str(rounds_raw)]
        if not rounds:
            raise ValueError("At least one round must be specified for probe_timecourse.")
        block["rounds"] = rounds

        engine_options = block.get("engine_options")
        block["engine_options"] = dict(engine_options or {})

        global_metadata = block.get("global_metadata")
        block["global_metadata"] = dict(global_metadata or {})

        rg_inputs = block.get("reaction_groups")
        if not rg_inputs and not block.get("missing_only"):
            raise ConfigError("probe_timecourse requires reaction_groups or missing_only: true.")
        sources = rg_inputs if isinstance(rg_inputs, (list, tuple, set)) else [rg_inputs]
        block["rg_ids"] = list(dict.fromkeys(
            raw for raw in sources if raw not in (None, "")
        ))
        block["_groups_resolved"] = False

        block["overwrite"] = bool(block.get("overwrite", False))

        valtype_cfg = block.get("valtype")
        if isinstance(valtype_cfg, (list, tuple, set)):
            valtypes = [str(v) for v in valtype_cfg if v not in (None, "")]
        elif valtype_cfg in (None, ""):
            valtypes = ["modrate"]
        else:
            valtypes = [str(valtype_cfg)]
        if not valtypes:
            raise ValueError("probe_timecourse requires at least one valtype.")
        block["valtypes"] = valtypes
        block["valtype"] = valtypes[0] if len(valtypes) == 1 else list(valtypes)

        fmod_run_id = block.get("fmod_run_id")
        block["fmod_run_id"] = int(fmod_run_id) if fmod_run_id not in (None, "") else None

        nt_ids = block.get("nt_ids")
        if nt_ids:
            if not isinstance(nt_ids, (list, tuple, set)):
                nt_ids = [nt_ids]
            normalized: List[int] = []
            for raw in nt_ids:
                if raw in (None, ""):
                    continue
                try:
                    normalized.append(int(raw))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid nt_id '{raw}' in probe_timecourse config.") from exc
            block["nt_ids"] = normalized
        else:
            block["nt_ids"] = []

        min_points = block.get("min_points")
        block["min_points"] = int(min_points) if min_points not in (None, "") else 3

        include_dropped = block.get("include_dropped_samples")
        if include_dropped in (None, ""):
            block["include_dropped_samples"] = False
        else:
            block["include_dropped_samples"] = bool(include_dropped)

        done_by_cfg = block.get("done_by")
        if done_by_cfg in (None, "", False):
            block["done_by"] = []
        elif isinstance(done_by_cfg, (list, tuple, set)):
            done_by_norm = []
            for raw in done_by_cfg:
                if raw in (None, ""):
                    continue
                done_by_norm.append(str(raw).strip())
            block["done_by"] = [val for val in done_by_norm if val]
        else:
            done_by_val = str(done_by_cfg).strip()
            block["done_by"] = [done_by_val] if done_by_val else []

        rt_cfg = block.get("rt_protocol")
        if rt_cfg in (None, "", False):
            block["rt_protocol"] = []
        elif isinstance(rt_cfg, (list, tuple, set)):
            rt_norm: List[str] = []
            for item in rt_cfg:
                if item in (None, ""):
                    continue
                rt_norm.append(str(item).strip().lower())
            block["rt_protocol"] = [val for val in rt_norm if val]
        else:
            block["rt_protocol"] = [str(rt_cfg).strip().lower()]

        outliers_cfg = block.get("outliers") or []
        parsed_outliers: List[Dict[str, Any]] = []
        if isinstance(outliers_cfg, str):
            outliers_cfg = [outliers_cfg]
        if isinstance(outliers_cfg, (list, tuple, set)):
            for raw in outliers_cfg:
                if raw in (None, ""):
                    continue
                parts = str(raw).split(":")
                if len(parts) != 4:
                    raise ValueError(
                        f"Invalid outlier specification '{raw}'. Expected format 'rg_id:sample_name:site_base:valtype'."
                    )
                rg_part, sample_name, site_base, valtype = parts
                try:
                    rg_value = int(rg_part)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid rg_id '{rg_part}' in outlier spec '{raw}'.") from exc
                if "_" not in site_base:
                    raise ValueError(
                        f"Invalid site_base '{site_base}' in outlier spec '{raw}'. Expected '<site>_<base>'."
                    )
                site_str, base_str = site_base.split("_", 1)
                try:
                    site_value = int(site_str)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid site '{site_str}' in outlier spec '{raw}'.") from exc
                base_value = base_str.strip().upper()
                if base_value == "":
                    raise ValueError(f"Empty base in outlier spec '{raw}'.")
                parsed_outliers.append(
                    {
                        "rg_id": rg_value,
                        "sample_name": sample_name,
                        "site": site_value,
                        "base": base_value,
                        "valtype": str(valtype).strip(),
                        "original": str(raw),
                    }
                )
        else:
            raise TypeError("outliers config must be a list of 'rg_id:sample:site_base:valtype' strings.")
        block["outliers"] = parsed_outliers

        block["_scope_cache"] = None  # placeholder populated in resolve_scope
        return block, {}

    def _resolve_groups(self, ctx: TaskContext, inputs: Dict[str, Any]) -> List[int]:
        if inputs.get("_groups_resolved"):
            return list(inputs["rg_ids"])
        requested = inputs.get("rg_ids") or []
        ids: List[int] = []
        for value in requested:
            row = ctx.db.execute(
                "SELECT rg_id FROM probe_reaction_groups WHERE rg_label = ?", (str(value),)
            ).fetchone() if not isinstance(value, int) else None
            if row is None:
                try:
                    row = ctx.db.execute(
                        "SELECT rg_id FROM probe_reaction_groups WHERE rg_id = ?", (int(value),)
                    ).fetchone()
                except (ValueError, TypeError):
                    pass
            if row is None:
                raise SelectionError("Reaction group %r not found in database." % value)
            ids.append(int(row["rg_id"]))
        if inputs.get("missing_only"):
            pending = {int(row["rg_id"]) for row in ctx.db.execute("""
                SELECT rg.rg_id FROM probe_reaction_groups rg
                WHERE NOT EXISTS (
                    SELECT 1 FROM probe_tc_fit_runs fit WHERE fit.rg_id = rg.rg_id
                ) AND EXISTS (
                    SELECT 1 FROM probe_reactions pr
                    JOIN sequencing_samples ss ON ss.id = pr.s_id
                    JOIN probe_fmod_values fv ON fv.rxn_id = pr.id
                    WHERE pr.rg_id = rg.rg_id AND (? OR ss.to_drop = 0)
                )
                ORDER BY rg.rg_id
            """, (bool(inputs.get("include_dropped_samples")),)).fetchall()}
            ids = [rg for rg in ids if rg in pending] if requested else sorted(pending)
        ids = list(dict.fromkeys(ids))
        if not ids:
            raise SelectionError("No eligible reaction groups without existing probe_timecourse fits."
                                 if inputs.get("missing_only") else "No reaction groups selected.")
        inputs["rg_ids"] = ids
        inputs["_groups_resolved"] = True
        return ids

    def plan(self, ctx, inputs, params) -> Selection:
        """Reaction groups, and the sites and points each would fit."""
        probe = dict(inputs)
        probe["_groups_resolved"] = False
        groups = self._resolve_groups(ctx, probe)
        rows = []
        sites = 0
        points = 0
        for rg_id in groups:
            n_sites = n_points = 0
            for valtype in probe.get("valtypes") or ["modrate"]:
                series, _ = self._load_rg_dataset(
                    ctx.db, rg_id, valtype=valtype, min_points=int(probe.get("min_points") or 3),
                    nt_filter=probe.get("nt_ids") or [], preferred_fmod_run=probe.get("fmod_run_id"),
                    done_by=probe.get("done_by") or [], rt_protocols=probe.get("rt_protocol") or [],
                    include_dropped=bool(probe.get("include_dropped_samples")),
                )
                n_sites += len(series)
                n_points += sum(len(item.timepoints) for item in series)
            sites += n_sites
            points += n_points
            rows.append("%s (rg_id %s): %d sites, %d points" % (
                self._rg_label(ctx.db, rg_id), rg_id, n_sites, n_points))
        selection = Selection(workflow=self.name, items={"reaction_groups": rows})
        selection.details.update({"engine": probe.get("engine"), "rounds": ", ".join(probe["rounds"]),
                                  "sites": sites, "points": points})
        return selection

    def input_fingerprint(self, db, inputs) -> Optional[str]:
        """fmod values (with run ids, times and drop flags) of the selected groups.

        ``missing_only`` is ignored here: fitting a group removes it from the
        missing set but does not change its data, so an identical rerun is
        still a cache hit.
        """
        from types import SimpleNamespace
        from nerd.utils.hashing import Fingerprint

        probe = dict(inputs)
        probe["missing_only"] = False
        probe["_groups_resolved"] = False
        if probe.get("rg_ids"):
            rg_ids = self._resolve_groups(SimpleNamespace(db=db), probe)
        else:
            rg_ids = [int(row[0]) for row in db.execute(
                "SELECT rg_id FROM probe_reaction_groups ORDER BY rg_id").fetchall()]
        fingerprint = Fingerprint("probe_timecourse")
        for rg_id in rg_ids:
            fingerprint.add("rg", rg_id)
            fingerprint.add_rows(db.execute(
                """
                SELECT fv.id, fv.fmod_run_id, fv.nt_id, fv.valtype, fv.fmod_val,
                       pr.reaction_time, pr.treated, pr.temperature, pr.done_by,
                       pr.rt_protocol, ss.to_drop
                FROM probe_fmod_values fv
                JOIN probe_reactions pr ON pr.id = fv.rxn_id
                JOIN sequencing_samples ss ON ss.id = pr.s_id
                WHERE pr.rg_id = ?
                ORDER BY fv.id
                """,
                (rg_id,),
            ).fetchall())
        target = (inputs.get("engine_options") or {}).get("initialize_kdeg_arrhenius")
        if target not in (None, ""):
            fingerprint.add("arrhenius", target, [row[0] for row in db.execute(
                "SELECT id FROM tempgrad_fit_runs WHERE target_label = ? ORDER BY id",
                (str(target),)).fetchall()])
        return fingerprint.hexdigest()

    def plan_work_units(self, ctx, cfg, inputs, params) -> List[WorkUnit]:
        from nerd.utils.config import LoadedConfig

        units = []
        for rg_id in self._resolve_groups(ctx, inputs):
            data = copy.deepcopy(dict(cfg))
            source = getattr(cfg, "source_path", None)
            unit_cfg = LoadedConfig(data, Path(source)) if source is not None else data
            block = dict(unit_cfg[self.name])
            block["reaction_groups"] = [rg_id]
            unit_cfg[self.name] = block
            if hasattr(unit_cfg, "hash_data"):
                unit_cfg.hash_data = copy.deepcopy(dict(unit_cfg))
            row = ctx.db.execute("SELECT rg_label FROM probe_reaction_groups WHERE rg_id = ?",
                                 (rg_id,)).fetchone()
            units.append(WorkUnit(key="rg-%s" % rg_id, label=str(row["rg_label"] or rg_id),
                                  config=unit_cfg, scope_kind="rg", scope_id=rg_id))
        return units

    def command(self, ctx: TaskContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Optional[str]:
        return None

    def ensure_work_performed(self, result: Any) -> None:
        """Also fail when reaction groups were attempted but no fit round succeeded.

        Every round being skipped (no usable data, or an engine that returns
        only skipped rounds) produces no fits; recording that as completed
        would make the identical config a cache hit later.
        """
        super().ensure_work_performed(result)
        counts = result.get("counts") if isinstance(result, dict) else None
        if not isinstance(counts, dict) or "rounds_succeeded" not in counts:
            return
        if int(counts["rounds_succeeded"] or 0) == 0:
            raise NoWorkPerformedError(
                "No work was performed: %s attempted %d round(s) across %d reaction "
                "group(s) but none succeeded (%d skipped). Check that the selected "
                "reaction groups have usable fmod data and that the engine '%s' "
                "can fit them." % (
                    self.name, int(counts.get("rounds_attempted") or 0),
                    int(counts.get("reaction_groups") or 0),
                    int(counts.get("rounds_skipped") or 0), result.get("engine"),
                )
            )

    def consume_outputs(
        self,
        ctx: TaskContext,
        inputs: Dict[str, Any],
        params: Dict[str, Any],
        run_dir: Path,
        task_id: Optional[int] = None,
    ):
        self._resolve_groups(ctx, inputs)
        engine_name = inputs["engine"]
        rounds = inputs["rounds"]
        overwrite = bool(inputs.get("overwrite", True))
        valtypes = list(inputs.get("valtypes") or [])

        if not valtypes:
            valtypes = ["modrate"]
        nt_filter = set(inputs.get("nt_ids") or [])
        min_points = int(inputs.get("min_points", 3))
        done_by_filter = list(inputs.get("done_by") or [])
        rt_filter = list(inputs.get("rt_protocol") or [])
        include_dropped = bool(inputs.get("include_dropped_samples"))
        outlier_specs: List[Dict[str, Any]] = list(inputs.get("outliers") or [])

        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        engine_options_template = dict(inputs.get("engine_options") or {})
        self._ensure_outlier_column(ctx.db)
        outlier_report = self._apply_outlier_flags(
            ctx.db,
            outlier_specs,
            target_rg_ids=list(inputs.get("rg_ids") or []),
        )
        if hasattr(ctx.db, "commit"):
            try:
                ctx.db.commit()
            except sqlite3.Error:  # noqa: BLE001
                log.exception("Failed to commit outlier flag updates prior to fitting.")

        if outlier_report["applied"]:
            log.info(
                "Marked %d fmod values as outliers across %d reaction group(s).",
                outlier_report["applied"],
                len(outlier_report["rg_ids"]),
            )
        if outlier_report["missing"]:
            log.warning(
                "Outlier specifications did not match any rows: %s",
                ", ".join(outlier_report["missing"][:10]) + (
                    "..." if len(outlier_report["missing"]) > 10 else ""
                ),
            )

        engine = load_timecourse_engine(engine_name, **dict(engine_options_template))
        self._min_points_skips: Dict[int, int] = {}
        observations: List[Dict[str, Any]] = []
        distributions: Dict[str, Any] = {}
        entities: Dict[str, Dict[str, Any]] = {"rg": {}}
        plots: List[Dict[str, Any]] = []
        failures: List[TaskIssue] = []
        engine_failures = 0
        groups_succeeded = 0
        groups_skipped = 0
        nucleotides_attempted = 0
        rounds_succeeded = 0
        rounds_skipped = 0
        round_statuses: Dict[str, int] = {}
        engine_version: Optional[str] = None

        arrhenius_target = engine_options_template.get("initialize_kdeg_arrhenius")
        arrhenius_fit = None
        if arrhenius_target not in (None, ""):
            arrhenius_fit = self._fetch_arrhenius_fit(ctx.db, str(arrhenius_target))

        for rg_id in inputs["rg_ids"]:
            global_metadata = dict(inputs.get("global_metadata") or {})
            global_metadata["rg_id"] = rg_id
            global_metadata["valtypes"] = list(valtypes)

            all_series: List[NucleotideSeries] = []
            last_rg_meta: Dict[str, Any] = {}

            for valtype in valtypes:
                try:
                    series, rg_meta = self._load_rg_dataset(
                        ctx.db,
                        rg_id,
                        valtype=valtype,
                        min_points=min_points,
                        nt_filter=nt_filter,
                        preferred_fmod_run=inputs.get("fmod_run_id"),
                        done_by=done_by_filter,
                        rt_protocols=rt_filter,
                        include_dropped=include_dropped,
                    )
                except Exception as exc:  # noqa: BLE001
                    log.exception("Failed to load timecourse data for rg_id=%s valtype=%s: %s", rg_id, valtype, exc)
                    continue
            
                if not series:
                    log.warning("No usable nucleotides found for rg_id=%s valtype=%s; skipping engine run.", rg_id, valtype)
                    continue
                all_series.extend(series)
                last_rg_meta = dict(rg_meta or {})

            if not all_series:
                log.warning("No series loaded for rg_id=%s across valtypes %s; skipping.", rg_id, valtypes)
                groups_skipped += 1
                rounds_skipped += len(rounds)
                label = self._rg_label(ctx.db, rg_id)
                observations.append(qc.observe(
                    "sites_skipped_min_points", self._min_points_skips.get(rg_id, 0),
                    item="rg %s" % label, entity=("rg", rg_id),
                ))
                entities["rg"][str(rg_id)] = {"label": label, "skipped": True,
                                              "round_reached": None}
                continue
            nucleotides_attempted += len(all_series)

            selected_site_bases = sorted(
                {
                    f"{series.metadata.get('site')}_{series.metadata.get('base')}"
                    for series in all_series
                    if series.metadata.get("site") is not None and series.metadata.get("base")
                }
            )
            if selected_site_bases:
                global_metadata["selected_site_bases"] = selected_site_bases

            # Merge rg-specific metadata (temperature, pH, label) into global_metadata
            for key in ("temperature_c", "buffer_pH", "rg_label", "fmod_run_id", "done_by", "rt_protocol"):
                if key in last_rg_meta and key not in global_metadata:
                    global_metadata[key] = last_rg_meta[key]
            if done_by_filter and "done_by" not in global_metadata:
                global_metadata["done_by"] = list(done_by_filter)
            if rt_filter and "rt_protocol" not in global_metadata:
                global_metadata["rt_protocol"] = list(rt_filter)
            if outlier_report["rg_counts"]:
                count_for_rg = outlier_report["rg_counts"].get(rg_id)
                if count_for_rg:
                    global_metadata["outliers_applied"] = count_for_rg
            specs_for_rg = outlier_report["rg_specs"].get(rg_id, [])
            if specs_for_rg:
                global_metadata["outlier_specs"] = specs_for_rg

            options_for_rg = dict(engine_options_template)
            if arrhenius_fit is not None:
                temperature_c = self._resolve_rg_temperature(ctx.db, rg_id, last_rg_meta.get("temperature_c") if last_rg_meta else None)
                log_kdeg_init, kdeg_init = self._arrhenius_initial_kdeg(arrhenius_fit, temperature_c, rg_id)
                options_for_rg["initial_log_kdeg"] = log_kdeg_init
                options_for_rg["initial_kdeg"] = kdeg_init
                global_metadata["initial_log_kdeg"] = log_kdeg_init
                global_metadata["initial_kdeg"] = kdeg_init
                global_metadata["initial_kdeg_source"] = f"arrhenius:{arrhenius_fit['target_label']}"

            request = TimecourseRequest(
                rg_id=rg_id,
                rounds=rounds,
                nucleotides=all_series,
                global_metadata=global_metadata,
                options=options_for_rg,
            )
            try:
                result = engine.run(request)
            except Exception as exc:  # noqa: BLE001 - one bad group must not stop the rest
                log.exception("Engine %s failed for rg_id=%s: %s", engine_name, rg_id, exc)
                engine_failures += 1
                label = self._rg_label(ctx.db, rg_id)
                failures.append(TaskIssue("engine_failed", str(exc), item="rg %s" % label))
                entities["rg"][str(rg_id)] = {"label": label, "failed": True,
                                              "round_reached": None}
                continue
            engine_version = result.engine_version
            if result.rounds:
                normalized_requested = {str(r).strip().lower() for r in (inputs.get("rounds") or [])}
                filtered_rounds = [
                    round_result
                    for round_result in result.rounds
                    if str(round_result.round_id).strip().lower() in normalized_requested
                ]
                if len(filtered_rounds) != len(result.rounds):
                    result = TimecourseResult(
                        engine=result.engine,
                        engine_version=result.engine_version,
                        metadata=dict(result.metadata or {}),
                        rounds=tuple(filtered_rounds),
                        artifacts=dict(result.artifacts or {}),
                    )

            result_meta: Dict[str, Any] = dict(result.metadata or {})
            result_meta.setdefault("rg_id", rg_id)
            for meta_key in ("selected_site_bases", "outliers_applied", "outlier_specs", "done_by", "rt_protocol"):
                if meta_key in global_metadata and meta_key not in result_meta:
                    result_meta[meta_key] = global_metadata[meta_key]
            result_meta["valtype"] = valtype
            result_meta.pop("valtype", None)
            result.metadata = result_meta

            self._write_result_artifact(results_dir, rg_id, result)
            group_obs, group_dist, group_entity, group_plots = self._group_qc(
                rg_id, self._rg_label(ctx.db, rg_id), all_series, result,
            )
            observations.extend(group_obs)
            distributions.update(group_dist)
            entities["rg"][str(rg_id)] = group_entity
            plots.extend(group_plots)
            groups_succeeded += 1
            for round_result in result.rounds:
                state = str(round_result.status).lower()
                round_statuses[state] = round_statuses.get(state, 0) + 1
                if state in {"completed", "success", "succeeded", "ok"}:
                    rounds_succeeded += 1
                else:
                    rounds_skipped += 1
            if task_id is not None:
                self._persist_result(
                    ctx.db,
                    result,
                    model=engine_name,
                    overwrite=overwrite,
                    task_id=task_id,
                )
        if engine_failures and not groups_succeeded:
            raise RuntimeError(
                "The %s engine failed for every reaction group: %s"
                % (engine_name, "; ".join("%s: %s" % (f.item, f.message) for f in failures[:5]))
            )
        observations.append(qc.observe("engine_failures", engine_failures))
        requested_rounds = len(inputs["rg_ids"]) * len(rounds)
        return {
            "engine": engine_name, "version": engine_version,
            "counts": {
                "attempted": len(inputs["rg_ids"]), "succeeded": groups_succeeded,
                "failed": engine_failures, "skipped": groups_skipped,
                "reaction_groups": len(inputs["rg_ids"]),
                "nucleotides": nucleotides_attempted,
                "rounds_attempted": requested_rounds,
                "rounds_succeeded": rounds_succeeded,
                "rounds_skipped": rounds_skipped,
                "outliers_applied": int(outlier_report["applied"]),
                "outliers_unmatched": len(outlier_report["missing"]),
                "engine_failures": engine_failures,
            },
            "metrics": {"per_round_status": round_statuses},
            "failures": failures,
            "checks": observations,
            "distributions": distributions,
            "entities": entities,
            "plots": plots,
            "artifacts": [{"kind": "results_directory", "path": str(results_dir)}],
        }

    @staticmethod
    def _rg_label(conn, rg_id: int) -> str:
        if conn is None:
            return str(rg_id)
        row = conn.execute("SELECT rg_label FROM probe_reaction_groups WHERE rg_id = ?",
                           (rg_id,)).fetchone()
        return str(row["rg_label"]) if row and row["rg_label"] else str(rg_id)

    def _group_qc(
        self,
        rg_id: int,
        label: str,
        series_list: Sequence[NucleotideSeries],
        result: TimecourseResult,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
        """Observations, distributions, entity record and plots for one group.

        Computed from this task's own engine result: a site's reached round
        is the most advanced round that wrote a finite kobs for it.
        """
        observations: List[Dict[str, Any]] = []
        distributions: Dict[str, Any] = {}
        entity = ("rg", rg_id)
        group_item = "rg %s" % label
        best: Dict[Tuple[int, str], str] = {}
        site_fits: Dict[Tuple[int, str], Tuple[str, Mapping[str, Any], Mapping[str, Any]]] = {}
        floor = self.qc_param("r2_floor_fraction", "floor")
        for round_result in result.rounds:
            round_id = str(round_result.round_id)
            item = "%s · %s" % (group_item, round_id)
            letter = _ROUND_LETTER.get(round_id.strip().lower())
            per_nt = list(round_result.per_nt or [])
            params_global = dict(round_result.global_params or {})
            metrics = dict(round_result.qc_metrics or {})
            kdeg_values: List[float] = []
            if per_nt:
                fitted = [fit for fit in per_nt if qc.finite((fit.params or {}).get("kobs")) is not None]
                rate = qc.finite(metrics.get("success_rate"))
                if rate is None:
                    rate = len(fitted) / len(per_nt)
                observations.append(qc.observe("round_success_rate", rate, item=item, entity=entity))
                r2_values = [qc.finite((fit.diagnostics or {}).get("r2")) for fit in per_nt]
                r2_values = [value for value in r2_values if value is not None]
                distributions["rg %s %s r2" % (rg_id, round_id)] = r2_values
                observations.append(qc.observe("r2_median", qc.median(r2_values), item=item,
                                               entity=entity))
                if floor is None:
                    observations.append(qc.observe(
                        "r2_floor_fraction", None, item=item, entity=entity,
                        message="Set r2_floor_fraction.floor to observe this fraction."))
                else:
                    observations.append(qc.observe(
                        "r2_floor_fraction", sum(1 for v in r2_values if v >= floor) / len(per_nt),
                        item=item, entity=entity))
                kobs_values = [qc.finite(fit.params.get("kobs")) for fit in fitted]
                observations.append(qc.observe("kobs_max", max(kobs_values) if kobs_values else None,
                                               item=item, entity=entity))
                kdeg_values.extend(v for v in (qc.finite((fit.params or {}).get("kdeg"))
                                               for fit in fitted) if v is not None)
                for fit in fitted:
                    key = (int(fit.nt_id), str(fit.valtype or ""))
                    if letter and _ROUND_RANK[letter] >= _ROUND_RANK.get(best.get(key, ""), 0):
                        best[key] = letter
                        site_fits[key] = (round_id, fit.params or {}, fit.diagnostics or {})
            log_kdeg = qc.finite(params_global.get("log_kdeg"))
            if log_kdeg is not None:
                error = qc.finite(params_global.get("log_kdeg_err"))
                observations.append(qc.observe("kdeg_rel_error", error, item=item, entity=entity))
                observations.append(qc.observe("kdeg_error_missing", 0 if error is not None else 1,
                                               item=item, entity=entity))
                if "r2" in metrics:
                    observations.append(qc.observe("global_fit_r2", qc.finite(metrics.get("r2")),
                                                   item=item, entity=entity))
                kdeg_global = qc.finite(params_global.get("kdeg"))
                if kdeg_global is not None:
                    kdeg_values.append(kdeg_global)
            if kdeg_values:
                observations.append(qc.observe("kdeg_max", max(kdeg_values), item=item, entity=entity))
            if round_id.strip().lower() == ROUND_GLOBAL_PROFILED and log_kdeg is not None:
                lo, hi = qc.finite(metrics.get("bounds_lo")), qc.finite(metrics.get("bounds_hi"))
                at_bound = any(bound is not None and math.isclose(log_kdeg, bound, abs_tol=1e-6)
                               for bound in (lo, hi))
                observations.append(qc.observe(
                    "profiled_kdeg_at_bound", 1 if at_bound else 0, item=item, entity=entity,
                    message=("log_kdeg %.4g is on the search bound (%s, %s); widen "
                             "global_profiled_bounds." % (log_kdeg, lo, hi)) if at_bound else None))
        observations.append(qc.observe("sites_skipped_min_points",
                                       self._min_points_skips.get(rg_id, 0),
                                       item=group_item, entity=entity))
        sites = {(int(s.nt_id), str((s.metadata or {}).get("valtype") or "")) for s in series_list}
        sites |= set(best)
        round_counts = {"C": 0, "G": 0, "F": 0, "none": 0}
        for key in sites:
            round_counts[best.get(key, "none")] += 1
        observations.append(qc.observe(
            "sites_best_before_constrained", len(sites) - round_counts["C"],
            item=group_item, entity=entity,
            message="sites by reached round: C=%(C)d, G=%(G)d, F=%(F)d, none=%(none)d" % round_counts,
        ))
        reached = max(best.values(), key=lambda value: _ROUND_RANK[value]) if best else None
        entity_record = {
            "label": label,
            "round_reached": _ROUND_NAME.get(reached),
            "round_letter": reached,
            "round_counts": round_counts,
        }
        plots = _site_plots(rg_id, label, series_list, site_fits)
        return observations, distributions, entity_record, plots

    def _fetch_arrhenius_fit(self, conn, target_label: str) -> Dict[str, Any]:
        rows = conn.execute(
            "SELECT id FROM tempgrad_fit_runs WHERE target_label = ? ORDER BY id DESC",
            (target_label,),
        ).fetchall()
        if not rows:
            raise ValueError(f"No tempgrad_fit_runs found for target_label='{target_label}'.")
        if len(rows) > 1:
            log.info(
                "Multiple tempgrad_fit_runs found for target_label=%s; using the most recent (id=%s).",
                target_label,
                rows[0]["id"],
            )
        fit_run_id = int(rows[0]["id"])

        params_rows = conn.execute(
            "SELECT param_name, param_numeric, param_text FROM tempgrad_fit_params WHERE fit_run_id = ?",
            (fit_run_id,),
        ).fetchall()
        slope = self._extract_numeric_param(params_rows, "slope")
        intercept = self._extract_numeric_param(params_rows, "intercept")
        if slope is None or intercept is None:
            raise ValueError(
                f"Arrhenius fit run {fit_run_id} (target_label='{target_label}') is missing slope or intercept parameters."
            )
        return {
            "fit_run_id": fit_run_id,
            "slope": slope,
            "intercept": intercept,
            "target_label": target_label,
        }

    @staticmethod
    def _extract_numeric_param(rows, param_name: str) -> Optional[float]:
        for row in rows:
            if row["param_name"] != param_name:
                continue
            if row["param_numeric"] is not None:
                return float(row["param_numeric"])
            if row["param_text"] not in (None, ""):
                try:
                    return float(row["param_text"])
                except (TypeError, ValueError):
                    return None
        return None

    def _resolve_rg_temperature(self, conn, rg_id: int, metadata_value: Optional[float]) -> float:
        if metadata_value not in (None, ""):
            return float(metadata_value)

        rows = conn.execute(
            "SELECT DISTINCT temperature FROM probe_reactions WHERE rg_id = ? AND temperature IS NOT NULL",
            (rg_id,),
        ).fetchall()
        if not rows:
            raise ValueError(f"No reaction temperature recorded for rg_id={rg_id}.")

        temps = {round(float(row["temperature"]), 6) for row in rows if row["temperature"] is not None}
        if len(temps) > 1:
            raise ValueError(f"Multiple reaction temperatures found for rg_id={rg_id}: {sorted(temps)}.")
        return float(next(iter(temps)))

    def _arrhenius_initial_kdeg(
        self,
        arrhenius_fit: Mapping[str, Any],
        temperature_c: float,
        rg_id: int,
    ) -> Tuple[float, float]:
        slope = float(arrhenius_fit["slope"])
        intercept = float(arrhenius_fit["intercept"])
        temp_k = float(temperature_c) + 273.15
        if temp_k <= 0:
            raise ValueError(f"Invalid absolute temperature encountered for rg_id={rg_id}: {temperature_c} °C.")
        log_kdeg = slope * (1.0 / temp_k) + intercept
        if not math.isfinite(log_kdeg):
            raise ValueError(
                f"Non-finite log(kdeg) computed for rg_id={rg_id} using Arrhenius parameters (slope={slope}, intercept={intercept})."
            )
        kdeg = math.exp(log_kdeg)
        if not math.isfinite(kdeg) or kdeg <= 0:
            raise ValueError(
                f"Non-positive kdeg computed for rg_id={rg_id} using Arrhenius parameters (slope={slope}, intercept={intercept})."
            )
        return log_kdeg, kdeg

    def resolve_scope(self, ctx: Optional[TaskContext], inputs: Any) -> TaskScope:
        if ctx is None or inputs is None:
            return TaskScope(kind=self.scope_kind or "rg_batch")

        rg_ids: Sequence[int] = self._resolve_groups(ctx, inputs) if isinstance(inputs, dict) else []
        members: List[TaskScopeMember] = []
        labels: Dict[int, Optional[str]] = {}
        for rg_id in rg_ids or []:
            row = ctx.db.execute(
                "SELECT rg_label FROM probe_reaction_groups WHERE rg_id = ?",
                (rg_id,),
            ).fetchone()
            label = row["rg_label"] if row else None
            labels[int(rg_id)] = label
            members.append(TaskScopeMember(kind="rg", ref_id=int(rg_id), label=label))

        if len(rg_ids) == 1:
            rg_id = int(rg_ids[0])
            return TaskScope(kind="rg", scope_id=rg_id, label=labels.get(rg_id), members=members)

        scope = TaskScope(kind="rg_batch", members=members)
        if members:
            scope.label = f"{len(members)} reaction groups"
        inputs["_scope_cache"] = {"labels": labels}
        return scope

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _write_result_artifact(self, results_dir: Path, rg_id: int, result) -> None:
        payload = asdict(result)
        target = results_dir / f"rg_{rg_id}.json"
        target.write_text(json.dumps(payload, indent=2, sort_keys=True))

    def _load_rg_dataset(
        self,
        conn,
        rg_id: int,
        *,
        valtype: str,
        min_points: int,
        nt_filter: Iterable[int],
        preferred_fmod_run: Optional[int],
        done_by: Optional[Iterable[str]] = None,
        rt_protocols: Optional[Iterable[str]] = None,
        include_dropped: bool = False,
    ) -> Tuple[List[NucleotideSeries], Dict[str, Any]]:
        nt_filter_set = {int(x) for x in nt_filter or []}
        if valtype in (None, ""):
            raise ValueError("A valtype must be provided to load timecourse data.")
        normalized_valtype = str(valtype)

        fmod_run_id = self._resolve_fmod_run(conn, rg_id, [normalized_valtype], preferred_fmod_run)

        done_by_values = [
            str(item).strip().lower()
            for item in (done_by or [])
            if item not in (None, "")
        ]
        done_by_values = [value for value in done_by_values if value]

        done_by_clause = ""
        if done_by_values:
            placeholders = ", ".join(f":done_by_{idx}" for idx, _ in enumerate(done_by_values))
            done_by_clause = f" AND LOWER(pr.done_by) IN ({placeholders})"

        rt_values = [
            str(item).strip().lower()
            for item in (rt_protocols or [])
            if item not in (None, "")
        ]
        rt_values = [value for value in rt_values if value]

        rt_clause = ""
        if rt_values:
            placeholders = ", ".join(f":rt_protocol_{idx}" for idx, _ in enumerate(rt_values))
            rt_clause = f" AND LOWER(pr.rt_protocol) IN ({placeholders})"

        sql = f"""
            SELECT
                fv.nt_id,
                fv.fmod_val,
                fv.fmod_run_id,
                fv.valtype AS valtype,
                pr.reaction_time,
                pr.treated,
                pr.temperature,
                pr.done_by,
                pr.rt_protocol,
                fv.outlier,
                mb.pH AS buffer_pH,
                mn.site,
                mn.base
            FROM probe_fmod_values fv
            JOIN probe_reactions pr ON pr.id = fv.rxn_id
            JOIN meta_buffers mb ON mb.id = pr.buffer_id
            JOIN meta_nucleotides mn ON mn.id = fv.nt_id
            JOIN sequencing_samples ss ON ss.id = pr.s_id
            WHERE pr.rg_id = :rg_id
              AND fv.fmod_val IS NOT NULL
              AND fv.valtype = :valtype
              AND (:fmod_run_id IS NULL OR fv.fmod_run_id = :fmod_run_id)
              {"AND ss.to_drop = 0" if not include_dropped else ""}
              AND fv.outlier = 0
              {done_by_clause}
              {rt_clause}
            ORDER BY fv.nt_id, pr.reaction_time, pr.id
        """
        params: Dict[str, Any] = {"rg_id": rg_id, "fmod_run_id": fmod_run_id, "valtype": normalized_valtype}
        for idx, value in enumerate(done_by_values):
            params[f"done_by_{idx}"] = value
        for idx, value in enumerate(rt_values):
            params[f"rt_protocol_{idx}"] = value

        rows = conn.execute(sql, params).fetchall()
        if not rows:
            if done_by_values:
                raise ValueError(f"No timecourse data found for rg_id={rg_id} with done_by={done_by_values}.")
            if rt_values:
                raise ValueError(f"No timecourse data found for rg_id={rg_id} with rt_protocol={rt_values}.")
            raise ValueError(f"No timecourse data found for rg_id={rg_id}.")

        log.debug(
            "Loaded %d probe_fmod rows for rg_id=%s (valtype=%s, fmod_run_id=%s).",
            len(rows),
            rg_id,
            normalized_valtype,
            fmod_run_id,
        )

        series_map: Dict[Tuple[int, str], Dict[str, Any]] = {}
        temperatures: List[float] = []
        pH_values: List[float] = []
        done_by_seen: List[str] = []
        rt_seen: List[str] = []

        for row in rows:
            nt_id = int(row["nt_id"])
            if nt_filter_set and nt_id not in nt_filter_set:
                log.debug("Skipping nt_id=%s for rg_id=%s due to nt filter.", nt_id, rg_id)
                continue

            treated_flag = int(row["treated"])
            time_val = float(row["reaction_time"]) if treated_flag else 0.0
            fmod_val = float(row["fmod_val"])

            # Rows are filtered to a single valtype in the SQL, so we can use the requested valtype
            valtype_row = normalized_valtype
            fmod_run_id = row["fmod_run_id"] if "fmod_run_id" in row.keys() else None

            key = (nt_id, valtype_row)
            entry = series_map.setdefault(
                key,
                {
                    "time": [],
                    "fmod": [],
                    "metadata": {
                        "site": int(row["site"]),
                        "base": str(row["base"]).upper(),
                        "valtype": valtype_row,
                        "fmod_run_ids": set(),
                    },
                },
            )
            entry["time"].append(time_val)
            entry["fmod"].append(fmod_val)
            if fmod_run_id not in (None, ""):
                entry["metadata"]["fmod_run_ids"].add(int(fmod_run_id))

            temp = row["temperature"]
            if temp is not None:
                temperatures.append(float(temp))
            ph_val = row["buffer_pH"]
            if ph_val is not None:
                pH_values.append(float(ph_val))
            done_by_value = row["done_by"]
            if done_by_value not in (None, ""):
                done_by_seen.append(str(done_by_value))
            rt_value = row["rt_protocol"] if "rt_protocol" in row.keys() else None
            if rt_value not in (None, ""):
                rt_seen.append(str(rt_value))

        if not series_map:
            raise ValueError(f"Timecourse data for rg_id={rg_id} did not match nt filter.")
        #print(series_map)
        series_list: List[NucleotideSeries] = []
        for (nt_id, valtype_row), content in series_map.items():
            paired = sorted(zip(content["time"], content["fmod"]), key=lambda x: x[0])
            times_sorted = [p[0] for p in paired]
            fmods_sorted = [p[1] for p in paired]
            if len(times_sorted) < min_points:
                skips = getattr(self, "_min_points_skips", None)
                if isinstance(skips, dict):
                    skips[rg_id] = skips.get(rg_id, 0) + 1
                log.debug(
                    "Skipping nt_id=%s valtype=%s for rg_id=%s (points=%d < min_points=%d).",
                    nt_id,
                    valtype_row,
                    rg_id,
                    len(times_sorted),
                    min_points,
                )
                continue
            metadata = dict(content["metadata"])
            run_ids = metadata.pop("fmod_run_ids", set())
            if run_ids:
                sorted_ids = sorted(run_ids)
                metadata["fmod_run_ids"] = sorted_ids
                if len(sorted_ids) == 1:
                    metadata["fmod_run_id"] = sorted_ids[0]
            metadata["valtype"] = valtype_row

            series_list.append(
                NucleotideSeries(
                    nt_id=nt_id,
                    timepoints=times_sorted,
                    fmod_values=fmods_sorted,
                    metadata=metadata,
                )
            )

        if not series_list:
            raise ValueError(f"No nucleotides met inclusion criteria for rg_id={rg_id}.")

        temperature = _unique_or_none(temperatures)
        buffer_pH = _unique_or_none(pH_values)

        metadata = {
            "rg_id": rg_id,
            "fmod_run_id": fmod_run_id,
            "valtype": normalized_valtype,
        }
        if temperature is not None:
            metadata["temperature_c"] = temperature
        if buffer_pH is not None:
            metadata["buffer_pH"] = buffer_pH
        if done_by_seen:
            metadata["done_by"] = sorted({value.strip() for value in done_by_seen if value})
        if rt_seen:
            metadata["rt_protocol"] = sorted({value.strip() for value in rt_seen if value})

        rg_label_row = conn.execute(
            "SELECT rg_label FROM probe_reaction_groups WHERE rg_id = ?",
            (rg_id,),
        ).fetchone()
        if rg_label_row:
            metadata["rg_label"] = rg_label_row["rg_label"]

        return series_list, metadata

    def _ensure_outlier_column(self, conn) -> None:
        try:
            info = conn.execute("PRAGMA table_info(probe_fmod_values)").fetchall()
        except sqlite3.Error:
            log.exception("Failed to inspect probe_fmod_values schema for outlier column.")
            return
        if any(len(row) > 1 and row[1] == "outlier" for row in info):
            return
        try:
            with conn:
                conn.execute("ALTER TABLE probe_fmod_values ADD COLUMN outlier INTEGER NOT NULL DEFAULT 0")
            log.info("Added 'outlier' column to probe_fmod_values table.")
        except sqlite3.Error as exc:
            # Column may already exist if added concurrently; ignore duplicate errors.
            if "duplicate column name" in str(exc).lower():
                log.debug("'outlier' column already present in probe_fmod_values.")
            else:
                log.exception("Failed to add 'outlier' column to probe_fmod_values: %s", exc)

    def _apply_outlier_flags(
        self,
        conn,
        specs: List[Dict[str, Any]],
        *,
        target_rg_ids: Optional[Iterable[int]] = None,
    ) -> Dict[str, Any]:
        report = {
            "applied": 0,
            "missing": [],
            "rg_ids": set(),
            "specs": [spec.get("original", "") for spec in specs],
            "rg_specs": {},
            "rg_counts": {},
        }

        reset_rg_ids: Set[int] = set()
        if target_rg_ids:
            reset_rg_ids.update(int(rg_id) for rg_id in target_rg_ids)
        reset_rg_ids.update(int(spec["rg_id"]) for spec in specs if spec.get("rg_id") is not None)
        ordered_reset_rg_ids: Tuple[int, ...] = tuple(sorted(reset_rg_ids))
        if not ordered_reset_rg_ids:
            return report

        try:
            with conn:
                placeholders = ",".join("?" for _ in ordered_reset_rg_ids)
                conn.execute(
                    f"UPDATE probe_fmod_values SET outlier = 0 WHERE rxn_id IN (SELECT id FROM probe_reactions WHERE rg_id IN ({placeholders}))",
                    ordered_reset_rg_ids,
                )

                for spec in specs:
                    rg_id = spec["rg_id"]
                    report["rg_ids"].add(rg_id)
                    cursor = conn.execute(
                        """
                        UPDATE probe_fmod_values
                        SET outlier = 1
                        WHERE id IN (
                            SELECT fv.id
                            FROM probe_fmod_values fv
                            JOIN probe_reactions pr ON pr.id = fv.rxn_id
                            JOIN sequencing_samples ss ON ss.id = pr.s_id
                            JOIN meta_nucleotides mn ON mn.id = fv.nt_id
                            WHERE pr.rg_id = ?
                              AND ss.sample_name = ?
                              AND mn.site = ?
                              AND UPPER(mn.base) = ?
                              AND fv.valtype = ?
                        )
                        """,
                        (
                            rg_id,
                            spec["sample_name"],
                            spec["site"],
                            spec["base"],
                            spec["valtype"],
                        ),
                    )
                    affected = cursor.rowcount if cursor is not None else 0
                    if affected:
                        report["applied"] += affected
                        report["rg_specs"].setdefault(rg_id, []).append(spec.get("original", ""))
                        report["rg_counts"][rg_id] = report["rg_counts"].get(rg_id, 0) + affected
                    else:
                        report["missing"].append(spec.get("original", ""))
        except sqlite3.Error:
            log.exception("Failed to apply outlier flags to probe_fmod_values.")

        report["rg_ids"] = sorted(report["rg_ids"])
        return report

    def _resolve_fmod_run(
        self,
        conn,
        rg_id: int,
        valtypes: Sequence[str],
        preferred: Optional[int],
    ) -> Optional[int]:
        if preferred not in (None, ""):
            return int(preferred)
        # Default: use all runs for the reaction group so timepoints aggregate correctly.
        return None

    def _persist_result(
        self,
        conn,
        result,
        *,
        model: str,
        overwrite: bool,
        task_id: Optional[int] = None,
    ) -> None:
        rg_id = int(result.metadata.get("rg_id")) if result.metadata.get("rg_id") is not None else None
        metadata_valtype = result.metadata.get("valtype")
        metadata_valtypes = result.metadata.get("valtypes")
        valtype_param = str(metadata_valtype) if metadata_valtype not in (None, "") else None

        for round_result in result.rounds:
            round_id = round_result.round_id
            if overwrite:
                db_api.delete_probe_tc_fit_runs(
                    conn,
                    fit_kind=round_id,
                    rg_id=rg_id,
                    nt_id=None,
                )

            # Global parameters (nt_id = None)
            if round_result.global_params or round_result.qc_metrics:
                fit_run_id = db_api.begin_probe_tc_fit_run(
                    conn,
                    fit_kind=round_id,
                    task_id=task_id,
                    rg_id=rg_id,
                    nt_id=None,
                    model=model,
                )
                if fit_run_id is not None:
                    entries = [
                        {"param_name": "status", "param_text": round_result.status},
                        {"param_name": "engine", "param_text": result.engine},
                        {"param_name": "engine_version", "param_text": result.engine_version},
                    ]
                    if valtype_param is not None:
                        entries.append({"param_name": "valtype", "param_text": valtype_param})
                    if metadata_valtypes and isinstance(metadata_valtypes, (list, tuple)):
                        entries.append(
                            {
                                "param_name": "valtypes",
                                "param_text": json.dumps(list(metadata_valtypes), sort_keys=True),
                            }
                        )
                    selected_sites = result.metadata.get("selected_site_bases")
                    if selected_sites:
                        entries.append(
                            {
                                "param_name": "selected_site_bases",
                                "param_text": json.dumps(list(selected_sites), sort_keys=True),
                            }
                        )
                    outliers_applied = result.metadata.get("outliers_applied")
                    if outliers_applied not in (None, ""):
                        try:
                            entries.append({"param_name": "outliers_applied", "param_numeric": float(outliers_applied)})
                        except (TypeError, ValueError):
                            entries.append({"param_name": "outliers_applied", "param_text": str(outliers_applied)})
                    outlier_specs = result.metadata.get("outlier_specs")
                    if outlier_specs:
                        entries.append(
                            {
                                "param_name": "outlier_specs",
                                "param_text": json.dumps(list(outlier_specs), sort_keys=True),
                            }
                        )
                    if round_result.notes:
                        entries.append({"param_name": "note", "param_text": str(round_result.notes)})
                    entries.extend(_entries_from_mapping(round_result.global_params))
                    entries.extend(_entries_from_mapping(round_result.qc_metrics, prefix="qc:"))
                    db_api.record_probe_tc_fit_params(conn, fit_run_id=fit_run_id, entries=entries)

            # Per-nucleotide fits
            for per_nt in round_result.per_nt:
                nt_id = per_nt.nt_id
                per_nt_valtype = per_nt.valtype if per_nt.valtype not in (None, "") else None
                
                if overwrite:
                    db_api.delete_probe_tc_fit_runs(
                        conn,
                        fit_kind=round_id,
                        rg_id=rg_id,
                        nt_id=nt_id,
                        valtype=per_nt_valtype,
                    )

                fit_run_id = db_api.begin_probe_tc_fit_run(
                    conn,
                    fit_kind=round_id,
                    task_id=task_id,
                    rg_id=rg_id,
                    nt_id=nt_id,
                    model=model,
                    valtype=per_nt_valtype,
                )
                if fit_run_id is None:
                    continue
                entries = [
                    {"param_name": "status", "param_text": round_result.status},
                    {"param_name": "engine", "param_text": result.engine},
                    {"param_name": "engine_version", "param_text": result.engine_version},
                ]
                # Note: valtype is already inserted by begin_probe_tc_fit_run if provided
                if round_result.notes:
                    entries.append({"param_name": "note", "param_text": str(round_result.notes)})
                entries.extend(_entries_from_mapping(per_nt.params))
                entries.extend(_entries_from_mapping(per_nt.diagnostics, prefix="diag:"))
                db_api.record_probe_tc_fit_params(conn, fit_run_id=fit_run_id, entries=entries)

        db_api.update_probe_tc_best(conn, rg_id, task_id=task_id, rounds=result.rounds)


_ROUND_LETTER = {
    ROUND_FREE: "F", ROUND_GLOBAL: "G", ROUND_GLOBAL_PROFILED: "G", ROUND_CONSTRAINED: "C",
}
_ROUND_RANK = {"F": 1, "G": 2, "C": 3}
_ROUND_NAME = {"F": "free", "G": "global", "C": "constrained"}
_MAX_SITE_PLOTS = 12


def _model_fmod(t: float, params: Mapping[str, Any]) -> Optional[float]:
    """The baseline fmod(t) model, when the fit carries its log parameters."""
    log_kappa = qc.finite(params.get("log_kappa"))
    log_kdeg = qc.finite(params.get("log_kdeg"))
    log_fmod0 = qc.finite(params.get("log_fmod0"))
    if None in (log_kappa, log_kdeg, log_fmod0):
        return None
    try:
        kappa, kdeg, fmod0 = math.exp(log_kappa), math.exp(log_kdeg), math.exp(log_fmod0)
        return 1.0 - math.exp(-kappa * (1.0 - math.exp(-kdeg * t))) + fmod0
    except OverflowError:
        return None


def _site_plots(rg_id: int, label: str, series_list: Sequence[NucleotideSeries],
                site_fits: Mapping[Tuple[int, str], Tuple[str, Mapping[str, Any], Mapping[str, Any]]]
                ) -> List[Dict[str, Any]]:
    """Fits over data for the worst-R^2 sites of a group, plus their residuals."""
    candidates = []
    for series in series_list:
        key = (int(series.nt_id), str((series.metadata or {}).get("valtype") or ""))
        fit = site_fits.get(key)
        r2 = qc.finite(fit[2].get("r2")) if fit else None
        candidates.append((r2 if r2 is not None else -math.inf, series, fit))
    candidates.sort(key=lambda item: item[0])
    chosen = candidates[:_MAX_SITE_PLOTS]
    section = "rg %s · fits over data (lowest R\u00b2 first)" % label
    note = ("Showing %d of %d sites. Each fit is the site's most advanced round with a finite kobs."
            % (len(chosen), len(candidates)))
    plots: List[Dict[str, Any]] = []
    residuals: List[List[float]] = []
    for r2, series, fit in chosen:
        meta = series.metadata or {}
        points = [[float(t), float(y)] for t, y in zip(series.timepoints, series.fmod_values)]
        plot_series = [{"name": "data", "kind": "points", "points": points}]
        title = "site %s %s" % (meta.get("site", series.nt_id), meta.get("base", ""))
        if fit is not None:
            round_id, params, _ = fit
            title += " · %s · R\u00b2 %s" % (_ROUND_LETTER.get(round_id.lower(), round_id),
                                           "%.3f" % r2 if math.isfinite(r2) else "n/a")
            t_max = max((float(t) for t in series.timepoints), default=0.0)
            curve = []
            for step in range(41):
                t = t_max * step / 40.0
                value = _model_fmod(t, params)
                if value is not None:
                    curve.append([t, value])
            if curve:
                plot_series.append({"name": "fit", "kind": "line", "points": curve})
                for t, y in points:
                    predicted = _model_fmod(t, params)
                    if predicted is not None:
                        residuals.append([t, y - predicted])
        plots.append({"section": section, "title": title, "x_label": "time", "y_label": "fmod",
                      "series": plot_series, "note": note})
    if residuals:
        plots.append({"section": "rg %s · residuals" % label, "title": "data − fit, plotted sites",
                      "x_label": "time", "y_label": "residual", "y_zero": True,
                      "series": [{"name": "residual", "kind": "points", "points": residuals}]})
    return plots


def _entries_from_mapping(data: Mapping[str, Any], *, prefix: str = "") -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if not data:
        return entries
    for key, value in data.items():
        if value is None:
            continue
        name = f"{prefix}{key}"
        if isinstance(value, (int, float)) and math.isfinite(value):
            entries.append({"param_name": name, "param_numeric": float(value)})
        elif isinstance(value, (dict, list, tuple)):
            entries.append({"param_name": name, "param_text": json.dumps(value, sort_keys=True)})
        else:
            entries.append({"param_name": name, "param_text": str(value)})
    return entries


def _unique_or_none(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    unique_vals = {round(v, 6) for v in values if v is not None}
    if len(unique_vals) == 1:
        return next(iter(unique_vals))
    log.debug("Multiple unique values encountered where one was expected: %s", unique_vals)
    return None
