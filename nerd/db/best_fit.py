"""The best-fit rule for probe time-course fits, as SQL.

``probe_tc_fit_runs.is_best`` marks one run per (rg_id, nt_id, valtype). Only
per-site runs (``nt_id`` set) with a finite numeric ``kobs`` parameter are
candidates. Among them the winner is, in order:

1. the newest task (highest ``task_id``; a NULL task counts as oldest),
2. the latest round: constrained > global / global_profiled > free,
3. the newest run (highest ``id``).

Every reader (views, exports, web UI, tempgrad inputs) uses the stored flag.
The flag is kept current three ways, all built from the SQL below:

* :func:`recompute_sql` recomputes whole reaction groups. ``nerd.db.api``
  calls it after each probe_timecourse task, migration v0003 uses it to
  backfill, and ``nerd.db.metadata.refresh`` reruns it when this rule changes.
* :data:`TRIGGER_DEFINITIONS` recompute a single site whenever a ``kobs``
  parameter or a run is written, changed or deleted, so rows written by any
  other path stay consistent too.

This module must not import the fitting plugins; the round names are pinned to
``nerd.pipeline.plugins.timecourse.baseline`` by a test.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

ROUND_FREE = "round1_free"
ROUND_GLOBAL = "round2_global"
ROUND_GLOBAL_PROFILED = "round2_global_profiled"
ROUND_CONSTRAINED = "round3_constrained"

# fit_kind -> (priority, short round name shown to users)
ROUNDS: Dict[str, Tuple[int, str]] = {
    ROUND_FREE: (1, "free"),
    ROUND_GLOBAL: (2, "global"),
    ROUND_GLOBAL_PROFILED: (2, "global_profiled"),
    ROUND_CONSTRAINED: (3, "constrained"),
}

# Largest finite double; +/-inf compare outside it and NaN is stored as NULL.
_MAX_DOUBLE = "1.7976931348623157e308"


def round_rank_sql(column: str) -> str:
    """SQL expression giving the round priority of ``column`` (0 if unknown)."""
    whens = " ".join(
        "WHEN '%s' THEN %d" % (kind, rank) for kind, (rank, _) in ROUNDS.items()
    )
    return "(CASE %s %s ELSE 0 END)" % (column, whens)


def round_name_sql(column: str) -> str:
    """SQL expression mapping a fit_kind to free/global/global_profiled/constrained."""
    whens = " ".join("WHEN '%s' THEN '%s'" % (kind, name) for kind, (_, name) in ROUNDS.items())
    return "(CASE %s %s ELSE %s END)" % (column, whens, column)


def finite_kobs_sql(run_alias: str) -> str:
    """SQL predicate: run ``run_alias`` has a finite numeric ``kobs`` parameter."""
    return (
        "EXISTS (SELECT 1 FROM probe_tc_fit_params kp WHERE kp.fit_run_id = {r}.id "
        "AND kp.param_name = 'kobs' AND kp.param_numeric BETWEEN -{m} AND {m})"
    ).format(r=run_alias, m=_MAX_DOUBLE)


def order_sql(alias: str) -> str:
    """ORDER BY terms that put the best run first."""
    return "COALESCE({a}.task_id, 0) DESC, {rank} DESC, {a}.id DESC".format(
        a=alias, rank=round_rank_sql("%s.fit_kind" % alias)
    )


def _best_id_for_outer_row() -> str:
    """Scalar subquery: id of the best run in the outer probe_tc_fit_runs row's site."""
    return (
        "(SELECT c.id FROM probe_tc_fit_runs c "
        "WHERE c.rg_id IS probe_tc_fit_runs.rg_id AND c.nt_id = probe_tc_fit_runs.nt_id "
        "AND c.valtype IS probe_tc_fit_runs.valtype AND %s "
        "ORDER BY %s LIMIT 1)" % (finite_kobs_sql("c"), order_sql("c"))
    )


def recompute_sql(scope: str = "1") -> str:
    """UPDATE that recomputes ``is_best`` for every run matching ``scope``.

    ``scope`` is a predicate over unqualified probe_tc_fit_runs columns, for
    example ``"rg_id = ?"``. Whole sites must be in scope; recomputing part of
    a site would leave two flags set.
    """
    value = "(CASE WHEN nt_id IS NOT NULL AND id = %s THEN 1 ELSE 0 END)" % _best_id_for_outer_row()
    return "UPDATE probe_tc_fit_runs SET is_best = %s WHERE (%s) AND is_best IS NOT %s" % (
        value, scope, value,
    )


def _site_recompute(rg: str, nt: str, valtype: str) -> str:
    return recompute_sql(
        "nt_id IS NOT NULL AND rg_id IS %s AND nt_id IS %s AND valtype IS %s" % (rg, nt, valtype)
    )


def _site_of_run(run_id: str) -> Tuple[str, str, str]:
    return tuple(  # type: ignore[return-value]
        "(SELECT %s FROM probe_tc_fit_runs WHERE id = %s)" % (column, run_id)
        for column in ("rg_id", "nt_id", "valtype")
    )


def _trigger(name: str, event: str, when: str, body: List[str]) -> Tuple[str, str]:
    statements = "\n    ".join(sql + ";" for sql in body)
    return name, "CREATE TRIGGER %s %s\nWHEN %s\nBEGIN\n    %s\nEND" % (name, event, when, statements)


TRIGGER_DEFINITIONS: List[Tuple[str, str]] = [
    _trigger(
        "trg_probe_tc_best_param_insert",
        "AFTER INSERT ON probe_tc_fit_params",
        "NEW.param_name = 'kobs'",
        [_site_recompute(*_site_of_run("NEW.fit_run_id"))],
    ),
    _trigger(
        "trg_probe_tc_best_param_update",
        "AFTER UPDATE OF param_name, param_numeric, fit_run_id ON probe_tc_fit_params",
        "NEW.param_name = 'kobs' OR OLD.param_name = 'kobs'",
        [
            _site_recompute(*_site_of_run("OLD.fit_run_id")),
            _site_recompute(*_site_of_run("NEW.fit_run_id")),
        ],
    ),
    _trigger(
        "trg_probe_tc_best_param_delete",
        "AFTER DELETE ON probe_tc_fit_params",
        "OLD.param_name = 'kobs'",
        [_site_recompute(*_site_of_run("OLD.fit_run_id"))],
    ),
    _trigger(
        "trg_probe_tc_best_run_update",
        "AFTER UPDATE OF task_id, fit_kind, rg_id, nt_id, valtype ON probe_tc_fit_runs",
        "1",
        [
            _site_recompute("OLD.rg_id", "OLD.nt_id", "OLD.valtype"),
            _site_recompute("NEW.rg_id", "NEW.nt_id", "NEW.valtype"),
        ],
    ),
    _trigger(
        "trg_probe_tc_best_run_delete",
        "AFTER DELETE ON probe_tc_fit_runs",
        "OLD.is_best = 1",
        [_site_recompute("OLD.rg_id", "OLD.nt_id", "OLD.valtype")],
    ),
]


def fingerprint_parts() -> List[str]:
    """Strings whose change means stored flags must be recomputed."""
    return [recompute_sql()] + [sql for _, sql in TRIGGER_DEFINITIONS]
