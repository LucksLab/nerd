"""Canonical read views over the tall fit tables.

Each view has one row per scientific result, with metadata joined in and
columns named after their units (``_per_s``, ``_c``, ``_m``,
``_kcal_per_mol``). ``ln_*`` columns are natural logs. Meaning and units of
every view column are in ``VIEW_DICTIONARY`` and in ``meta_dictionary``.

* ``v_probe_site_rates``: the best probe time-course fit per site
  (``probe_tc_fit_runs.is_best = 1``), with the round it stopped at.
* ``v_probe_modrates``: per-nucleotide fmod from the latest mut_count run of
  each sample.
* ``v_nmr_rates``: the latest completed NMR fit per (reaction, plugin,
  species, model).
* ``v_tempgrad_fits``: the latest tempgrad fit per target (fit kind, data
  source, fit name, series label).

The views use no SQL math functions, so they work in any SQLite client.
``nerd.query`` fills the few values that need ``exp``/``sqrt`` (see
``probe_site_fits_sql``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from nerd.db import best_fit, dictionary

# Views that earlier releases created; refresh drops them. Hard break: they
# are replaced by the views below and are not kept as aliases.
DROPPED_VIEWS: Tuple[str, ...] = ("probe_tc_fits_view", "tempgrad_2statefit_params_view")

# nmr_fit_runs.status values that count as a usable result.
NMR_COMPLETED_STATES: Tuple[str, ...] = ("completed",)

_PROBE_PARAMS = (
    "kobs", "kobs_err", "log_kobs", "log_kobs_err",
    "kdeg", "kdeg_err", "log_kdeg", "log_kdeg_err",
    "kappa", "kappa_err", "log_kappa", "log_kappa_err",
    "fmod0", "log_fmod0", "diag:r2", "diag:chisq",
)
_SHARED_KDEG_PARAMS = ("kdeg", "kdeg_err", "log_kdeg", "log_kdeg_err")


def _alias(name: str) -> str:
    return "p_" + name.replace(":", "_")


def _param_join(table: str, alias: str, run: str, name: str) -> str:
    return "LEFT JOIN %s %s ON %s.fit_run_id = %s.id AND %s.param_name = '%s'" % (
        table, alias, alias, run, alias, name,
    )


def _sql_list(values) -> str:
    return ", ".join("'%s'" % value for value in values)


def probe_site_fits_sql(where: str) -> str:
    """SELECT of per-site probe fits in the ``v_probe_site_rates`` shape.

    ``where`` filters ``probe_tc_fit_runs r``; the view uses ``r.is_best = 1``
    and the task-scoped export ranks one task's runs with the same columns.

    Shared kdeg: a site row without its own kdeg value or error takes it from
    the latest global run (``nt_id`` NULL) of the same task, group and round,
    then from the latest global run of the same task and group that has a
    kdeg error.

    Engine versions before 0.2 stored kappa under the kobs names. For those
    rows (no kappa or log_kappa parameter) ``rate_parameterization`` is
    ``legacy_kappa_as_kobs``: kappa and ln_kappa come from the kobs names,
    kobs_per_s = kappa * kdeg_per_s, ln_kobs = ln_kappa + ln_kdeg, and
    ln_kobs_err is left NULL here because it needs sqrt; ``nerd.query`` fills
    it as hypot(ln_kappa_err, ln_kdeg_err).
    """
    rank = best_fit.round_rank_sql
    site_joins = "\n        ".join(
        _param_join("probe_tc_fit_params", _alias(name), "r", name) for name in _PROBE_PARAMS
    )
    round_joins = "\n        ".join(
        _param_join("probe_tc_fit_params", "gr_" + name, "gr", name) for name in _SHARED_KDEG_PARAMS
    )
    task_joins = "\n        ".join(
        _param_join("probe_tc_fit_params", "gt_" + name, "gt", name) for name in _SHARED_KDEG_PARAMS
    )
    site_cols = ",\n            ".join(
        "%s.param_numeric AS %s" % (_alias(name), _alias(name)) for name in _PROBE_PARAMS
    )

    def shared(name: str) -> str:
        return "COALESCE(%s.param_numeric, gr_%s.param_numeric, gt_%s.param_numeric)" % (
            _alias(name), name, name,
        )

    group_note = """(
                SELECT GROUP_CONCAT(
                    g.fit_kind || ': ' || COALESCE(gs.param_text, 'no status')
                    || COALESCE(' - ' || gn.param_text, ''), '; ')
                FROM probe_tc_fit_runs g
                {gs}
                {gn}
                WHERE g.rg_id = r.rg_id AND g.nt_id IS NULL AND g.task_id IS r.task_id
                  AND {g_rank} > {r_rank}
            )""".format(
        gs=_param_join("probe_tc_fit_params", "gs", "g", "status"),
        gn=_param_join("probe_tc_fit_params", "gn", "g", "note"),
        g_rank=rank("g.fit_kind"), r_rank=rank("r.fit_kind"),
    )
    site_note = """(
                SELECT GROUP_CONCAT(
                    s.fit_kind || ': site fit ' || COALESCE(ss.param_text, 'gave no kobs')
                    || COALESCE(' - ' || sr.param_text, ''), '; ')
                FROM probe_tc_fit_runs s
                {ss}
                {sr}
                WHERE s.rg_id = r.rg_id AND s.nt_id = r.nt_id AND s.valtype IS r.valtype
                  AND s.task_id IS r.task_id AND {s_rank} > {r_rank}
            )""".format(
        ss=_param_join("probe_tc_fit_params", "ss", "s", "diag:status"),
        sr=_param_join("probe_tc_fit_params", "sr", "s", "diag:reason"),
        s_rank=rank("s.fit_kind"), r_rank=rank("r.fit_kind"),
    )

    return """
SELECT
    x.fit_run_id,
    x.task_id,
    x.rg_id,
    x.rg_label,
    x.nt_id,
    x.site,
    x.base,
    x.valtype,
    x.model,
    x.created_at,
    x.best_fit_kind,
    x.best_round,
    x.reached_constrained,
    CASE
        WHEN x.site_note IS NOT NULL AND x.group_note IS NOT NULL THEN x.site_note || '; ' || x.group_note
        ELSE COALESCE(x.site_note, x.group_note)
    END AS round_note,
    x.construct_id,
    x.construct,
    x.buffer_id,
    x.buffer,
    x.temperature_c,
    x.replicate,
    x.probe,
    x.probe_conc_m,
    x.rt_protocol,
    CASE WHEN x.legacy THEN x.p_kobs * x.kdeg_per_s ELSE x.p_kobs END AS kobs_per_s,
    CASE
        WHEN x.legacy THEN NULL
        ELSE COALESCE(x.p_kobs_err, x.p_kobs * ABS(x.p_log_kobs_err))
    END AS kobs_err_per_s,
    CASE WHEN x.legacy THEN x.p_log_kobs + x.ln_kdeg ELSE x.p_log_kobs END AS ln_kobs,
    CASE WHEN x.legacy THEN NULL ELSE x.p_log_kobs_err END AS ln_kobs_err,
    x.kdeg_per_s,
    COALESCE(x.kdeg_err_direct, x.kdeg_per_s * ABS(x.ln_kdeg_err)) AS kdeg_err_per_s,
    x.ln_kdeg,
    x.ln_kdeg_err,
    CASE WHEN x.legacy THEN x.p_kobs ELSE x.p_kappa END AS kappa,
    CASE
        WHEN x.legacy THEN x.p_kobs * ABS(x.p_log_kobs_err)
        ELSE COALESCE(x.p_kappa_err, x.p_kappa * ABS(x.p_log_kappa_err))
    END AS kappa_err,
    CASE WHEN x.legacy THEN x.p_log_kobs ELSE x.p_log_kappa END AS ln_kappa,
    CASE WHEN x.legacy THEN x.p_log_kobs_err ELSE x.p_log_kappa_err END AS ln_kappa_err,
    x.p_fmod0 AS fmod0,
    x.p_log_fmod0 AS ln_fmod0,
    x.p_diag_r2 AS r2,
    x.p_diag_chisq AS chisq,
    CASE WHEN x.legacy THEN 'legacy_kappa_as_kobs' ELSE 'kappa_kobs' END AS rate_parameterization
FROM (
    SELECT
        r.id AS fit_run_id,
        r.task_id,
        r.rg_id,
        rg.rg_label,
        r.nt_id,
        mn.site,
        mn.base,
        r.valtype,
        r.model,
        r.created_at,
        r.fit_kind AS best_fit_kind,
        {round_name} AS best_round,
        CASE WHEN r.fit_kind = '{constrained}' THEN 1 ELSE 0 END AS reached_constrained,
        {group_note} AS group_note,
        {site_note} AS site_note,
        rx.construct_id,
        mc.disp_name AS construct,
        rx.buffer_id,
        COALESCE(mb.disp_name, mb.name) AS buffer,
        rx.temperature AS temperature_c,
        rx.replicate,
        rx.probe,
        rx.probe_concentration AS probe_conc_m,
        rx.rt_protocol,
        ({p_kappa}.param_numeric IS NULL AND {p_log_kappa}.param_numeric IS NULL) AS legacy,
        {kdeg} AS kdeg_per_s,
        {kdeg_err} AS kdeg_err_direct,
        {log_kdeg} AS ln_kdeg,
        {log_kdeg_err} AS ln_kdeg_err,
        {site_cols}
    FROM probe_tc_fit_runs r
    JOIN probe_reaction_groups rg ON rg.rg_id = r.rg_id
    JOIN meta_nucleotides mn ON mn.id = r.nt_id
    LEFT JOIN (
        SELECT rg_id,
               MIN(construct_id) AS construct_id,
               MIN(buffer_id) AS buffer_id,
               MIN(temperature) AS temperature,
               MIN(replicate) AS replicate,
               MIN(probe) AS probe,
               MIN(probe_concentration) AS probe_concentration,
               MIN(rt_protocol) AS rt_protocol
        FROM probe_reactions
        GROUP BY rg_id
    ) rx ON rx.rg_id = r.rg_id
    LEFT JOIN meta_constructs mc ON mc.id = rx.construct_id
    LEFT JOIN meta_buffers mb ON mb.id = rx.buffer_id
    LEFT JOIN probe_tc_fit_runs gr ON gr.id = (
        SELECT MAX(g.id) FROM probe_tc_fit_runs g
        WHERE g.rg_id = r.rg_id AND g.nt_id IS NULL AND g.task_id IS r.task_id
          AND g.fit_kind = r.fit_kind
    )
    LEFT JOIN probe_tc_fit_runs gt ON gt.id = (
        SELECT MAX(g.id) FROM probe_tc_fit_runs g
        JOIN probe_tc_fit_params ge ON ge.fit_run_id = g.id
             AND ge.param_name IN ('kdeg_err', 'log_kdeg_err') AND ge.param_numeric IS NOT NULL
        WHERE g.rg_id = r.rg_id AND g.nt_id IS NULL AND g.task_id IS r.task_id
    )
    {site_joins}
    {round_joins}
    {task_joins}
    WHERE r.nt_id IS NOT NULL AND ({where})
) x
""".format(
        round_name=best_fit.round_name_sql("r.fit_kind"),
        constrained=best_fit.ROUND_CONSTRAINED,
        group_note=group_note,
        site_note=site_note,
        p_kappa=_alias("kappa"),
        p_log_kappa=_alias("log_kappa"),
        kdeg=shared("kdeg"),
        kdeg_err=shared("kdeg_err"),
        log_kdeg=shared("log_kdeg"),
        log_kdeg_err=shared("log_kdeg_err"),
        site_cols=site_cols,
        site_joins=site_joins,
        round_joins=round_joins,
        task_joins=task_joins,
        where=where,
    ).strip()


def _probe_site_rates() -> str:
    return "CREATE VIEW v_probe_site_rates AS\n" + probe_site_fits_sql("r.is_best = 1")


V_PROBE_MODRATES = """
CREATE VIEW v_probe_modrates AS
SELECT
    s.id AS sample_id,
    s.sample_name,
    s.to_drop,
    fr.id AS fmod_run_id,
    fr.software_name,
    fr.software_version,
    fr.run_datetime,
    pr.id AS rxn_id,
    pr.rg_id,
    rg.rg_label,
    pr.construct_id,
    mc.disp_name AS construct,
    pr.buffer_id,
    COALESCE(mb.disp_name, mb.name) AS buffer,
    pr.temperature AS temperature_c,
    pr.replicate,
    pr.reaction_time AS reaction_time_s,
    pr.probe,
    pr.probe_concentration AS probe_conc_m,
    pr.treated,
    v.nt_id,
    mn.site,
    mn.base,
    v.valtype,
    v.fmod_val AS fmod,
    v.read_depth,
    v.outlier
FROM probe_fmod_runs fr
JOIN sequencing_samples s ON s.id = fr.s_id
JOIN probe_fmod_values v ON v.fmod_run_id = fr.id
JOIN meta_nucleotides mn ON mn.id = v.nt_id
LEFT JOIN probe_reactions pr ON pr.id = v.rxn_id
LEFT JOIN probe_reaction_groups rg ON rg.rg_id = pr.rg_id
LEFT JOIN meta_constructs mc ON mc.id = pr.construct_id
LEFT JOIN meta_buffers mb ON mb.id = pr.buffer_id
WHERE fr.id = (SELECT MAX(latest.id) FROM probe_fmod_runs latest WHERE latest.s_id = fr.s_id)
""".strip()


def _nmr_units_case() -> str:
    whens = []
    for domain, params in dictionary.PARAM_DICTIONARY.items():
        if not domain.startswith("nmr."):
            continue
        spec = params.get("k_value")
        if spec and spec[1]:
            whens.append("WHEN '%s' THEN '%s'" % (domain[len("nmr."):], spec[1]))
    return "CASE n.plugin %s ELSE NULL END" % " ".join(whens)


def _nmr_rates() -> str:
    states = _sql_list(NMR_COMPLETED_STATES)
    joins = "\n".join(
        _param_join("nmr_fit_params", alias, "n", name)
        for alias, name in (("kv", "k_value"), ("ke", "k_error"), ("r2", "r2"), ("kd", "k_deg"))
    )
    return """
CREATE VIEW v_nmr_rates AS
SELECT
    n.id AS fit_run_id,
    n.task_id,
    n.nmr_reaction_id,
    nr.reaction_type,
    n.plugin,
    n.model,
    n.species,
    nr.temperature AS temperature_c,
    nr.replicate,
    nr.probe,
    nr.probe_conc AS probe_conc_m,
    nr.substrate,
    nr.buffer_id,
    COALESCE(mb.disp_name, mb.name) AS buffer,
    kv.param_numeric AS k_value,
    ke.param_numeric AS k_error,
    COALESCE(kv.units, {units}) AS k_units,
    kd.param_numeric AS kdeg_per_s,
    r2.param_numeric AS r2,
    n.status,
    n.finished_at
FROM nmr_fit_runs n
JOIN nmr_reactions nr ON nr.id = n.nmr_reaction_id
LEFT JOIN meta_buffers mb ON mb.id = nr.buffer_id
{joins}
WHERE n.status IN ({states})
  AND NOT EXISTS (
      SELECT 1 FROM nmr_fit_runs newer
      WHERE newer.nmr_reaction_id = n.nmr_reaction_id
        AND newer.plugin = n.plugin
        AND newer.species IS n.species
        AND newer.model IS n.model
        AND newer.status IN ({states})
        AND newer.id > n.id
  )
""".format(units=_nmr_units_case(), joins=joins, states=states).strip()


def _tempgrad_fit_name(run: str) -> str:
    return (
        "(SELECT COALESCE(MAX(CASE WHEN fn.param_name = 'request:fit_name' THEN fn.param_text END), "
        "MAX(CASE WHEN fn.param_name = 'meta:fit_name' THEN fn.param_text END)) "
        "FROM tempgrad_fit_params fn WHERE fn.fit_run_id = %s.id "
        "AND fn.param_name IN ('request:fit_name', 'meta:fit_name'))" % run
    )


def _tempgrad_fits() -> str:
    params = (
        ("ea", "activation_energy_kcal_per_mol"),
        ("ea_err", "activation_energy_err_kcal_per_mol"),
        ("slope", "slope"),
        ("slope_err", "slope_err"),
        ("icpt", "intercept"),
        ("icpt_err", "intercept_err"),
        ("dh", "f"),
        ("dh_err", "f_err"),
        ("tm", "g"),
        ("tm_err", "g_err"),
        ("r2", "diag:r2"),
    )
    joins = "\n".join(_param_join("tempgrad_fit_params", alias, "t", name) for alias, name in params)
    return """
CREATE VIEW v_tempgrad_fits AS
SELECT
    t.id AS fit_run_id,
    t.task_id,
    t.fit_kind,
    t.data_source,
    {fit_name} AS fit_name,
    t.target_label,
    t.scope_kind,
    t.scope_id,
    t.rg_id,
    t.tg_id,
    t.nt_id,
    mn.site,
    mn.base,
    t.created_at,
    CASE WHEN t.fit_kind = 'arrhenius' THEN ea.param_numeric END AS ea_kcal_per_mol,
    CASE WHEN t.fit_kind = 'arrhenius' THEN ea_err.param_numeric END AS ea_err_kcal_per_mol,
    CASE WHEN t.fit_kind = 'arrhenius' THEN slope.param_numeric END AS slope_k,
    CASE WHEN t.fit_kind = 'arrhenius' THEN slope_err.param_numeric END AS slope_err_k,
    CASE WHEN t.fit_kind = 'arrhenius' THEN icpt.param_numeric END AS intercept_ln_per_s,
    CASE WHEN t.fit_kind = 'arrhenius' THEN icpt_err.param_numeric END AS intercept_err_ln_per_s,
    CASE WHEN t.fit_kind = 'two_state_melt' THEN dh.param_numeric END AS dh_kcal_per_mol,
    CASE WHEN t.fit_kind = 'two_state_melt' THEN dh_err.param_numeric END AS dh_err_kcal_per_mol,
    CASE WHEN t.fit_kind = 'two_state_melt' THEN tm.param_numeric END AS tm_c,
    CASE WHEN t.fit_kind = 'two_state_melt' THEN tm_err.param_numeric END AS tm_err_c,
    r2.param_numeric AS r2
FROM tempgrad_fit_runs t
LEFT JOIN meta_nucleotides mn ON mn.id = t.nt_id
{joins}
WHERE NOT EXISTS (
    SELECT 1 FROM tempgrad_fit_runs newer
    WHERE newer.fit_kind = t.fit_kind
      AND newer.data_source IS t.data_source
      AND newer.target_label IS t.target_label
      AND {newer_name} IS {fit_name}
      AND newer.id > t.id
)
""".format(
        fit_name=_tempgrad_fit_name("t"),
        newer_name=_tempgrad_fit_name("newer"),
        joins=joins,
    ).strip()


def view_definitions() -> List[Tuple[str, str]]:
    return [
        ("v_probe_site_rates", _probe_site_rates()),
        ("v_probe_modrates", V_PROBE_MODRATES),
        ("v_nmr_rates", _nmr_rates()),
        ("v_tempgrad_fits", _tempgrad_fits()),
    ]


# (meaning, units) of each view column. Units follow nerd/db/dictionary.py.
_C = dictionary
ViewColumn = Tuple[str, Optional[str]]
_ROUND_VALUES = "free, global, global_profiled or constrained"

VIEW_DICTIONARY: Dict[str, Dict[str, ViewColumn]] = {
    "v_probe_site_rates": {
        "fit_run_id": ("probe_tc_fit_runs.id of the best fit for the site.", None),
        "task_id": ("core_tasks.id of the task that wrote the fit.", None),
        "rg_id": ("probe_reaction_groups.rg_id.", None),
        "rg_label": ("Reaction group label.", None),
        "nt_id": ("meta_nucleotides.id.", None),
        "site": ("Nucleotide position in the construct (1-based).", None),
        "base": ("Nucleotide base.", None),
        "valtype": ("Value type fitted, such as modrate.", None),
        "model": ("Fit model.", None),
        "created_at": ("UTC timestamp when the fit was written.", None),
        "best_fit_kind": ("fit_kind of the best fit (round1_free ... round3_constrained).", None),
        "best_round": ("Round the best fit stopped at: %s." % _ROUND_VALUES, None),
        "reached_constrained": ("1 when the best fit is from the constrained round.", None),
        "round_note": (
            "Stored status and note of the later rounds of the same task, and the reason a later "
            "per-site fit gave no kobs; NULL when no later round was stored.", None,
        ),
        "construct_id": ("meta_constructs.id.", None),
        "construct": ("Construct display name.", None),
        "buffer_id": ("meta_buffers.id.", None),
        "buffer": ("Buffer display name.", None),
        "temperature_c": ("Reaction temperature.", _C.CELSIUS),
        "replicate": ("Replicate number.", None),
        "probe": ("Chemical probe.", None),
        "probe_conc_m": ("Probe concentration.", _C.MOLAR),
        "rt_protocol": ("Reverse-transcription protocol.", None),
        "kobs_per_s": ("Observed probe reaction rate constant kobs.", _C.PER_S),
        "kobs_err_per_s": ("Standard error of kobs.", _C.PER_S),
        "ln_kobs": ("Natural log of kobs.", _C.LN_PER_S),
        "ln_kobs_err": ("Standard error of ln_kobs.", _C.LN_PER_S),
        "kdeg_per_s": ("Probe degradation rate constant (site value, else the shared round value).", _C.PER_S),
        "kdeg_err_per_s": ("Standard error of kdeg.", _C.PER_S),
        "ln_kdeg": ("Natural log of kdeg.", _C.LN_PER_S),
        "ln_kdeg_err": ("Standard error of ln_kdeg.", _C.LN_PER_S),
        "kappa": ("kobs/kdeg.", _C.DIMENSIONLESS),
        "kappa_err": ("Standard error of kappa.", _C.DIMENSIONLESS),
        "ln_kappa": ("Natural log of kappa.", _C.LN_DIMENSIONLESS),
        "ln_kappa_err": ("Standard error of ln_kappa.", _C.LN_DIMENSIONLESS),
        "fmod0": ("Background fraction modified at time zero.", _C.DIMENSIONLESS),
        "ln_fmod0": ("Natural log of fmod0.", _C.LN_DIMENSIONLESS),
        "r2": ("Coefficient of determination of the fit.", _C.DIMENSIONLESS),
        "chisq": ("Chi-square of the fit.", None),
        "rate_parameterization": (
            "kappa_kobs, or legacy_kappa_as_kobs for engines before 0.2 that stored kappa "
            "under the kobs names.", None,
        ),
    },
    "v_probe_modrates": {
        "sample_id": ("sequencing_samples.id.", None),
        "sample_name": ("Sample name.", None),
        "to_drop": ("1 when the sample is excluded from analysis.", None),
        "fmod_run_id": ("probe_fmod_runs.id of the sample's latest mut_count run.", None),
        "software_name": ("Mutation-counting software.", None),
        "software_version": ("Software version.", None),
        "run_datetime": ("When the software ran.", None),
        "rxn_id": ("probe_reactions.id.", None),
        "rg_id": ("probe_reaction_groups.rg_id.", None),
        "rg_label": ("Reaction group label.", None),
        "construct_id": ("meta_constructs.id.", None),
        "construct": ("Construct display name.", None),
        "buffer_id": ("meta_buffers.id.", None),
        "buffer": ("Buffer display name.", None),
        "temperature_c": ("Reaction temperature.", _C.CELSIUS),
        "replicate": ("Replicate number.", None),
        "reaction_time_s": ("Probe reaction time.", _C.SECONDS),
        "probe": ("Chemical probe.", None),
        "probe_conc_m": ("Probe concentration.", _C.MOLAR),
        "treated": ("1 for probe-treated, 0 for untreated control.", None),
        "nt_id": ("meta_nucleotides.id.", None),
        "site": ("Nucleotide position in the construct (1-based).", None),
        "base": ("Nucleotide base.", None),
        "valtype": ("Value type, such as modrate or GAmodrate.", None),
        "fmod": ("Fraction modified at the nucleotide.", _C.DIMENSIONLESS),
        "read_depth": ("Read depth at the nucleotide.", None),
        "outlier": ("1 when the value is flagged as an outlier.", None),
    },
    "v_nmr_rates": {
        "fit_run_id": ("nmr_fit_runs.id of the latest completed fit.", None),
        "task_id": ("core_tasks.id of the task that wrote the fit.", None),
        "nmr_reaction_id": ("nmr_reactions.id.", None),
        "reaction_type": ("NMR reaction type.", None),
        "plugin": ("NMR fit plugin.", None),
        "model": ("Fit model.", None),
        "species": ("Species fitted.", None),
        "temperature_c": ("Reaction temperature.", _C.CELSIUS),
        "replicate": ("Replicate number.", None),
        "probe": ("Chemical probe.", None),
        "probe_conc_m": ("Probe concentration.", _C.MOLAR),
        "substrate": ("Substrate.", None),
        "buffer_id": ("meta_buffers.id.", None),
        "buffer": ("Buffer display name.", None),
        "k_value": ("Fitted rate constant; its units depend on the plugin and are in k_units.", None),
        "k_error": ("Standard error of k_value, in k_units.", None),
        "k_units": ("Units of k_value and k_error.", None),
        "kdeg_per_s": ("Probe degradation rate fitted alongside k_add (adduction fits only).", _C.PER_S),
        "r2": ("Coefficient of determination of the fit.", _C.DIMENSIONLESS),
        "status": ("Fit status.", None),
        "finished_at": ("UTC finish time.", None),
    },
    "v_tempgrad_fits": {
        "fit_run_id": ("tempgrad_fit_runs.id of the latest fit for the target.", None),
        "task_id": ("core_tasks.id of the task that wrote the fit.", None),
        "fit_kind": ("Temperature-gradient fit mode: arrhenius or two_state_melt.", None),
        "data_source": ("Where the input rates came from.", None),
        "fit_name": ("fit_name given in the workflow config, if any.", None),
        "target_label": ("Series label.", None),
        "scope_kind": ("Kind of scope the fit covers.", None),
        "scope_id": ("Identifier of the scope.", None),
        "rg_id": ("probe_reaction_groups.rg_id.", None),
        "tg_id": ("probe_tempgrad_groups.tg_id.", None),
        "nt_id": ("meta_nucleotides.id.", None),
        "site": ("Nucleotide position in the construct (1-based).", None),
        "base": ("Nucleotide base.", None),
        "created_at": ("UTC timestamp when the fit was written.", None),
        "ea_kcal_per_mol": ("Arrhenius activation energy Ea = -slope * R.", _C.KCAL_PER_MOL),
        "ea_err_kcal_per_mol": ("Standard error of Ea.", _C.KCAL_PER_MOL),
        "slope_k": ("Arrhenius slope of ln(k) against 1/T (equals -Ea/R).", _C.KELVIN),
        "slope_err_k": ("Standard error of the slope.", _C.KELVIN),
        "intercept_ln_per_s": ("Arrhenius intercept (ln of the pre-exponential factor).", _C.LN_PER_S),
        "intercept_err_ln_per_s": ("Standard error of the intercept.", _C.LN_PER_S),
        "dh_kcal_per_mol": ("Two-state unfolding enthalpy (van 't Hoff ΔH).", _C.KCAL_PER_MOL),
        "dh_err_kcal_per_mol": ("Standard error of ΔH.", _C.KCAL_PER_MOL),
        "tm_c": ("Two-state melting temperature Tm.", _C.CELSIUS),
        "tm_err_c": ("Standard error of Tm.", _C.CELSIUS),
        "r2": ("Coefficient of determination of the fit.", _C.DIMENSIONLESS),
    },
}
