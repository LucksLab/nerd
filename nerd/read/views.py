"""The views a project reader builds on its connection, as TEMP views.

A reader's connection sees the project's stores either attached one per
schema, or merged into one database when there are more files than SQLite
lets a connection attach (:mod:`nerd.read.reader`). Either way, a
:class:`Layout` names the schemas that hold inputs, results and tasks, and
every view below is generated from it. SQLite only lets TEMP views refer to
other schemas, so every view is TEMP and lives only on the reader's
connection; nothing is written to any store.

Three layers:

* **Store tables.** One TEMP view per store table, named like the table
  (``samples``, ``results``, ``mut_count_values``, ...), joining the
  table across files: results tables are ``UNION ALL`` of every results
  file; input, registry and task tables keep the first row per primary key
  (a saved store repeats the inputs it uses). ``nerd_meta`` differs per
  file, so it has no view; the TEMP table ``nerd_files`` lists the files.
* **Inputs.** ``v_samples`` and ``v_reaction_groups``: conditions joined
  and named, with units in the column names.
* **Results.** ``v_results`` and ``v_result_uses`` (headers and uses of
  every result), and one view per kind of value. Each value view comes in
  two forms: ``v_<name>`` keeps the **default selection**, the most recent
  usable result per (step, subject) across everyone, and ``v_<name>_all``
  keeps every result of every version and status. Rows carry ``owner``,
  ``version``, ``result_id``, ``created_at`` and ``source`` (``results``
  or ``saved``).

Value views are built per results schema (one ``UNION ALL`` arm per file),
so each arm joins its payload to its own header through the file's own
indexes; inputs are joined through the store-table views. The default
selection is a filter inside each arm, never a scan of the whole union.

The views use no SQL math functions (SQLite may be built without them):
:func:`nerd.read.values.complete_rates` fills the few values that need
``exp`` or ``log``. They use the JSON functions, built into SQLite since
3.38.
"""

from __future__ import annotations

import functools
import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from nerd.store import dictionary as store_dictionary
from nerd.store import schema

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    """A schema holding results, and the role of the file(s) behind it."""

    schema: str
    role: str


@dataclass(frozen=True)
class Layout:
    """Which schemas of the reader's connection hold what.

    ``inputs`` and ``tasks`` are in priority order: when two files hold a
    row with the same primary key, the first wins.
    """

    inputs: Tuple[str, ...]
    results: Tuple[Arm, ...]
    tasks: Tuple[str, ...]
    #: (schema, table) pairs a file lacks because it was written before the table existed.
    missing: Tuple[Tuple[str, str], ...] = ()

    @property
    def dictionary(self) -> str:
        return self.inputs[0]

    def having(self, table: str, schemas: Sequence[str]) -> List[str]:
        """The schemas of ``schemas`` whose file has ``table``."""
        return [name for name in schemas if (name, table) not in self.missing]


#: Statuses whose payload is used by default.
USABLE = schema.USABLE_STATUSES
#: Order of preference between copies of one result: the working file first.
SOURCE_RANK = {"results": 0, "saved": 1}

#: Rounds of a timecourse fit: fit_kind -> (rank, short name). Pinned to
#: nerd.pipeline.plugins.timecourse by tests/test_read_views.py, so the read
#: layer need not import the fitting engines.
ROUNDS: Dict[str, Tuple[int, str]] = {
    "round1_free": (1, "free"),
    "round2_global": (2, "global"),
    "round2_global_profiled": (2, "global_profiled"),
    "round3_constrained": (3, "constrained"),
}
ROUND_CONSTRAINED = "round3_constrained"
#: The status matrix's one-letter rounds, as the timecourse QC writes them.
ROUND_LETTERS: Dict[str, str] = {
    "round1_free": "F", "round2_global": "G", "round2_global_profiled": "G", "round3_constrained": "C",
}
ROUND_LETTER_RANK: Dict[str, int] = {"F": 1, "G": 2, "C": 3}
ROUND_LETTER_NAMES: Dict[str, str] = {"F": "free", "G": "global", "C": "constrained"}


def q(name: str) -> str:
    """A quoted SQL identifier."""
    return '"%s"' % str(name).replace('"', '""')


def _literal(value: str) -> str:
    return "'%s'" % str(value).replace("'", "''")


def _in_list(values: Sequence[str]) -> str:
    return "(%s)" % ", ".join(_literal(v) for v in values)


@functools.lru_cache(maxsize=1)
def table_info() -> Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]]:
    """Store table -> (columns, primary key columns), read from the store DDL."""
    conn = sqlite3.connect(":memory:")
    try:
        schema.create_tables(conn)
        info = {}
        for name in schema.TABLE_NAMES:
            rows = conn.execute("PRAGMA table_info(%s)" % q(name)).fetchall()
            columns = tuple(str(row[1]) for row in rows)
            key = tuple(str(row[1]) for row in sorted((r for r in rows if r[5]), key=lambda r: r[5]))
            info[name] = (columns, key)
        return info
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Store tables across files
# ---------------------------------------------------------------------------

def _no_rows(table: str) -> str:
    """An empty SELECT with ``table``'s columns: no file being read has the table yet."""
    columns, _ = table_info()[table]
    return "SELECT %s WHERE 0" % ", ".join("NULL AS %s" % q(c) for c in columns)


def _first_wins(table: str, arms: Sequence[str]) -> str:
    if not arms:
        return _no_rows(table)
    columns, key = table_info()[table]
    cols = ", ".join("t.%s" % q(c) for c in columns)
    parts = []
    for index, arm in enumerate(arms):
        part = "SELECT %s FROM %s.%s t" % (cols, q(arm), q(table))
        earlier = [
            "NOT EXISTS (SELECT 1 FROM %s.%s e WHERE %s)" % (
                q(prior), q(table), " AND ".join("e.%s IS t.%s" % (q(k), q(k)) for k in key))
            for prior in arms[:index]
        ]
        if earlier:
            part += " WHERE " + " AND ".join(earlier)
        parts.append(part)
    return "\nUNION ALL\n".join(parts)


def _every_row(table: str, arms: Sequence[str]) -> str:
    if not arms:
        return _no_rows(table)
    columns, _ = table_info()[table]
    cols = ", ".join("t.%s" % q(c) for c in columns)
    return "\nUNION ALL\n".join("SELECT %s FROM %s.%s t" % (cols, q(arm), q(table)) for arm in arms)


def store_table_views(layout: Layout) -> List[Tuple[str, str]]:
    """One TEMP view per store table (except nerd_meta), named like the table."""
    views = []
    result_schemas = list(dict.fromkeys(arm.schema for arm in layout.results))
    for name, group, _ in schema.TABLES:
        if name == "nerd_meta":
            continue
        if group == schema.META:
            sql = _every_row(name, layout.having(name, [layout.dictionary]))
        elif group in (schema.REGISTRY, schema.INPUTS):
            sql = _first_wins(name, layout.having(name, layout.inputs))
        elif group == schema.TASKS:
            sql = _first_wins(name, layout.having(name, layout.tasks))
        else:
            sql = _every_row(name, layout.having(name, result_schemas))
        views.append((name, sql))
    return views


# ---------------------------------------------------------------------------
# Shared SQL pieces
# ---------------------------------------------------------------------------

def basename_sql(expr: str) -> str:
    """The part of a ``/`` path after its last ``/`` (SQLite has no basename)."""
    return "replace({e}, rtrim({e}, replace({e}, '/', '')), '')".format(e=expr)


def round_rank_sql(column: str) -> str:
    whens = " ".join("WHEN %s THEN %d" % (_literal(k), rank) for k, (rank, _) in ROUNDS.items())
    return "(CASE %s %s ELSE 0 END)" % (column, whens)


def round_name_sql(column: str) -> str:
    whens = " ".join("WHEN %s THEN %s" % (_literal(k), _literal(name)) for k, (_, name) in ROUNDS.items())
    return "(CASE %s %s ELSE %s END)" % (column, whens, column)


def subject_label_sql(kind: str, ident: str) -> str:
    """A readable label for a subject or used input: sample name, group label, NMR folder, series key."""
    return (
        "(CASE {k} "
        "WHEN 'sample' THEN (SELECT sample_name FROM temp.samples WHERE id = {i}) "
        "WHEN 'derived_sample' THEN (SELECT child_name FROM temp.derived_samples WHERE id = {i}) "
        "WHEN 'reaction_group' THEN (SELECT label FROM temp.reaction_groups WHERE id = {i}) "
        "WHEN 'nmr_reaction' THEN (SELECT {base} FROM temp.nmr_reactions WHERE id = {i}) "
        "ELSE {i} END)"
    ).format(k=kind, i=ident, base=basename_sql("kinetic_data_dir"))


def _additives_sql(link_table: str, owner_column: str, owner_id: str) -> str:
    """``ZTP:1mM;MgCl2:10mM``: a sample's or NMR reaction's additives, by additive name."""
    return (
        "(SELECT group_concat(item, ';') FROM (SELECT a.name || ':' || printf('%g', x.concentration) || x.unit "
        "AS item FROM temp.{link} x JOIN temp.additives a ON a.id = x.additive_id "
        "WHERE x.{owner} = {owner_id} ORDER BY a.name))"
    ).format(link=link_table, owner=owner_column, owner_id=owner_id)


def _param_join(table: str, alias: str, fit: str, name: str, arm: str) -> str:
    return ("LEFT JOIN {s}.{t} {a} ON {a}.result_id = {f}.result_id AND {a}.fit_index = {f}.fit_index "
            "AND {a}.param_name = {n}").format(s=q(arm), t=table, a=alias, f=fit, n=_literal(name))


def _alias(name: str) -> str:
    return "p_" + name.replace(":", "_")


def _arm_filter(arm: Arm, selection: Optional[str]) -> str:
    """Keep only the selected results in one arm (``selection`` yields result_id, source)."""
    if selection is None:
        return ""
    return " AND r.id IN (SELECT result_id FROM (%s) WHERE source = %s)" % (selection, _literal(arm.role))


def _arms(layout: Layout, arm_sql, selection: Optional[str]) -> str:
    return "\nUNION ALL\n".join(arm_sql(arm, _arm_filter(arm, selection)) for arm in layout.results)


def _header(arm: Arm) -> str:
    return ("r.id AS result_id, r.owner, r.version, r.status, r.pick, r.created_at, r.task_id, "
            "%s AS source" % _literal(arm.role))


_X_HEADER = "x.result_id, x.owner, x.version, x.status, x.pick, x.created_at, x.task_id, x.source"


# ---------------------------------------------------------------------------
# Selection: the most recent usable result per (step, subject)
# ---------------------------------------------------------------------------

def ranked_sql(where: str = "1", *, every_version: bool = False, by_version: bool = False) -> str:
    """Results among the headers matching ``where``: the selected one per (step, subject).

    Yields ``result_id, source, step, subject_kind, subject_id``. The rule is
    A3's (:meth:`nerd.steps.stores.ResultsFiles.latest`): each person's
    newest result (by ``created_at``, then version; by version first when
    ``by_version``, as A3 does for one owner), then the newest of those
    across people (by ``created_at``, then the larger result ID), so a
    reader and a step that chose "the most recent" agree. A copy of a
    result in a saved store loses to the working file's. With
    ``every_version``, every matching result.
    """
    columns = "result_id, source, step, subject_kind, subject_id"
    if every_version:
        return "SELECT %s FROM temp._nerd_headers WHERE %s" % (columns, where)
    owner_order = "version DESC, created_at DESC" if by_version else "created_at DESC, version DESC"
    return (
        "SELECT {c} FROM (\n"
        "  SELECT {c}, ROW_NUMBER() OVER (PARTITION BY step, subject_kind, subject_id "
        "ORDER BY created_at DESC, result_id DESC, source_rank) AS newest\n"
        "  FROM (\n"
        "    SELECT {c}, created_at, source_rank, ROW_NUMBER() OVER (PARTITION BY step, subject_kind, "
        "subject_id, owner ORDER BY {o}, source_rank) AS owner_newest\n"
        "    FROM temp._nerd_headers WHERE {w}\n"
        "  ) WHERE owner_newest = 1\n"
        ") WHERE newest = 1"
    ).format(c=columns, w=where, o=owner_order)


LATEST_SELECTION = "SELECT result_id, source FROM temp._nerd_latest"


def _headers(layout: Layout) -> str:
    return "\nUNION ALL\n".join(
        "SELECT id AS result_id, step, subject_kind, subject_id, owner, version, settings_json, settings_hash, "
        "uses_hash, task_id, status, message, pick, picked_at, created_at, {role} AS source, {rank} AS source_rank "
        "FROM {s}.results".format(role=_literal(arm.role), rank=SOURCE_RANK.get(arm.role, 9), s=q(arm.schema))
        for arm in layout.results
    )


def _latest() -> str:
    return ranked_sql("status IN %s" % _in_list(USABLE))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _sample_columns(alias: str) -> str:
    s = alias
    return (
        "{s}.sequencing_run_id, sr.run_name AS sequencing_run, {s}.construct_id, c.disp_name AS construct, "
        "{s}.buffer_id, COALESCE(b.disp_name, b.name) AS buffer, {s}.probe_id, p.name AS probe, "
        "{s}.probe_concentration_m, {s}.temperature_c, {s}.reaction_time_s, {s}.treated, {s}.replicate, "
        "{s}.rt_protocol, {s}.done_by, "
        "(SELECT CASE WHEN COUNT(DISTINCT pe.id) = 1 THEN MIN(pe.id) END FROM temp.people pe "
        "WHERE pe.id = {s}.done_by OR pe.netid = lower({s}.done_by) OR lower(pe.name) = lower({s}.done_by)) "
        "AS done_by_person, "
        "{additives} AS additives, "
        "(SELECT group_concat(label, ';') FROM (SELECT g.label FROM temp.reaction_group_members m "
        "JOIN temp.reaction_groups g ON g.id = m.group_id WHERE m.sample_id = {s}.id ORDER BY g.label)) "
        "AS reaction_groups, "
        "{s}.fq_source, {s}.fq_dir, {s}.r1_file, {s}.r2_file"
    ).format(s=s, additives=_additives_sql("sample_additives", "sample_id", "%s.id" % s))


_SAMPLE_JOINS = (
    "LEFT JOIN temp.sequencing_runs sr ON sr.id = s.sequencing_run_id "
    "LEFT JOIN temp.constructs c ON c.id = s.construct_id "
    "LEFT JOIN temp.buffers b ON b.id = s.buffer_id "
    "LEFT JOIN temp.probes p ON p.id = s.probe_id"
)


def _v_samples() -> str:
    return (
        "SELECT s.id AS sample_id, 'sample' AS sample_kind, s.sample_name, NULL AS parent_sample_id, {cols} "
        "FROM temp.samples s {joins}\n"
        "UNION ALL\n"
        "SELECT d.id AS sample_id, 'derived_sample' AS sample_kind, d.child_name AS sample_name, "
        "d.parent_sample_id, {cols} FROM temp.derived_samples d JOIN temp.samples s ON s.id = d.parent_sample_id "
        "{joins}"
    ).format(cols=_sample_columns("s"), joins=_SAMPLE_JOINS)


def _v_reaction_groups() -> str:
    return (
        "SELECT g.id AS rg_id, g.label AS rg_label, g.varies, g.construct_id, c.disp_name AS construct, "
        "g.buffer_id, COALESCE(b.disp_name, b.name) AS buffer, g.probe_id, p.name AS probe, "
        "g.probe_concentration_m, g.temperature_c, g.reaction_time_s, g.rt_protocol, "
        "a.replicate, "
        "(SELECT group_concat(rep, ',') FROM (SELECT DISTINCT s2.replicate AS rep FROM temp.reaction_group_members m2 "
        "JOIN temp.samples s2 ON s2.id = m2.sample_id WHERE m2.group_id = g.id AND s2.treated = 1 ORDER BY rep)) "
        "AS replicates, "
        "a.additives, COALESCE(a.n_samples, 0) AS n_samples, COALESCE(a.n_treated, 0) AS n_treated, "
        "COALESCE(a.n_samples, 0) - COALESCE(a.n_treated, 0) AS n_untreated "
        "FROM temp.reaction_groups g "
        "LEFT JOIN temp.constructs c ON c.id = g.construct_id "
        "LEFT JOIN temp.buffers b ON b.id = g.buffer_id "
        "LEFT JOIN temp.probes p ON p.id = g.probe_id "
        "LEFT JOIN (SELECT m.group_id, COUNT(*) AS n_samples, SUM(s.treated) AS n_treated, "
        "MIN(CASE WHEN s.treated = 1 THEN s.replicate END) AS replicate, "
        "CASE WHEN COUNT(DISTINCT CASE WHEN s.treated = 1 THEN COALESCE(s.additives, '') END) = 1 "
        "THEN MAX(CASE WHEN s.treated = 1 THEN s.additives END) END AS additives "
        "FROM temp.reaction_group_members m JOIN temp.v_samples s ON s.sample_id = m.sample_id "
        "AND s.sample_kind = 'sample' GROUP BY m.group_id) a ON a.group_id = g.id"
    )


# ---------------------------------------------------------------------------
# Results: headers and uses
# ---------------------------------------------------------------------------

def results_sql(layout: Layout) -> str:
    """``v_results``: every result header, its lineage and use counts, and whether it is the default."""
    def arm_sql(arm: Arm, _filter: str) -> str:
        s = q(arm.schema)
        return (
            "SELECT r.id AS result_id, r.step, r.subject_kind, r.subject_id, r.owner, r.version, r.status, "
            "r.message, r.pick, r.picked_at, r.created_at, r.task_id, r.settings_json, r.settings_hash, "
            "r.uses_hash, {role} AS source, "
            "(SELECT COUNT(*) FROM {s}.result_uses u WHERE u.result_id = r.id) AS n_uses, "
            "(SELECT COUNT(*) FROM {s}.result_qc qc WHERE qc.result_id = r.id AND qc.status = 'warn') AS qc_warn, "
            "(SELECT COUNT(*) FROM {s}.result_qc qc WHERE qc.result_id = r.id AND qc.status = 'fail') AS qc_fail "
            "FROM {s}.results r"
        ).format(s=s, role=_literal(arm.role))

    return (
        "SELECT x.result_id, x.step, x.subject_kind, x.subject_id, {label} AS subject_label, x.owner, x.version, "
        "MAX(x.version) OVER (PARTITION BY x.owner, x.step, x.subject_kind, x.subject_id) AS latest_version, "
        "COUNT(*) OVER (PARTITION BY x.step, x.subject_kind, x.subject_id) AS n_results, "
        "x.status, x.message, x.pick, x.picked_at, x.created_at, x.task_id, "
        "CASE WHEN l.result_id IS NULL THEN 0 ELSE 1 END AS is_latest, "
        "x.n_uses, COALESCE(ub.n_used_by, 0) AS n_used_by, x.qc_warn, x.qc_fail, "
        "x.settings_json, x.settings_hash, x.uses_hash, x.source\n"
        "FROM (\n{arms}\n) x\n"
        "LEFT JOIN temp._nerd_latest l ON l.result_id = x.result_id AND l.source = x.source\n"
        "LEFT JOIN (SELECT used_id, COUNT(DISTINCT result_id) AS n_used_by FROM temp.result_uses "
        "WHERE used_kind = 'result' GROUP BY used_id) ub ON ub.used_id = x.result_id"
    ).format(label=subject_label_sql("x.subject_kind", "x.subject_id"), arms=_arms(layout, arm_sql, None))


def result_uses_sql(layout: Layout) -> str:
    """``v_result_uses``: what each result uses, with the used result or input resolved across files."""
    def arm_sql(arm: Arm, _filter: str) -> str:
        s = q(arm.schema)
        return (
            "SELECT u.result_id, r.step, r.owner, r.version, {role} AS source, u.used_kind, u.used_id, u.role "
            "FROM {s}.result_uses u JOIN {s}.results r ON r.id = u.result_id"
        ).format(s=s, role=_literal(arm.role))

    exists = " ".join(
        "WHEN %s THEN EXISTS (SELECT 1 FROM temp.%s WHERE id = x.used_id)" % (_literal(kind), table)
        for kind, table in (("sample", "samples"), ("derived_sample", "derived_samples"),
                            ("reaction_group", "reaction_groups"), ("nmr_reaction", "nmr_reactions"))
    )
    return (
        "SELECT x.result_id, x.step, x.owner, x.version, x.source, x.used_kind, x.used_id, x.role, "
        "h.step AS used_step, h.owner AS used_owner, h.version AS used_version, h.status AS used_status, "
        "h.subject_kind AS used_subject_kind, h.subject_id AS used_subject_id, "
        "CASE WHEN x.used_kind = 'result' THEN {result_label} ELSE {input_label} END AS used_label, "
        "CASE x.used_kind WHEN 'result' THEN h.result_id IS NOT NULL {exists} ELSE 0 END AS resolved\n"
        "FROM (\n{arms}\n) x\n"
        "LEFT JOIN temp._nerd_headers h ON x.used_kind = 'result' AND h.result_id = x.used_id "
        "AND h.source_rank = (SELECT MIN(z.source_rank) FROM temp._nerd_headers z WHERE z.result_id = x.used_id)"
    ).format(result_label=subject_label_sql("h.subject_kind", "h.subject_id"),
             input_label=subject_label_sql("x.used_kind", "x.used_id"), exists=exists,
             arms=_arms(layout, arm_sql, None))


# ---------------------------------------------------------------------------
# Results: values
# ---------------------------------------------------------------------------

def mut_count_sql(layout: Layout, selection: Optional[str]) -> str:
    """Per-nucleotide reactivities of mut_count results, with the sample's conditions."""
    def arm_sql(arm: Arm, keep: str) -> str:
        s = q(arm.schema)
        return (
            "SELECT {header}, r.subject_id AS sample_id, v.valtype, v.site, v.fmod, v.read_depth, v.outlier, "
            "d.software_name, d.software_version, d.run_datetime "
            "FROM {s}.results r JOIN {s}.mut_count_values v ON v.result_id = r.id "
            "LEFT JOIN {s}.mut_count_details d ON d.result_id = r.id "
            "WHERE r.step = 'mut_count'{keep}"
        ).format(header=_header(arm), s=s, keep=keep)

    return (
        "SELECT {x}, x.sample_id, s.sample_kind, s.sample_name, s.parent_sample_id, s.sequencing_run, "
        "s.construct_id, s.construct, s.buffer_id, s.buffer, s.probe_id, s.probe, s.probe_concentration_m, "
        "s.temperature_c, s.reaction_time_s, s.treated, s.replicate, s.rt_protocol, s.done_by, s.additives, "
        "s.reaction_groups, x.site, n.base, n.base_region, x.valtype, x.fmod, x.read_depth, x.outlier, "
        "x.software_name, x.software_version, x.run_datetime\n"
        "FROM (\n{arms}\n) x\n"
        "LEFT JOIN temp.v_samples s ON s.sample_id = x.sample_id\n"
        "LEFT JOIN temp.nucleotides n ON n.construct_id = s.construct_id AND n.site = x.site"
    ).format(x=_X_HEADER, arms=_arms(layout, arm_sql, selection))


_TIMECOURSE_PARAMS = (
    "kobs", "kobs_err", "log_kobs", "log_kobs_err",
    "kdeg", "kdeg_err", "log_kdeg", "log_kdeg_err",
    "kappa", "kappa_err", "log_kappa", "log_kappa_err",
    "fmod0", "log_fmod0", "diag:r2", "diag:chisq",
)
_SHARED_KDEG = ("kdeg", "kdeg_err", "log_kdeg", "log_kdeg_err")


def timecourse_sql(layout: Layout, selection: Optional[str]) -> str:
    """Each site's best fit (``timecourse_fits.is_best``) of timecourse results.

    Shared kdeg, as in 0.2: a site fit without its own kdeg takes it from
    its round's group-level row in the same result, then from the latest
    group-level row of the result that has a kdeg error.
    """
    rank = round_rank_sql

    def arm_sql(arm: Arm, keep: str) -> str:
        s = q(arm.schema)
        site_cols = ", ".join("%s.param_numeric AS %s" % (_alias(n), _alias(n)) for n in _TIMECOURSE_PARAMS)
        site_joins = " ".join(_param_join("timecourse_params", _alias(n), "f", n, arm.schema)
                              for n in _TIMECOURSE_PARAMS)
        round_joins = " ".join(_param_join("timecourse_params", "gr_" + n, "gr", n, arm.schema)
                               for n in _SHARED_KDEG)
        result_joins = " ".join(_param_join("timecourse_params", "gt_" + n, "gt", n, arm.schema)
                                for n in _SHARED_KDEG)
        shared = ", ".join(
            "COALESCE({p}.param_numeric, gr_{n}.param_numeric, gt_{n}.param_numeric) AS s_{n}".format(
                p=_alias(n), n=n) for n in _SHARED_KDEG)
        group_note = (
            "(SELECT group_concat(g.fit_kind || ': ' || COALESCE(gs.param_text, 'no status') "
            "|| COALESCE(' - ' || gn.param_text, ''), '; ') FROM {s}.timecourse_fits g "
            "{gs} {gn} WHERE g.result_id = r.id AND g.site IS NULL AND {g_rank} > {f_rank})"
        ).format(s=s, gs=_param_join("timecourse_params", "gs", "g", "status", arm.schema),
                 gn=_param_join("timecourse_params", "gn", "g", "note", arm.schema),
                 g_rank=rank("g.fit_kind"), f_rank=rank("f.fit_kind"))
        site_note = (
            "(SELECT group_concat(o.fit_kind || ': site fit ' || COALESCE(os.param_text, 'gave no kobs') "
            "|| COALESCE(' - ' || orr.param_text, ''), '; ') FROM {s}.timecourse_fits o "
            "{os} {orr} WHERE o.result_id = r.id AND o.site = f.site AND o.valtype IS f.valtype "
            "AND {o_rank} > {f_rank})"
        ).format(s=s, os=_param_join("timecourse_params", "os", "o", "diag:status", arm.schema),
                 orr=_param_join("timecourse_params", "orr", "o", "diag:reason", arm.schema),
                 o_rank=rank("o.fit_kind"), f_rank=rank("f.fit_kind"))
        return (
            "SELECT {header}, r.subject_id AS rg_id, f.fit_index, f.site, f.valtype, f.model, f.fit_kind, "
            "{site_cols}, {shared}, {group_note} AS group_note, {site_note} AS site_note "
            "FROM {s}.results r "
            "JOIN {s}.timecourse_fits f ON f.result_id = r.id AND f.site IS NOT NULL AND f.is_best = 1 "
            "{site_joins} "
            "LEFT JOIN {s}.timecourse_fits gr ON gr.result_id = r.id AND gr.fit_index = ("
            "SELECT MIN(g.fit_index) FROM {s}.timecourse_fits g WHERE g.result_id = r.id AND g.site IS NULL "
            "AND g.fit_kind = f.fit_kind) {round_joins} "
            "LEFT JOIN {s}.timecourse_fits gt ON gt.result_id = r.id AND gt.fit_index = ("
            "SELECT MAX(g.fit_index) FROM {s}.timecourse_fits g JOIN {s}.timecourse_params ge "
            "ON ge.result_id = g.result_id AND ge.fit_index = g.fit_index "
            "AND ge.param_name IN ('kdeg_err', 'log_kdeg_err') AND ge.param_numeric IS NOT NULL "
            "WHERE g.result_id = r.id AND g.site IS NULL) {result_joins} "
            "WHERE r.step = 'timecourse'{keep}"
        ).format(header=_header(arm), s=s, site_cols=site_cols, shared=shared, group_note=group_note,
                 site_note=site_note, site_joins=site_joins, round_joins=round_joins,
                 result_joins=result_joins, keep=keep)

    return (
        "SELECT {x}, x.rg_id, g.rg_label, g.varies, g.construct_id, g.construct, g.buffer_id, g.buffer, "
        "g.probe_id, g.probe, g.probe_concentration_m, g.temperature_c, g.rt_protocol, g.replicate, g.additives, "
        "x.site, n.base, x.valtype, x.model, x.fit_index, x.fit_kind AS best_fit_kind, {round_name} AS best_round, "
        "CASE WHEN x.fit_kind = {constrained} THEN 1 ELSE 0 END AS reached_constrained, "
        "CASE WHEN x.site_note IS NOT NULL AND x.group_note IS NOT NULL THEN x.site_note || '; ' || x.group_note "
        "ELSE COALESCE(x.site_note, x.group_note) END AS round_note, "
        "x.p_kobs AS kobs_per_s, COALESCE(x.p_kobs_err, x.p_kobs * ABS(x.p_log_kobs_err)) AS kobs_err_per_s, "
        "x.p_log_kobs AS ln_kobs, x.p_log_kobs_err AS ln_kobs_err, "
        "x.s_kdeg AS kdeg_per_s, COALESCE(x.s_kdeg_err, x.s_kdeg * ABS(x.s_log_kdeg_err)) AS kdeg_err_per_s, "
        "x.s_log_kdeg AS ln_kdeg, x.s_log_kdeg_err AS ln_kdeg_err, "
        "x.p_kappa AS kappa, COALESCE(x.p_kappa_err, x.p_kappa * ABS(x.p_log_kappa_err)) AS kappa_err, "
        "x.p_log_kappa AS ln_kappa, x.p_log_kappa_err AS ln_kappa_err, "
        "x.p_fmod0 AS fmod0, x.p_log_fmod0 AS ln_fmod0, x.p_diag_r2 AS r2, x.p_diag_chisq AS chisq\n"
        "FROM (\n{arms}\n) x\n"
        "LEFT JOIN temp.v_reaction_groups g ON g.rg_id = x.rg_id\n"
        "LEFT JOIN temp.nucleotides n ON n.construct_id = g.construct_id AND n.site = x.site"
    ).format(x=_X_HEADER, round_name=round_name_sql("x.fit_kind"), constrained=_literal(ROUND_CONSTRAINED),
             arms=_arms(layout, arm_sql, selection))


def _nmr_units_case(plugin: str) -> str:
    whens = []
    for domain, params in store_dictionary.PARAM_DICTIONARY.items():
        spec = params.get("k_value")
        if domain.startswith("nmr.") and spec and spec[1]:
            whens.append("WHEN %s THEN %s" % (_literal(domain[len("nmr."):]), _literal(spec[1])))
    return "(CASE %s %s ELSE NULL END)" % (plugin, " ".join(whens))


def nmr_sql(layout: Layout, selection: Optional[str]) -> str:
    """Rate constants of nmr_kinetic_fit results, one row per fit, with the reaction's conditions."""
    def arm_sql(arm: Arm, keep: str) -> str:
        s = q(arm.schema)
        joins = " ".join(_param_join("nmr_params", alias, "f", name, arm.schema)
                         for alias, name in (("kv", "k_value"), ("ke", "k_error"), ("kd", "k_deg"), ("r2", "r2")))
        return (
            "SELECT {header}, r.subject_id AS nmr_reaction_id, f.fit_index, f.plugin, f.model, f.species, "
            "f.status AS fit_status, f.message AS fit_message, f.finished_at, kv.param_numeric AS k_value, "
            "kv.units AS kv_units, ke.param_numeric AS k_error, kd.param_numeric AS kdeg_per_s, "
            "r2.param_numeric AS r2 "
            "FROM {s}.results r JOIN {s}.nmr_fits f ON f.result_id = r.id {joins} "
            "WHERE r.step = 'nmr_kinetic_fit'{keep}"
        ).format(header=_header(arm), s=s, joins=joins, keep=keep)

    return (
        "SELECT {x}, x.nmr_reaction_id, {label} AS nmr_label, nr.reaction_type, nr.temperature_c, nr.replicate, "
        "nr.probe_id, p.name AS probe, nr.probe_concentration_m, nr.probe_solvent, nr.substrate, "
        "nr.substrate_concentration_m, nr.buffer_id, COALESCE(b.disp_name, b.name) AS buffer, "
        "{additives} AS additives, x.fit_index, x.plugin, x.model, x.species, x.fit_status, x.fit_message, "
        "x.k_value, x.k_error, COALESCE(x.kv_units, {units}) AS k_units, x.kdeg_per_s, x.r2, x.finished_at\n"
        "FROM (\n{arms}\n) x\n"
        "LEFT JOIN temp.nmr_reactions nr ON nr.id = x.nmr_reaction_id\n"
        "LEFT JOIN temp.buffers b ON b.id = nr.buffer_id\n"
        "LEFT JOIN temp.probes p ON p.id = nr.probe_id"
    ).format(x=_X_HEADER, label=basename_sql("nr.kinetic_data_dir"),
             additives=_additives_sql("nmr_reaction_additives", "nmr_reaction_id", "nr.id"),
             units=_nmr_units_case("x.plugin"), arms=_arms(layout, arm_sql, selection))


def series_construct_sql(key: str) -> str:
    """The construct ID inside a timecourse or endpoint series key (``...|<name>=con_<16 hex>|...``)."""
    return "(CASE WHEN instr({k}, '=con_') > 0 THEN substr({k}, instr({k}, '=con_') + 1, 20) END)".format(k=key)


def series_temperatures_sql(key: str) -> str:
    """The temperatures field of a series key, without its ``C``: ``25,37,45``."""
    return "rtrim(replace({k}, rtrim({k}, replace({k}, '|', '')), ''), 'C')".format(k=key)


_TEMPGRAD_PARAMS = (
    ("ea", "activation_energy_kcal_per_mol"), ("ea_err", "activation_energy_err_kcal_per_mol"),
    ("slope", "slope"), ("slope_err", "slope_err"), ("icpt", "intercept"), ("icpt_err", "intercept_err"),
    ("dh", "f"), ("dh_err", "f_err"), ("tm", "g"), ("tm_err", "g_err"), ("r2", "diag:r2"),
    ("valtype", "meta:valtype"), ("engine", "engine"), ("temps_used", "meta:temperatures_used_c"),
)


def tempgrad_fits_sql(layout: Layout, selection: Optional[str]) -> str:
    """Arrhenius and two-state fits of tempgrad results, one row per fitted curve."""
    def arm_sql(arm: Arm, keep: str) -> str:
        s = q(arm.schema)
        joins = " ".join(_param_join("tempgrad_params", "t_" + alias, "f", name, arm.schema)
                         for alias, name in _TEMPGRAD_PARAMS)
        cols = ", ".join("t_{a}.param_numeric AS {a}, t_{a}.param_text AS {a}_text".format(a=alias)
                         for alias, _ in _TEMPGRAD_PARAMS)
        return (
            "SELECT {header}, r.subject_id AS series_key, r.settings_json, f.fit_index, f.fit_kind, "
            "f.data_source, f.target_label, f.site, {cols} "
            "FROM {s}.results r JOIN {s}.tempgrad_fits f ON f.result_id = r.id AND f.fit_kind <> 'data' "
            "{joins} WHERE r.step = 'tempgrad'{keep}"
        ).format(header=_header(arm), s=s, cols=cols, joins=joins, keep=keep)

    construct = series_construct_sql("x.series_key")

    def fit(kind: str, column: str, name: str) -> str:
        return "CASE WHEN x.fit_kind = %s THEN x.%s END AS %s" % (_literal(kind), column, name)

    return (
        "SELECT {x}, x.series_key, json_extract(x.settings_json, '$.source') AS series_source, "
        "json_extract(x.settings_json, '$.metadata.fit_name') AS fit_name, {construct} AS construct_id, "
        "c.disp_name AS construct, {temps} AS temperatures_c, x.fit_index, x.fit_kind, x.data_source, "
        "x.target_label, x.site, n.base, x.valtype_text AS valtype, x.engine_text AS engine, "
        "CASE WHEN json_valid(x.temps_used_text) THEN json_array_length(x.temps_used_text) END AS n_temperatures, "
        "{ea}, {ea_err}, {slope}, {slope_err}, {icpt}, {icpt_err}, {dh}, {dh_err}, {tm}, {tm_err}, x.r2\n"
        "FROM (\n{arms}\n) x\n"
        "LEFT JOIN temp.constructs c ON c.id = {construct}\n"
        "LEFT JOIN temp.nucleotides n ON n.construct_id = {construct} AND n.site = x.site"
    ).format(
        x=_X_HEADER, construct=construct, temps=series_temperatures_sql("x.series_key"),
        ea=fit("arrhenius", "ea", "ea_kcal_per_mol"), ea_err=fit("arrhenius", "ea_err", "ea_err_kcal_per_mol"),
        slope=fit("arrhenius", "slope", "slope_k"), slope_err=fit("arrhenius", "slope_err", "slope_err_k"),
        icpt=fit("arrhenius", "icpt", "intercept_ln_per_s"),
        icpt_err=fit("arrhenius", "icpt_err", "intercept_err_ln_per_s"),
        dh=fit("two_state_melt", "dh", "dh_kcal_per_mol"),
        dh_err=fit("two_state_melt", "dh_err", "dh_err_kcal_per_mol"),
        tm=fit("two_state_melt", "tm", "tm_c"), tm_err=fit("two_state_melt", "tm_err", "tm_err_c"),
        arms=_arms(layout, arm_sql, selection),
    )


def tempgrad_points_sql(layout: Layout, selection: Optional[str]) -> str:
    """The assembled points of tempgrad results: one row per temperature of each curve."""
    def arm_sql(arm: Arm, keep: str) -> str:
        s = q(arm.schema)
        return (
            "SELECT {header}, r.subject_id AS series_key, f.fit_index, f.data_source, f.target_label, f.site, "
            "vt.param_text AS valtype, CAST(j.key AS INTEGER) AS point_index, j.value AS point_json "
            "FROM {s}.results r JOIN {s}.tempgrad_fits f ON f.result_id = r.id AND f.fit_kind = 'data' "
            "JOIN {s}.tempgrad_params pts ON pts.result_id = f.result_id AND pts.fit_index = f.fit_index "
            "AND pts.param_name = 'meta:points' {vt} JOIN json_each(pts.param_text) j "
            "WHERE r.step = 'tempgrad'{keep}"
        ).format(header=_header(arm), s=s, vt=_param_join("tempgrad_params", "vt", "f", "meta:valtype", arm.schema),
                 keep=keep)

    construct = series_construct_sql("x.series_key")

    def field(name: str) -> str:
        return "json_extract(x.point_json, '$.%s')" % name

    return (
        "SELECT {x}, x.series_key, x.data_source, x.target_label, x.site, n.base, x.valtype, x.point_index, "
        "{t} AS temperature_c, {v} AS value, "
        "CASE x.data_source WHEN 'timecourse_kobs' THEN '1/s' WHEN 'endpoint_rate' THEN '1/s' "
        "WHEN 'endpoint_reactivity' THEN 'dimensionless' WHEN 'nmr_k' THEN (SELECT units FROM temp.nmr_params "
        "WHERE result_id = {rid} AND param_name = 'k_value' LIMIT 1) END AS value_units, "
        "{sigma} AS ln_sigma, {rid} AS point_result_id, {rg} AS rg_id, {smp} AS sample_id, "
        "{nmr} AS nmr_reaction_id, {fmod} AS fmod, {bg} AS background_fmod, {f} AS f_corrected, "
        "{time} AS reaction_time_s, {kerr} AS k_error\n"
        "FROM (\n{arms}\n) x\n"
        "LEFT JOIN temp.nucleotides n ON n.construct_id = {construct} AND n.site = x.site"
    ).format(x=_X_HEADER, t=field("temperature_c"), v=field("value"), sigma=field("ln_sigma"),
             rid=field("result_id"), rg=field("reaction_group"), smp=field("sample_id"),
             nmr=field("nmr_reaction"), fmod=field("fmod"), bg=field("background"), f=field("f"),
             time=field("reaction_time_s"), kerr=field("k_error"), construct=construct,
             arms=_arms(layout, arm_sql, selection))


#: Value views with a default-selection form (``v_<name>``) and an every-result form
#: (``v_<name>_all``): name -> (step, SQL generator).
VALUE_VIEWS = {
    "v_mut_count": ("mut_count", mut_count_sql),
    "v_timecourse_rates": ("timecourse", timecourse_sql),
    "v_tempgrad_fits": ("tempgrad", tempgrad_fits_sql),
    "v_tempgrad_points": ("tempgrad", tempgrad_points_sql),
    "v_nmr_rates": ("nmr_kinetic_fit", nmr_sql),
}


# ---------------------------------------------------------------------------
# 0.2 names
# ---------------------------------------------------------------------------

_V_PROBE_MODRATES = (
    "SELECT m.sample_id, m.sample_name, m.result_id, m.owner, m.version, m.software_name, m.software_version, "
    "m.run_datetime, gm.group_id AS rg_id, g.label AS rg_label, m.construct_id, m.construct, m.buffer_id, "
    "m.buffer, m.temperature_c, m.replicate, m.reaction_time_s, m.probe, m.probe_concentration_m AS probe_conc_m, "
    "m.treated, m.site, m.base, m.valtype, m.fmod, m.read_depth, m.outlier "
    "FROM temp.v_mut_count m "
    "LEFT JOIN temp.reaction_group_members gm ON gm.sample_id = COALESCE(m.parent_sample_id, m.sample_id) "
    "LEFT JOIN temp.reaction_groups g ON g.id = gm.group_id"
)

_V_PROBE_SITE_RATES = (
    "SELECT result_id, task_id, rg_id, rg_label, site, base, valtype, model, created_at, best_fit_kind, "
    "best_round, reached_constrained, round_note, construct_id, construct, buffer_id, buffer, temperature_c, "
    "replicate, probe, probe_concentration_m AS probe_conc_m, rt_protocol, kobs_per_s, kobs_err_per_s, ln_kobs, "
    "ln_kobs_err, kdeg_per_s, kdeg_err_per_s, ln_kdeg, ln_kdeg_err, kappa, kappa_err, ln_kappa, ln_kappa_err, "
    "fmod0, ln_fmod0, r2, chisq, owner, version FROM temp.v_timecourse_rates"
)

#: 0.2 view names kept as aliases: old name -> the view it reads.
ALIASES = {"v_probe_modrates": "v_mut_count", "v_probe_site_rates": "v_timecourse_rates"}


# ---------------------------------------------------------------------------
# All views
# ---------------------------------------------------------------------------

def view_definitions(layout: Layout) -> List[Tuple[str, str]]:
    """(name, SELECT) of every TEMP view, in creation order."""
    views = store_table_views(layout)
    views += [
        ("v_samples", _v_samples()),
        ("v_reaction_groups", _v_reaction_groups()),
        ("_nerd_headers", _headers(layout)),
        ("_nerd_latest", _latest()),
        ("v_results", results_sql(layout)),
        ("v_result_uses", result_uses_sql(layout)),
    ]
    for name, (_, generator) in VALUE_VIEWS.items():
        views.append((name + "_all", generator(layout, None)))
        views.append((name, generator(layout, LATEST_SELECTION)))
    views += [("v_probe_modrates", _V_PROBE_MODRATES), ("v_probe_site_rates", _V_PROBE_SITE_RATES)]
    return views


def build_views(conn: sqlite3.Connection, layout: Layout) -> None:
    """Create every TEMP view on ``conn`` (replacing earlier ones)."""
    for name, sql in view_definitions(layout):
        conn.execute("DROP VIEW IF EXISTS temp.%s" % q(name))
        conn.execute("CREATE TEMP VIEW %s AS\n%s" % (q(name), sql))


# ---------------------------------------------------------------------------
# Dictionary of the public views
# ---------------------------------------------------------------------------

_C = store_dictionary
ViewColumn = Tuple[str, Optional[str]]

_HEADER_DOCS: Dict[str, ViewColumn] = {
    "result_id": ("results.id of the result the row comes from.", None),
    "owner": ("people.id of the person whose result it is.", None),
    "version": ("Version of the result in its owner's lineage (owner, step, subject): 1, 2, ...", None),
    "status": ("Result status: completed, completed_with_warnings, failed_qc, failed, pending or running.", None),
    "pick": ("The owner's mark on the result: picked, rejected or NULL.", None),
    "created_at": ("UTC time the result was recorded.", None),
    "task_id": ("core_tasks.id of the task that made the result, or NULL.", None),
    "source": ("Role of the file the result was read from: results (a person's working file) or saved "
               "(saved to the lab).", None),
}

_SAMPLE_DOCS: Dict[str, ViewColumn] = {
    "sample_id": ("samples.id, or derived_samples.id for a derived sample.", None),
    "sample_kind": ("sample or derived_sample.", None),
    "sample_name": ("Sample name (a derived sample's child_name).", None),
    "parent_sample_id": ("The sample a derived sample was made from; NULL for a sample.", None),
    "sequencing_run_id": ("sequencing_runs.id.", None),
    "sequencing_run": ("Sequencing run name.", None),
    "construct_id": ("constructs.id.", None),
    "construct": ("Construct display name.", None),
    "buffer_id": ("buffers.id.", None),
    "buffer": ("Buffer display name.", None),
    "probe_id": ("probes.id.", None),
    "probe": ("Probe name.", None),
    "probe_concentration_m": ("Probe concentration.", _C.MOLAR),
    "temperature_c": ("Reaction temperature.", _C.CELSIUS),
    "reaction_time_s": ("Probe reaction time.", _C.SECONDS),
    "treated": ("1 for probe-treated, 0 for an untreated control.", None),
    "replicate": ("Replicate number.", None),
    "rt_protocol": ("Reverse-transcription protocol.", None),
    "done_by": ("Who did the reaction, as written.", None),
    "done_by_person": ("people.id that done_by names, or NULL when it names nobody or several people.", None),
    "additives": ("Additives and their concentrations, as name:concentration+unit joined by ';'.", None),
    "reaction_groups": ("Labels of the reaction groups the sample is in, joined by ';'.", None),
    "fq_source": ("Where the FASTQs are: local or remote_hpc:<executor>.", None),
    "fq_dir": ("FASTQ folder as stored (experiment:<relative path> for a local one).", None),
    "r1_file": ("Read 1 FASTQ file name.", None),
    "r2_file": ("Read 2 FASTQ file name.", None),
}

_GROUP_DOCS: Dict[str, ViewColumn] = {
    "rg_id": ("reaction_groups.id.", None),
    "rg_label": ("Reaction group label.", None),
    "varies": ("The condition the group varies: time, temperature, probe_concentration or additive:<id>.", None),
    "construct_id": ("constructs.id.", None),
    "construct": ("Construct display name.", None),
    "buffer_id": ("buffers.id.", None),
    "buffer": ("Buffer display name.", None),
    "probe_id": ("probes.id of the treated samples' probe.", None),
    "probe": ("Probe name.", None),
    "probe_concentration_m": ("Probe concentration; NULL when the group varies it.", _C.MOLAR),
    "temperature_c": ("Reaction temperature; NULL when the group varies it.", _C.CELSIUS),
    "reaction_time_s": ("Probe reaction time; NULL when the group varies it.", _C.SECONDS),
    "rt_protocol": ("Reverse-transcription protocol.", None),
    "replicate": ("Lowest replicate number among the treated samples.", None),
    "replicates": ("Replicate numbers of the treated samples, comma-separated.", None),
    "additives": ("Additives of the treated samples when they all share them; NULL when they differ.", None),
    "n_samples": ("Samples in the group.", None),
    "n_treated": ("Probe-treated samples in the group.", None),
    "n_untreated": ("Untreated controls in the group.", None),
}

_RATE_DOCS: Dict[str, ViewColumn] = {
    "kobs_per_s": ("Observed probe reaction rate constant kobs.", _C.PER_S),
    "kobs_err_per_s": ("Standard error of kobs.", _C.PER_S),
    "ln_kobs": ("Natural log of kobs.", _C.LN_PER_S),
    "ln_kobs_err": ("Standard error of ln_kobs.", _C.LN_PER_S),
    "kdeg_per_s": ("Probe degradation rate constant (the site's, else its round's shared value).", _C.PER_S),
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
}

_ROUND_DOCS: Dict[str, ViewColumn] = {
    "best_fit_kind": ("fit_kind of the site's best fit (round1_free ... round3_constrained).", None),
    "best_round": ("Round the best fit stopped at: free, global, global_profiled or constrained.", None),
    "reached_constrained": ("1 when the best fit is from the constrained round.", None),
    "round_note": ("Status and note of the result's later rounds, and why a later site fit gave no kobs; "
                   "NULL when no later round was stored.", None),
}

_SITE_DOCS: Dict[str, ViewColumn] = {
    "site": ("Nucleotide position in the construct (nucleotides.site).", None),
    "base": ("Nucleotide base.", None),
    "base_region": ("Region label of the nucleotide.", None),
    "valtype": ("Value type, such as modrate or GAmodrate.", None),
}


def _pick(docs: Dict[str, ViewColumn], *names: str) -> Dict[str, ViewColumn]:
    return {name: docs[name] for name in names}


_MUT_COUNT_DOCS: Dict[str, ViewColumn] = {
    **_HEADER_DOCS, **_SAMPLE_DOCS,
    **_pick(_SITE_DOCS, "site", "base", "base_region", "valtype"),
    "fmod": ("Fraction modified at the nucleotide.", _C.DIMENSIONLESS),
    "read_depth": ("Read depth at the nucleotide.", None),
    "outlier": ("1 when the value is flagged as an outlier.", None),
    "software_name": ("Mutation-counting software.", None),
    "software_version": ("Software version.", None),
    "run_datetime": ("When the software ran.", None),
}

_TIMECOURSE_DOCS: Dict[str, ViewColumn] = {
    **_HEADER_DOCS, **_GROUP_DOCS, **_pick(_SITE_DOCS, "site", "base", "valtype"),
    "model": ("Fit model (the timecourse engine).", None),
    "fit_index": ("timecourse_fits.fit_index of the best fit within its result.", None),
    **_ROUND_DOCS, **_RATE_DOCS,
}

_NMR_DOCS: Dict[str, ViewColumn] = {
    **_HEADER_DOCS,
    "nmr_reaction_id": ("nmr_reactions.id.", None),
    "nmr_label": ("Folder name of the reaction's kinetic data.", None),
    "reaction_type": ("NMR reaction type: deg or add.", None),
    "temperature_c": ("Reaction temperature.", _C.CELSIUS),
    "replicate": ("Replicate number.", None),
    "probe_id": ("probes.id.", None),
    "probe": ("Probe name.", None),
    "probe_concentration_m": ("Probe concentration.", _C.MOLAR),
    "probe_solvent": ("Probe solvent.", None),
    "substrate": ("Substrate.", None),
    "substrate_concentration_m": ("Substrate concentration.", _C.MOLAR),
    "buffer_id": ("buffers.id.", None),
    "buffer": ("Buffer display name.", None),
    "additives": ("Additives and their concentrations, as name:concentration+unit joined by ';'.", None),
    "fit_index": ("nmr_fits.fit_index within the result.", None),
    "plugin": ("NMR fit plugin.", None),
    "model": ("Fit model.", None),
    "species": ("Species fitted.", None),
    "fit_status": ("Status of this fit within the result.", None),
    "fit_message": ("Message of this fit, if any.", None),
    "k_value": ("Fitted rate constant; its units depend on the plugin and are in k_units.", None),
    "k_error": ("Standard error of k_value, in k_units.", None),
    "k_units": ("Units of k_value and k_error.", None),
    "kdeg_per_s": ("Probe degradation rate fitted alongside k_add (adduction fits only).", _C.PER_S),
    "r2": ("Coefficient of determination of the fit.", _C.DIMENSIONLESS),
    "finished_at": ("UTC time the fit finished.", None),
}

_SERIES_DOCS: Dict[str, ViewColumn] = {
    "series_key": ("The temperature series (results.subject_id of the tempgrad result).", None),
    "data_source": ("The series view fitted: timecourse_kobs, endpoint_reactivity, endpoint_rate or nmr_k.", None),
    "target_label": ("Curve label: <view>|<valtype>|site<N>, or nmr_k|<species>.", None),
    "site": ("Nucleotide position; NULL for a curve without a site (NMR).", None),
    "base": ("Nucleotide base.", None),
    "valtype": ("Value type of the curve, such as modrate.", None),
}

_TEMPGRAD_DOCS: Dict[str, ViewColumn] = {
    **_HEADER_DOCS,
    **_pick(_SERIES_DOCS, "series_key"),
    "series_source": ("Where the series' points come from: timecourse, endpoint or nmr.", None),
    "fit_name": ("metadata.fit_name from the result's settings, if any.", None),
    "construct_id": ("constructs.id from the series key (timecourse and endpoint series).", None),
    "construct": ("Construct display name.", None),
    "temperatures_c": ("The series' temperatures, comma-separated.", _C.CELSIUS),
    "fit_index": ("tempgrad_fits.fit_index within the result.", None),
    "fit_kind": ("Fit mode: arrhenius or two_state_melt.", None),
    **_pick(_SERIES_DOCS, "data_source", "target_label", "site", "base", "valtype"),
    "engine": ("Engine that made the fit.", None),
    "n_temperatures": ("Temperatures the fit used.", None),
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
}

_POINT_DOCS: Dict[str, ViewColumn] = {
    **_HEADER_DOCS, **_SERIES_DOCS,
    "point_index": ("Position of the point in its curve (0, 1, ...).", None),
    "temperature_c": ("Temperature of the point.", _C.CELSIUS),
    "value": ("The point's value: kobs, reactivity f, endpoint rate or NMR k (units in value_units); "
              "NULL when it could not be computed.", None),
    "value_units": ("Units of value.", None),
    "ln_sigma": ("Standard error of ln(value), when known.", None),
    "point_result_id": ("results.id of the timecourse, mut_count or nmr_kinetic_fit result the point came from.",
                        None),
    "rg_id": ("Reaction group of a timecourse point.", None),
    "sample_id": ("Sample of an endpoint point.", None),
    "nmr_reaction_id": ("NMR reaction of an nmr_k point.", None),
    "fmod": ("Endpoint: the sample's fraction modified before background subtraction.", _C.DIMENSIONLESS),
    "background_fmod": ("Endpoint: the untreated control's fraction modified subtracted.", _C.DIMENSIONLESS),
    "f_corrected": ("Endpoint: fmod minus the background.", _C.DIMENSIONLESS),
    "reaction_time_s": ("Endpoint: the group's reaction time.", _C.SECONDS),
    "k_error": ("NMR: standard error of k, in value_units.", None),
}

_RESULTS_DOCS: Dict[str, ViewColumn] = {
    "result_id": ("results.id.", None),
    "step": ("mut_count, timecourse, tempgrad or nmr_kinetic_fit.", None),
    "subject_kind": ("sample, derived_sample, reaction_group, series or nmr_reaction.", None),
    "subject_id": ("ID of the subject (a series key for tempgrad).", None),
    "subject_label": ("Sample name, group label, NMR data folder or series key.", None),
    "owner": _HEADER_DOCS["owner"],
    "version": _HEADER_DOCS["version"],
    "latest_version": ("Highest version in the result's lineage (owner, step, subject).", None),
    "n_results": ("Results on the same (step, subject), from everyone and every version.", None),
    "status": _HEADER_DOCS["status"],
    "message": ("Why a result failed, or a note from the step.", None),
    "pick": _HEADER_DOCS["pick"],
    "picked_at": ("UTC time of the pick.", None),
    "created_at": _HEADER_DOCS["created_at"],
    "task_id": _HEADER_DOCS["task_id"],
    "is_latest": ("1 for the default selection: the most recent usable result on its (step, subject).", None),
    "n_uses": ("Inputs and results this result uses (result_uses rows).", None),
    "n_used_by": ("Results that use this result.", None),
    "qc_warn": ("QC checks at their warn level.", None),
    "qc_fail": ("QC checks at their fail level.", None),
    "settings_json": ("The result's settings as canonical JSON.", None),
    "settings_hash": ("SHA-256 of settings_json without its notes key (D3).", None),
    "uses_hash": ("SHA-256 of the sorted uses.", None),
    "source": _HEADER_DOCS["source"],
}

_USES_DOCS: Dict[str, ViewColumn] = {
    "result_id": ("results.id of the result that uses something.", None),
    "step": ("Step of that result.", None),
    "owner": ("Owner of that result.", None),
    "version": ("Version of that result.", None),
    "source": _HEADER_DOCS["source"],
    "used_kind": ("What is used: result, sample, derived_sample, reaction_group or nmr_reaction.", None),
    "used_id": ("ID of what is used.", None),
    "role": ("Role of the use: '' (the subject), counts, point:<T> C, background:<T> C or excluded.", None),
    "used_step": ("Step of a used result.", None),
    "used_owner": ("Owner of a used result.", None),
    "used_version": ("Version of a used result.", None),
    "used_status": ("Status of a used result.", None),
    "used_subject_kind": ("Subject kind of a used result.", None),
    "used_subject_id": ("Subject of a used result.", None),
    "used_label": ("Label of the used input, or of the used result's subject.", None),
    "resolved": ("1 when what is used exists in some file of the experiment; see nerd.read.check.", None),
}

_ALIAS_RENAMES = {"probe_conc_m": ("Probe concentration.", _C.MOLAR)}

VIEW_DICTIONARY: Dict[str, Dict[str, ViewColumn]] = {
    "v_samples": _SAMPLE_DOCS,
    "v_reaction_groups": _GROUP_DOCS,
    "v_results": _RESULTS_DOCS,
    "v_result_uses": _USES_DOCS,
    "v_mut_count": _MUT_COUNT_DOCS,
    "v_timecourse_rates": _TIMECOURSE_DOCS,
    "v_nmr_rates": _NMR_DOCS,
    "v_tempgrad_fits": _TEMPGRAD_DOCS,
    "v_tempgrad_points": _POINT_DOCS,
    "v_probe_modrates": {**_MUT_COUNT_DOCS, **_ALIAS_RENAMES,
                         "rg_id": _GROUP_DOCS["rg_id"], "rg_label": _GROUP_DOCS["rg_label"]},
    "v_probe_site_rates": {**_TIMECOURSE_DOCS, **_ALIAS_RENAMES},
}
for _name in VALUE_VIEWS:
    VIEW_DICTIONARY[_name + "_all"] = VIEW_DICTIONARY[_name]

#: One line per public view, for ``nerd db schema`` and the docs.
VIEW_SUMMARIES: Dict[str, str] = {
    "v_samples": "Samples and derived samples with their conditions.",
    "v_reaction_groups": "Reaction groups with their fixed conditions and member counts.",
    "v_results": "Every result header from every file, with lineage, use counts, QC counts and is_latest.",
    "v_result_uses": "What every result uses, resolved across files.",
    "v_mut_count": "Per-nucleotide reactivities of the most recent mut_count result of each sample.",
    "v_timecourse_rates": "Each site's best fit of the most recent timecourse result of each reaction group.",
    "v_nmr_rates": "Rate constants of the most recent nmr_kinetic_fit result of each NMR reaction.",
    "v_tempgrad_fits": "Arrhenius and two-state fits of the most recent tempgrad result of each series.",
    "v_tempgrad_points": "The points of the most recent tempgrad result of each series.",
    "v_probe_modrates": "0.2 name of v_mut_count, one row per reaction group the sample is in.",
    "v_probe_site_rates": "0.2 name of v_timecourse_rates, with 0.2 column names.",
}
for _name in VALUE_VIEWS:
    VIEW_SUMMARIES[_name + "_all"] = VIEW_SUMMARIES[_name].replace(
        "the most recent", "every").replace("result of each", "result (every version and status) of each")

#: Public view names, in the order nerd db schema lists them.
PUBLIC_VIEWS: Tuple[str, ...] = tuple(VIEW_SUMMARIES)

__all__ = [
    "Arm", "Layout", "USABLE", "SOURCE_RANK", "ROUNDS", "ROUND_CONSTRAINED", "ROUND_LETTERS",
    "ROUND_LETTER_RANK", "ROUND_LETTER_NAMES", "LATEST_SELECTION", "VALUE_VIEWS", "ALIASES",
    "VIEW_DICTIONARY", "VIEW_SUMMARIES", "PUBLIC_VIEWS", "table_info", "store_table_views", "ranked_sql",
    "results_sql", "result_uses_sql", "mut_count_sql", "timecourse_sql", "nmr_sql", "tempgrad_fits_sql",
    "tempgrad_points_sql", "view_definitions", "build_views", "q", "basename_sql", "subject_label_sql",
    "round_name_sql", "round_rank_sql", "series_construct_sql", "series_temperatures_sql",
]
