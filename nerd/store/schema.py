"""One schema for every nerd store (schema version 1 of the 0.3 layout).

An experiment keeps its inputs in ``.nerd/inputs.sqlite`` and each person's
results in ``.nerd/results/<netid>.sqlite``; the lab keeps one
``saved/<netid>/<result_id>.sqlite`` per saved result. All three use the DDL
below. ``nerd_meta.role`` says which tables a file may write (see
:mod:`nerd.store.roles`), so the same queries and views work on any file.

Every row that another file can refer to has a TEXT ID from :mod:`nerd.ids`.
Child rows use composite keys made of their owner's ID plus a local number
(``fit_index``, ``try_index``, ``seq``); those numbers never leave the file
on their own.

Columns that point into another file (``results.subject_id``,
``result_uses.used_id``, ``results.task_id``) are not foreign keys: SQLite
cannot enforce a key across attached files, so ``nerd db check`` verifies them.

Enumerations that may grow (steps, subject kinds, statuses, ``varies``) are
checked in Python and listed in ``meta_dictionary.allowed_values`` rather than
by SQL ``CHECK``, so adding a value never needs a table rebuild.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from nerd import ids

#: Schema version of the 0.3 store layout; stored in nerd_meta and user_version.
SCHEMA_VERSION = 1

#: ``PRAGMA application_id`` of a nerd store ("nerd" in ASCII), so tools such
#: as file(1) can tell a store from another SQLite file.
APPLICATION_ID = 0x6E657264

ROLES: Tuple[str, ...] = ("inputs", "results", "saved")

# Table groups. roles.py decides which groups each role may write.
META = "meta"
REGISTRY = "registry"
INPUTS = "inputs"
RESULTS = "results"
TASKS = "tasks"

_NOW = "(strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))"


def utc_now() -> str:
    """UTC time in the format the DDL defaults write: 2026-12-05T10:00:00.123Z."""
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (now.microsecond // 1000)


def _id_check(kind: str) -> str:
    return "CHECK (id GLOB '%s_*')" % ids.PREFIXES[kind]


# ---------------------------------------------------------------------------
# Vocabulary shared by the schema, the dictionary and the result API
# ---------------------------------------------------------------------------

#: Step -> subject kinds a result of that step may cover.
STEP_SUBJECTS: Dict[str, Tuple[str, ...]] = {
    "mut_count": ("sample", "derived_sample"),
    "timecourse": ("reaction_group",),
    "tempgrad": ("series",),
    "nmr_kinetic_fit": ("nmr_reaction",),
}
STEPS: Tuple[str, ...] = tuple(STEP_SUBJECTS)

#: Subject or used kind -> the nerd.ids kind its ID must have. A temperature
#: series has no registry or input row, so its ID is a key the tempgrad step
#: builds from the series definition (None: any non-empty text).
REFERENCE_ID_KINDS: Dict[str, Optional[str]] = {
    "sample": "sample",
    "derived_sample": "sample",
    "reaction_group": "reaction_group",
    "nmr_reaction": "nmr_reaction",
    "series": None,
    "result": "result",
}
SUBJECT_KINDS: Tuple[str, ...] = ("sample", "derived_sample", "reaction_group", "series", "nmr_reaction")
USED_KINDS: Tuple[str, ...] = ("result", "sample", "derived_sample", "reaction_group", "nmr_reaction")

RESULT_STATUSES: Tuple[str, ...] = (
    "pending", "running", "completed", "completed_with_warnings", "failed", "failed_qc",
)
#: Statuses whose payload downstream steps may read by default.
USABLE_STATUSES: Tuple[str, ...] = ("completed", "completed_with_warnings")
PICKS: Tuple[str, ...] = ("picked", "rejected")

#: Conditions a reaction group may declare in ``varies``, besides
#: ``additive:<additive id>``.
VARIES: Tuple[str, ...] = ("time", "temperature", "probe_concentration")
VARIES_ADDITIVE_PREFIX = "additive:"
ADDITIVE_KINDS: Tuple[str, ...] = ("ligand", "metal", "other")


def is_valid_varies(value: str) -> bool:
    """True for a declared condition: time, temperature, probe_concentration or additive:<id>."""
    text = str(value or "")
    if text in VARIES:
        return True
    if text.startswith(VARIES_ADDITIVE_PREFIX):
        return ids.is_id(text[len(VARIES_ADDITIVE_PREFIX):], "additive")
    return False


def person_id(value: str) -> str:
    """A person's ID from a NetID (``ekc``) or an existing ID (``ppl_ekc``)."""
    text = str(value or "").strip()
    if ids.is_id(text, "person"):
        return text
    return ids.named_id("person", text)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

_TABLES: List[Tuple[str, str, str]] = [
    # --- meta: about the file itself, and the dictionaries ---------------------
    ("nerd_meta", META, """
CREATE TABLE nerd_meta (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated_at TEXT NOT NULL DEFAULT %(now)s
)"""),
    ("meta_dictionary", META, """
CREATE TABLE meta_dictionary (
    table_name TEXT NOT NULL,
    column_name TEXT NOT NULL,
    meaning TEXT NOT NULL,
    units TEXT,
    allowed_values TEXT,
    PRIMARY KEY (table_name, column_name)
) WITHOUT ROWID"""),
    ("meta_param_dictionary", META, """
CREATE TABLE meta_param_dictionary (
    domain TEXT NOT NULL,
    param_name TEXT NOT NULL,
    meaning TEXT NOT NULL,
    units TEXT,
    log_base TEXT,
    PRIMARY KEY (domain, param_name)
) WITHOUT ROWID"""),

    # --- registry copies: lab entries this file uses ----------------------------
    ("constructs", REGISTRY, """
CREATE TABLE constructs (
    id TEXT PRIMARY KEY %(construct)s,
    family TEXT,
    name TEXT NOT NULL,
    version TEXT,
    sequence TEXT NOT NULL,
    disp_name TEXT NOT NULL,
    added_by TEXT
)"""),
    ("nucleotides", REGISTRY, """
CREATE TABLE nucleotides (
    construct_id TEXT NOT NULL REFERENCES constructs(id) ON DELETE CASCADE,
    site INTEGER NOT NULL,
    base TEXT NOT NULL,
    base_region TEXT NOT NULL,
    PRIMARY KEY (construct_id, site)
) WITHOUT ROWID"""),
    ("buffers", REGISTRY, """
CREATE TABLE buffers (
    id TEXT PRIMARY KEY %(buffer)s,
    name TEXT NOT NULL,
    disp_name TEXT NOT NULL,
    pH REAL NOT NULL,
    composition TEXT NOT NULL,
    added_by TEXT
)"""),
    ("buffer_components", REGISTRY, """
CREATE TABLE buffer_components (
    buffer_id TEXT NOT NULL REFERENCES buffers(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    position INTEGER NOT NULL,
    concentration REAL,
    unit TEXT,
    PRIMARY KEY (buffer_id, name)
) WITHOUT ROWID"""),
    ("additives", REGISTRY, """
CREATE TABLE additives (
    id TEXT PRIMARY KEY %(additive)s,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('ligand', 'metal', 'other')),
    default_unit TEXT,
    added_by TEXT
)"""),
    ("probes", REGISTRY, """
CREATE TABLE probes (
    id TEXT PRIMARY KEY %(probe)s,
    name TEXT NOT NULL,
    disp_name TEXT,
    solvent TEXT,
    added_by TEXT
)"""),
    ("people", REGISTRY, """
CREATE TABLE people (
    id TEXT PRIMARY KEY %(person)s,
    netid TEXT NOT NULL UNIQUE,
    name TEXT
)"""),

    # --- inputs: what the experiment owner enters -------------------------------
    ("sequencing_runs", INPUTS, """
CREATE TABLE sequencing_runs (
    id TEXT PRIMARY KEY %(sequencing_run)s,
    run_name TEXT NOT NULL,
    date TEXT NOT NULL,
    sequencer TEXT NOT NULL,
    run_manager TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    UNIQUE (run_name, date, sequencer, run_manager)
)"""),
    ("samples", INPUTS, """
CREATE TABLE samples (
    id TEXT PRIMARY KEY %(sample)s,
    sample_name TEXT NOT NULL,
    sequencing_run_id TEXT NOT NULL REFERENCES sequencing_runs(id),
    fq_source TEXT NOT NULL DEFAULT 'local',
    fq_dir TEXT NOT NULL,
    r1_file TEXT NOT NULL,
    r2_file TEXT NOT NULL,
    construct_id TEXT NOT NULL REFERENCES constructs(id),
    buffer_id TEXT NOT NULL REFERENCES buffers(id),
    probe_id TEXT NOT NULL REFERENCES probes(id),
    temperature_c REAL NOT NULL,
    probe_concentration_m REAL NOT NULL,
    reaction_time_s REAL NOT NULL,
    treated INTEGER NOT NULL CHECK (treated IN (0, 1)),
    replicate INTEGER NOT NULL,
    rt_protocol TEXT NOT NULL,
    done_by TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    UNIQUE (sequencing_run_id, sample_name)
)"""),
    ("sample_additives", INPUTS, """
CREATE TABLE sample_additives (
    sample_id TEXT NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    additive_id TEXT NOT NULL REFERENCES additives(id),
    concentration REAL NOT NULL,
    unit TEXT NOT NULL,
    PRIMARY KEY (sample_id, additive_id)
) WITHOUT ROWID"""),
    ("derived_samples", INPUTS, """
CREATE TABLE derived_samples (
    id TEXT PRIMARY KEY %(sample)s,
    parent_sample_id TEXT NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    child_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    tool TEXT NOT NULL,
    cmd_template TEXT NOT NULL,
    params_json TEXT,
    cache_key TEXT,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    UNIQUE (parent_sample_id, child_name)
)"""),
    ("reaction_groups", INPUTS, """
CREATE TABLE reaction_groups (
    id TEXT PRIMARY KEY %(reaction_group)s,
    label TEXT NOT NULL UNIQUE,
    varies TEXT NOT NULL,
    construct_id TEXT REFERENCES constructs(id),
    buffer_id TEXT REFERENCES buffers(id),
    probe_id TEXT REFERENCES probes(id),
    temperature_c REAL,
    probe_concentration_m REAL,
    reaction_time_s REAL,
    rt_protocol TEXT,
    created_at TEXT NOT NULL DEFAULT %(now)s
)"""),
    ("reaction_group_members", INPUTS, """
CREATE TABLE reaction_group_members (
    group_id TEXT NOT NULL REFERENCES reaction_groups(id) ON DELETE CASCADE,
    sample_id TEXT NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    PRIMARY KEY (group_id, sample_id)
) WITHOUT ROWID"""),
    ("nmr_reactions", INPUTS, """
CREATE TABLE nmr_reactions (
    id TEXT PRIMARY KEY %(nmr_reaction)s,
    reaction_type TEXT NOT NULL,
    temperature_c REAL NOT NULL,
    replicate INTEGER NOT NULL,
    num_scans INTEGER NOT NULL,
    time_per_read_min REAL NOT NULL,
    total_kinetic_reads INTEGER NOT NULL,
    total_kinetic_time_s REAL NOT NULL,
    probe_id TEXT NOT NULL REFERENCES probes(id),
    probe_concentration_m REAL NOT NULL,
    probe_solvent TEXT NOT NULL,
    substrate TEXT NOT NULL,
    substrate_concentration_m REAL NOT NULL,
    buffer_id TEXT NOT NULL REFERENCES buffers(id),
    nmr_machine TEXT NOT NULL,
    kinetic_data_dir TEXT NOT NULL UNIQUE,
    mnova_analysis_dir TEXT,
    raw_fid_dir TEXT,
    created_at TEXT NOT NULL DEFAULT %(now)s
)"""),
    ("nmr_reaction_additives", INPUTS, """
CREATE TABLE nmr_reaction_additives (
    nmr_reaction_id TEXT NOT NULL REFERENCES nmr_reactions(id) ON DELETE CASCADE,
    additive_id TEXT NOT NULL REFERENCES additives(id),
    concentration REAL NOT NULL,
    unit TEXT NOT NULL,
    PRIMARY KEY (nmr_reaction_id, additive_id)
) WITHOUT ROWID"""),
    ("nmr_trace_files", INPUTS, """
CREATE TABLE nmr_trace_files (
    nmr_reaction_id TEXT NOT NULL REFERENCES nmr_reactions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    path TEXT NOT NULL,
    species TEXT,
    checksum TEXT,
    task_id TEXT,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    PRIMARY KEY (nmr_reaction_id, role)
) WITHOUT ROWID"""),

    # --- results: one row per step output, and its payload ---------------------
    ("results", RESULTS, """
CREATE TABLE results (
    id TEXT PRIMARY KEY %(result)s,
    step TEXT NOT NULL,
    subject_kind TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    owner TEXT NOT NULL CHECK (owner GLOB 'ppl_*'),
    version INTEGER NOT NULL CHECK (version >= 1),
    settings_json TEXT NOT NULL,
    settings_hash TEXT NOT NULL,
    uses_hash TEXT NOT NULL,
    task_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    message TEXT,
    pick TEXT CHECK (pick IN ('picked', 'rejected')),
    picked_at TEXT,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    UNIQUE (owner, step, subject_kind, subject_id, version)
)"""),
    ("result_uses", RESULTS, """
CREATE TABLE result_uses (
    result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    used_kind TEXT NOT NULL,
    used_id TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (result_id, used_kind, used_id, role)
) WITHOUT ROWID"""),
    ("result_qc", RESULTS, """
CREATE TABLE result_qc (
    result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    check_name TEXT NOT NULL,
    item TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    observed_numeric REAL,
    observed_text TEXT,
    comparator TEXT,
    warn REAL,
    fail REAL,
    message TEXT,
    PRIMARY KEY (result_id, check_name, item)
) WITHOUT ROWID"""),
    ("mut_count_details", RESULTS, """
CREATE TABLE mut_count_details (
    result_id TEXT PRIMARY KEY REFERENCES results(id) ON DELETE CASCADE,
    software_name TEXT NOT NULL,
    software_version TEXT,
    run_args TEXT,
    run_datetime TEXT NOT NULL,
    output_dir TEXT NOT NULL
)"""),
    ("mut_count_values", RESULTS, """
CREATE TABLE mut_count_values (
    result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    valtype TEXT NOT NULL,
    site INTEGER NOT NULL,
    fmod REAL,
    read_depth INTEGER NOT NULL,
    outlier INTEGER NOT NULL DEFAULT 0 CHECK (outlier IN (0, 1)),
    PRIMARY KEY (result_id, valtype, site)
) WITHOUT ROWID"""),
    # S6 (wave 4.5b, B3c): a mut_count result's read and alignment metrics,
    # by tool-independent name (MUT_COUNT_METRICS), from the counting tool's
    # log and profile; only what the tool reported is recorded.
    ("mut_count_metrics", RESULTS, """
CREATE TABLE mut_count_metrics (
    result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    value REAL NOT NULL,
    units TEXT,
    PRIMARY KEY (result_id, name)
) WITHOUT ROWID"""),
    ("timecourse_fits", RESULTS, """
CREATE TABLE timecourse_fits (
    result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    fit_index INTEGER NOT NULL,
    fit_kind TEXT NOT NULL,
    site INTEGER,
    valtype TEXT,
    model TEXT,
    is_best INTEGER NOT NULL DEFAULT 0 CHECK (is_best IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT %(now)s,
    PRIMARY KEY (result_id, fit_index)
) WITHOUT ROWID"""),
    ("timecourse_params", RESULTS, """
CREATE TABLE timecourse_params (
    result_id TEXT NOT NULL,
    fit_index INTEGER NOT NULL,
    param_name TEXT NOT NULL,
    param_numeric REAL,
    param_text TEXT,
    units TEXT,
    PRIMARY KEY (result_id, fit_index, param_name),
    FOREIGN KEY (result_id, fit_index)
        REFERENCES timecourse_fits(result_id, fit_index) ON DELETE CASCADE
) WITHOUT ROWID"""),
    ("tempgrad_fits", RESULTS, """
CREATE TABLE tempgrad_fits (
    result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    fit_index INTEGER NOT NULL,
    fit_kind TEXT NOT NULL,
    data_source TEXT,
    target_label TEXT,
    site INTEGER,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    PRIMARY KEY (result_id, fit_index)
) WITHOUT ROWID"""),
    ("tempgrad_params", RESULTS, """
CREATE TABLE tempgrad_params (
    result_id TEXT NOT NULL,
    fit_index INTEGER NOT NULL,
    param_name TEXT NOT NULL,
    param_numeric REAL,
    param_text TEXT,
    units TEXT,
    PRIMARY KEY (result_id, fit_index, param_name),
    FOREIGN KEY (result_id, fit_index)
        REFERENCES tempgrad_fits(result_id, fit_index) ON DELETE CASCADE
) WITHOUT ROWID"""),
    ("nmr_fits", RESULTS, """
CREATE TABLE nmr_fits (
    result_id TEXT NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    fit_index INTEGER NOT NULL,
    plugin TEXT NOT NULL,
    model TEXT,
    species TEXT,
    params_json TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    message TEXT,
    started_at TEXT NOT NULL DEFAULT %(now)s,
    finished_at TEXT,
    PRIMARY KEY (result_id, fit_index)
) WITHOUT ROWID"""),
    ("nmr_params", RESULTS, """
CREATE TABLE nmr_params (
    result_id TEXT NOT NULL,
    fit_index INTEGER NOT NULL,
    param_name TEXT NOT NULL,
    param_numeric REAL,
    param_text TEXT,
    units TEXT,
    PRIMARY KEY (result_id, fit_index, param_name),
    FOREIGN KEY (result_id, fit_index)
        REFERENCES nmr_fits(result_id, fit_index) ON DELETE CASCADE
) WITHOUT ROWID"""),

    # --- review: staged drops and the history of verdicts (B3b) -----------------
    # Neither table points at results by foreign key: a staged drop outlives
    # the result it was staged against, and an event outlives a retried result.
    # task_id is the refit task using the drop (NULL while it waits); the
    # drop is deleted when that task's result is usable, released otherwise.
    ("staged_exclusions", RESULTS, """
CREATE TABLE staged_exclusions (
    id TEXT PRIMARY KEY %(staged_exclusion)s,
    owner TEXT NOT NULL,
    group_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('sample', 'point')),
    sample_id TEXT NOT NULL,
    site INTEGER,
    valtype TEXT,
    reason TEXT,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    task_id TEXT,
    CHECK ((kind = 'point' AND site IS NOT NULL AND valtype IS NOT NULL)
           OR (kind = 'sample' AND site IS NULL AND valtype IS NULL))
)"""),
    ("events", RESULTS, """
CREATE TABLE events (
    id TEXT PRIMARY KEY %(event)s,
    owner TEXT NOT NULL,
    at TEXT NOT NULL DEFAULT %(now)s,
    kind TEXT NOT NULL,
    subject_kind TEXT,
    subject_id TEXT,
    result_id TEXT,
    detail_json TEXT NOT NULL DEFAULT '{}'
)"""),

    # --- tasks: executions, in the file of the person who ran them --------------
    ("core_tasks", TASKS, """
CREATE TABLE core_tasks (
    id TEXT PRIMARY KEY %(task)s,
    owner TEXT,
    parent_task_id TEXT REFERENCES core_tasks(id) ON DELETE CASCADE,
    unit_key TEXT,
    unit_label TEXT,
    unit_index INTEGER,
    task_name TEXT NOT NULL,
    scope_kind TEXT NOT NULL,
    scope_id TEXT,
    output_dir TEXT NOT NULL,
    label TEXT NOT NULL,
    backend TEXT NOT NULL DEFAULT 'local',
    cache_key TEXT,
    tool TEXT,
    tool_version TEXT,
    config_hash TEXT,
    started_at TEXT NOT NULL DEFAULT %(now)s,
    ended_at TEXT,
    state TEXT NOT NULL DEFAULT 'pending',
    message TEXT
)"""),
    ("core_task_attempts", TASKS, """
CREATE TABLE core_task_attempts (
    task_id TEXT NOT NULL REFERENCES core_tasks(id) ON DELETE CASCADE,
    try_index INTEGER NOT NULL,
    command TEXT,
    resources_json TEXT,
    exit_code INTEGER,
    log_path TEXT,
    stderr_tail TEXT,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    PRIMARY KEY (task_id, try_index)
) WITHOUT ROWID"""),
    ("core_scheduler_attempts", TASKS, """
CREATE TABLE core_scheduler_attempts (
    task_id TEXT NOT NULL,
    try_index INTEGER NOT NULL,
    executor_profile TEXT NOT NULL,
    executor_type TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending',
    scheduler_id TEXT,
    remote_workdir TEXT,
    log_path TEXT,
    exit_code INTEGER,
    signal TEXT,
    error TEXT,
    submitted_at TEXT,
    started_at TEXT,
    finished_at TEXT,
    collected_at TEXT,
    job_spec_json TEXT NOT NULL,
    config_path TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    updated_at TEXT NOT NULL DEFAULT %(now)s,
    PRIMARY KEY (task_id, try_index),
    FOREIGN KEY (task_id, try_index)
        REFERENCES core_task_attempts(task_id, try_index) ON DELETE CASCADE
) WITHOUT ROWID"""),
    ("core_state_transitions", TASKS, """
CREATE TABLE core_state_transitions (
    task_id TEXT NOT NULL REFERENCES core_tasks(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    entity_kind TEXT NOT NULL CHECK (entity_kind IN ('task', 'attempt')),
    try_index INTEGER,
    from_state TEXT,
    to_state TEXT NOT NULL,
    message TEXT,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    PRIMARY KEY (task_id, seq)
) WITHOUT ROWID"""),
    ("core_artifacts", TASKS, """
CREATE TABLE core_artifacts (
    task_id TEXT NOT NULL REFERENCES core_tasks(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    key TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT %(now)s,
    PRIMARY KEY (task_id, kind, key)
) WITHOUT ROWID"""),
    ("core_task_scope_members", TASKS, """
CREATE TABLE core_task_scope_members (
    task_id TEXT NOT NULL REFERENCES core_tasks(id) ON DELETE CASCADE,
    member_kind TEXT NOT NULL,
    member_id TEXT NOT NULL,
    member_label TEXT,
    extra_json TEXT,
    PRIMARY KEY (task_id, member_kind, member_id)
) WITHOUT ROWID"""),
    ("core_container_provenance", TASKS, """
CREATE TABLE core_container_provenance (
    task_id TEXT PRIMARY KEY REFERENCES core_tasks(id) ON DELETE CASCADE,
    oci_reference TEXT NOT NULL,
    oci_digest TEXT,
    sif_path TEXT NOT NULL,
    sif_checksum TEXT,
    runtime TEXT NOT NULL,
    runtime_version TEXT,
    tool_version TEXT,
    command TEXT NOT NULL,
    execution_host TEXT,
    executor_profile TEXT NOT NULL,
    executor_type TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    provenance_json TEXT NOT NULL
)"""),
]

_SUBSTITUTIONS = {"now": _NOW, **{kind: _id_check(kind) for kind in ids.PREFIXES}}

#: (table name, group, CREATE TABLE statement), in creation order.
TABLES: List[Tuple[str, str, str]] = [
    (name, group, sql.strip() % _SUBSTITUTIONS) for name, group, sql in _TABLES
]
TABLE_NAMES: Tuple[str, ...] = tuple(name for name, _, _ in TABLES)
TABLE_GROUPS: Dict[str, str] = {name: group for name, group, _ in TABLES}


def tables_in(*groups: str) -> Tuple[str, ...]:
    """Table names in any of ``groups``, in creation order."""
    return tuple(name for name, group, _ in TABLES if group in groups)


#: Step payload tables: rows that belong to one result and go when it goes.
PAYLOAD_TABLES: Tuple[str, ...] = (
    "result_qc", "mut_count_details", "mut_count_values", "mut_count_metrics",
    "timecourse_fits", "tempgrad_fits", "nmr_fits",
)

INDEXES: List[Tuple[str, str]] = [
    ("idx_samples_name", "CREATE INDEX idx_samples_name ON samples (sample_name)"),
    ("idx_derived_samples_child", "CREATE INDEX idx_derived_samples_child ON derived_samples (child_name)"),
    ("idx_reaction_group_members_sample",
     "CREATE INDEX idx_reaction_group_members_sample ON reaction_group_members (sample_id)"),
    ("idx_results_subject",
     "CREATE INDEX idx_results_subject ON results (step, subject_kind, subject_id, created_at)"),
    ("idx_results_task", "CREATE INDEX idx_results_task ON results (task_id)"),
    ("idx_result_uses_used", "CREATE INDEX idx_result_uses_used ON result_uses (used_kind, used_id)"),
    ("idx_timecourse_fits_site",
     "CREATE INDEX idx_timecourse_fits_site ON timecourse_fits (result_id, valtype, site)"),
    ("idx_timecourse_params_name", "CREATE INDEX idx_timecourse_params_name ON timecourse_params (param_name)"),
    ("idx_tempgrad_params_name", "CREATE INDEX idx_tempgrad_params_name ON tempgrad_params (param_name)"),
    ("idx_nmr_params_name", "CREATE INDEX idx_nmr_params_name ON nmr_params (param_name)"),
    ("idx_staged_exclusions_group",
     "CREATE INDEX idx_staged_exclusions_group ON staged_exclusions (owner, group_id)"),
    ("idx_events_at", "CREATE INDEX idx_events_at ON events (at, id)"),
    ("idx_core_tasks_label", "CREATE INDEX idx_core_tasks_label ON core_tasks (label)"),
    ("idx_core_tasks_scope", "CREATE INDEX idx_core_tasks_scope ON core_tasks (scope_kind, scope_id)"),
    ("idx_core_tasks_parent", "CREATE INDEX idx_core_tasks_parent ON core_tasks (parent_task_id, unit_index)"),
    ("idx_core_scheduler_attempts_state",
     "CREATE INDEX idx_core_scheduler_attempts_state ON core_scheduler_attempts (state, task_id, try_index)"),
]


#: History event kinds (``events.kind``), checked in Python.
EVENT_KINDS: Tuple[str, ...] = ("accept", "unaccept", "reject", "stage_drop", "unstage_drop", "refit", "save")

#: Tables whose rows are never changed or removed once written.
APPEND_ONLY_TABLES: Tuple[str, ...] = ("events",)


def _append_only(table: str, operation: str) -> Tuple[str, str]:
    name = "nerd_append_%s_%s" % (table, operation.lower())
    sql = ("CREATE TRIGGER %s BEFORE %s ON %s BEGIN SELECT RAISE(ABORT, "
           "'nerd: %s is append-only; history is never edited, so add a new event instead.'); END"
           % (name, operation, table, table))
    return name, sql


#: (name, CREATE TRIGGER) that keep APPEND_ONLY_TABLES append-only.
TRIGGERS: List[Tuple[str, str]] = [
    _append_only(table, operation) for table in APPEND_ONLY_TABLES for operation in ("UPDATE", "DELETE")
]


def create_tables(conn) -> None:
    """Create every table, index and append-only trigger inside the caller's transaction."""
    for _, _, sql in TABLES:
        conn.execute(sql)
    for _, sql in INDEXES:
        conn.execute(sql)
    for _, sql in TRIGGERS:
        conn.execute(sql)


def missing_tables(conn, schema_name: str = "main") -> Tuple[str, ...]:
    """Tables of this schema the store at ``schema_name`` lacks, in creation order.

    The schema stays version 1 until 0.3.0 is released, so a store made by an
    earlier development build can lack a table added since.
    """
    present = {str(row[0]) for row in conn.execute(
        "SELECT name FROM \"%s\".sqlite_master WHERE type = 'table'" % schema_name.replace('"', '""'))}
    return tuple(name for name in TABLE_NAMES if name not in present)


def create_missing_tables(conn) -> Tuple[str, ...]:
    """Create the tables (and their indexes and append-only triggers) the store lacks, in the caller's transaction."""
    missing = missing_tables(conn)
    created = set(missing)
    for name, _, sql in TABLES:
        if name in created:
            conn.execute(sql)
    for _, sql in INDEXES:
        conn.execute(sql.replace("CREATE INDEX ", "CREATE INDEX IF NOT EXISTS ", 1))
    for _, sql in TRIGGERS:
        conn.execute(sql.replace("CREATE TRIGGER ", "CREATE TRIGGER IF NOT EXISTS ", 1))
    return missing


__all__ = [
    "SCHEMA_VERSION", "APPLICATION_ID", "ROLES", "TABLES", "TABLE_NAMES", "TABLE_GROUPS",
    "INDEXES", "TRIGGERS", "APPEND_ONLY_TABLES", "EVENT_KINDS", "PAYLOAD_TABLES", "STEPS",
    "STEP_SUBJECTS", "SUBJECT_KINDS", "USED_KINDS",
    "REFERENCE_ID_KINDS", "RESULT_STATUSES", "USABLE_STATUSES", "PICKS", "VARIES",
    "VARIES_ADDITIVE_PREFIX", "ADDITIVE_KINDS", "create_tables", "missing_tables", "create_missing_tables",
    "tables_in", "utc_now",
    "is_valid_varies", "person_id",
]
