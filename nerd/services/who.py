"""Who and where: you, your experiments, an experiment's header and inputs, a step's form, an executor check.

The web API's ``who`` routes are thin wrappers over these functions (see
docs/design/ui-handoff-v7.md §4); each returns plain data whose keys are
the fixtures' (``docs/design/fixtures``). Nothing here writes a store:
experiments are read with read-only connections
(:func:`nerd.read.open_project_reader`), so a listing never takes a
writer's lease and never changes a synced folder.

People are named by their registry ID (``ppl_<netid>``), as the stores
name them; experiments by their ``exp_`` ID.
"""

from __future__ import annotations

import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from nerd.errors import NerdUserError
from nerd.services.common import plain

#: Steps a form is built for (create imports inputs and has no form here).
STEPS = ("mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit")
#: FormField sources, as the API names them: a value nobody set is nerd's own default.
SOURCES = {"spec": "nerd", "lab": "lab", "experiment": "experiment"}
#: Task states after which nothing more happens (a running task is any other).
ENDED = ("completed", "completed_with_warnings", "partial_success", "failed", "failed_qc", "cancelled", "cached")


def _utc_now() -> str:
    from nerd.store.schema import utc_now

    return utc_now()


def person(netid: str, name: Optional[str] = None) -> Dict[str, Any]:
    """``{id, netid, name}`` for a NetID (or a ``ppl_`` ID)."""
    from nerd.store.schema import person_id

    pid = person_id(netid)
    return {"id": pid, "netid": pid.split("_", 1)[1], "name": name or None}


# ---------------------------------------------------------------------------
# GET /me
# ---------------------------------------------------------------------------

def _lab(environ: Optional[Mapping[str, str]] = None):
    """(the joined lab or None, a warning or None). A lab not synced yet is a warning, not an error."""
    from nerd.settings.errors import SettingsError
    from nerd.settings.lab import load_lab
    from nerd.settings.user import load_user_config

    config = load_user_config(environ=environ)
    if config.lab_path is None:
        return None, None
    try:
        return load_lab(config.lab_path), None
    except SettingsError as exc:
        return None, str(exc)


def _people(lab: Any) -> List[Dict[str, Any]]:
    from nerd.settings import registry

    if lab is None:
        return []
    return [{"id": str(entry["id"]), "netid": str(entry.get("netid") or ""), "name": entry.get("name")}
            for entry in registry.list_entries(lab.root, "person") if "error" not in entry]


def me(*, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Who runs this server, and their lab.

    Keys: ``person`` ``{id, netid, name}`` (the NetID from ``nerd setup``,
    else the OS login), ``lab`` ``{name, path}`` or None, ``lab_warning``
    (why a joined lab could not be read), ``people`` (the lab registry's
    people, for names and initials), ``setup_needed`` (no NetID is set:
    ``nerd setup`` has not run) and ``now`` (the server's clock, ISO UTC).
    """
    from nerd.settings.services import current_person
    from nerd.settings.user import load_user_config

    config = load_user_config(environ=environ)
    lab, warning = _lab(environ)
    return {
        "person": person(current_person(environ=environ), config.name),
        "lab": {"name": lab.name, "path": str(lab.root)} if lab is not None else None,
        "lab_warning": warning,
        "people": _people(lab),
        "setup_needed": not config.netid,
        "now": _utc_now(),
        "version": _version(),
    }


def _version() -> str:
    from nerd import __version__

    return str(__version__)


# ---------------------------------------------------------------------------
# GET /experiments and GET /experiments/{e}
# ---------------------------------------------------------------------------

def _kind(counts: Mapping[str, int]) -> str:
    probing, nmr = counts.get("samples", 0) > 0, counts.get("nmr_reactions", 0) > 0
    return "both" if probing and nmr else ("nmr" if nmr else "probing")


def _scalar(conn: Any, sql: str, params: tuple = ()) -> Any:
    row = conn.execute(sql, params).fetchone()
    return row[0] if row is not None else None


def _activity(conn: Any) -> Dict[str, Any]:
    """Counts and the newest time anything was recorded, from a project reader."""
    ended = ", ".join("'%s'" % state for state in ENDED)
    counts = {
        "samples": int(_scalar(conn, "SELECT count(*) FROM temp.samples") or 0),
        "reaction_groups": int(_scalar(conn, "SELECT count(*) FROM temp.reaction_groups") or 0),
        "nmr_reactions": int(_scalar(conn, "SELECT count(*) FROM temp.nmr_reactions") or 0),
        "sequencing_runs": int(_scalar(conn, "SELECT count(*) FROM temp.sequencing_runs") or 0),
        "results": int(_scalar(conn, "SELECT count(*) FROM temp.results WHERE status NOT IN ('pending', "
                                     "'running')") or 0),
    }
    running = int(_scalar(conn, "SELECT count(*) FROM temp.core_tasks WHERE parent_task_id IS NULL "
                                "AND state NOT IN (%s)" % ended) or 0)
    picked = int(_scalar(conn, "SELECT count(*) FROM temp.results WHERE pick = 'picked'") or 0)
    times = [_scalar(conn, sql) for sql in (
        "SELECT max(created_at) FROM temp.results", "SELECT max(picked_at) FROM temp.results",
        "SELECT max(started_at) FROM temp.core_tasks", "SELECT max(ended_at) FROM temp.core_tasks",
        "SELECT max(created_at) FROM temp.samples", "SELECT max(created_at) FROM temp.nmr_reactions")]
    found = [str(value) for value in times if value]
    return {"counts": counts, "running_tasks": running, "picked_not_saved": picked,
            "last_activity": max(found) if found else None}


def _summary(path: Path, *, entry: Optional[Mapping[str, Any]] = None,
             me_id: Optional[str] = None) -> Dict[str, Any]:
    """One experiment as Home lists it; ``loaded`` is False (with ``problem``) when it cannot be read here."""
    from nerd.project import load_project
    from nerd.read import open_project_reader

    entry = entry or {}
    item: Dict[str, Any] = {
        "id": entry.get("experiment_id"), "name": entry.get("name") or Path(path).name,
        "title": None, "kind": "probing", "owner": None, "role": None, "path": str(path),
        "last_activity": entry.get("opened_at"), "counts": {}, "running_tasks": 0, "picked_not_saved": 0,
        "loaded": False, "problem": None, "opened_at": entry.get("opened_at"),
    }
    try:
        project = load_project(Path(path))
        item.update(id=project.project_uuid or item["id"], name=project.name)
        if project.owner:
            item["owner"] = person(project.owner)["id"]
        conn = open_project_reader(project.root)
        try:
            activity = _activity(conn)
        finally:
            conn.close()
    except (NerdUserError, OSError, ValueError) as exc:
        item["problem"] = str(exc)
        return item
    except Exception as exc:  # sqlite3.Error mid-sync: show the experiment, unread
        item["problem"] = "%s: %s" % (type(exc).__name__, exc)
        return item
    item.update(activity, loaded=True, kind=_kind(activity["counts"]))
    item["last_activity"] = activity["last_activity"] or entry.get("opened_at")
    if me_id is not None and item["owner"] is not None:
        item["role"] = "owner" if item["owner"] == me_id else "collaborator"
    return item


def _me_id(environ: Optional[Mapping[str, str]] = None) -> str:
    from nerd.settings.services import current_person

    return person(current_person(environ=environ))["id"]


def experiments(*, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Home's list: every experiment opened on this computer (``[[recent_experiments]]``), latest first.

    Each item: ``id`` (exp_), ``name``, ``title`` (None: experiments have no
    title yet), ``kind`` (``probing``, ``nmr`` or ``both``), ``owner``
    (ppl_), ``role`` (``owner`` or ``collaborator``), ``path``,
    ``last_activity`` (newest result, pick, task or input; else when it
    was opened), ``counts`` (samples, reaction_groups, nmr_reactions,
    sequencing_runs, results), ``running_tasks``, ``picked_not_saved``,
    ``loaded`` (False when the folder cannot be read here, with ``problem``
    saying why) and ``opened_at``.
    """
    from nerd.settings.services import project_list

    me_id = _me_id(environ)
    items = []
    for entry in project_list(environ=environ).get("experiments", []):
        if not entry.get("exists"):
            item = _summary(Path(entry["path"]), entry=entry, me_id=me_id)
            item["problem"] = "The folder %s is not here (or has no .nerd/experiment.toml)." % entry["path"]
            items.append(item)
            continue
        items.append(_summary(Path(entry["path"]), entry=entry, me_id=me_id))
    return {"experiments": items}


def new_experiment(path: str, *, name: Optional[str] = None, existing: bool = False,
                   environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Create an experiment folder (``nerd experiment new PATH --name NAME``) and return Home's item for it.

    The one function here that writes: it is the CLI's own
    :func:`nerd.settings.services.project_new`, so the folder, the
    experiment file and the empty inputs store are the same.
    """
    from nerd.settings.services import project_new

    if not str(path).strip():
        raise NerdUserError("Name a folder for the experiment.")
    made = project_new(Path(str(path).strip()), name=(name or "").strip() or None,
                       existing=existing, environ=environ)
    root = Path(made["experiment_root"])
    entry = {"experiment_id": made["experiment_id"], "name": made["name"], "opened_at": _utc_now()}
    return _summary(root, entry=entry, me_id=_me_id(environ))


def experiment_header(root: Path, *, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The header of one experiment: Home's item plus ``default_executor``, ``executors`` (the
    experiment's and the lab's) and ``output_dir``.

    Raises the experiment's own error (a missing inputs store, a 0.2
    project) instead of returning ``loaded: False``.
    """
    from nerd.project import load_project
    from nerd.read import open_project_reader
    from nerd.settings.services import known_executors

    project = load_project(Path(root))
    conn = open_project_reader(project.root)
    try:
        activity = _activity(conn)
    finally:
        conn.close()
    me_id = _me_id(environ)
    executors = list(known_executors(project, environ=environ))
    owner = person(project.owner)["id"] if project.owner else None
    return dict(activity, **{
        "id": project.project_uuid, "name": project.name, "title": None, "kind": _kind(activity["counts"]),
        "owner": owner, "role": "owner" if owner == me_id else "collaborator", "path": str(project.root),
        "loaded": True, "problem": None, "default_executor": project.default_executor,
        "executors": executors, "output_dir": str(project.output_dir),
        "last_activity": activity["last_activity"],
    })


# ---------------------------------------------------------------------------
# GET /experiments/{e}/inputs
# ---------------------------------------------------------------------------

def _rows(conn: Any, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
    return [dict(row) for row in conn.execute(sql, params)]


def _additives(conn: Any, table: str, key: str) -> Dict[str, List[Dict[str, Any]]]:
    found: Dict[str, List[Dict[str, Any]]] = {}
    for row in conn.execute("SELECT %s, additive_id, concentration, unit FROM temp.%s ORDER BY %s, additive_id"
                            % (key, table, key)):
        found.setdefault(str(row[0]), []).append(
            {"additive": str(row[1]), "concentration": row[2], "unit": row[3]})
    return found


#: reaction_groups column -> the key of ``fixed`` (fixtures name references without ``_id``).
_FIXED = (("temperature_c", "temperature_c"), ("construct_id", "construct"), ("buffer_id", "buffer"),
          ("probe_id", "probe"), ("probe_concentration_m", "probe_concentration_m"),
          ("reaction_time_s", "reaction_time_s"), ("rt_protocol", "rt_protocol"))


def _registry(conn: Any, constructs: set, buffers: set, additives: set, probes: set) -> Dict[str, Any]:
    """The registry entries the inputs reference, as in fixtures/lab.json."""
    def wanted(table: str, keys: set) -> List[Dict[str, Any]]:
        return [row for row in _rows(conn, "SELECT * FROM temp.%s ORDER BY id" % table) if row["id"] in keys]

    out_constructs = []
    for row in wanted("constructs", constructs):
        nts = [{"site": int(r[0]), "base": str(r[1]), "region": str(r[2])} for r in conn.execute(
            "SELECT site, base, base_region FROM temp.nucleotides WHERE construct_id = ? ORDER BY site",
            (row["id"],))]
        out_constructs.append({
            "id": row["id"], "name": row["name"], "disp_name": row["disp_name"], "family": row["family"],
            "version": row["version"], "sequence": row["sequence"], "length_nt": len(nts),
            "nucleotides": nts, "added_by": row["added_by"]})
    out_buffers = []
    for row in wanted("buffers", buffers):
        components = [{"name": r[0], "concentration": r[1], "unit": r[2]} for r in conn.execute(
            "SELECT name, concentration, unit FROM temp.buffer_components WHERE buffer_id = ? ORDER BY position",
            (row["id"],))]
        out_buffers.append({"id": row["id"], "name": row["name"], "disp_name": row["disp_name"], "pH": row["pH"],
                            "components": components, "composition_text": row["composition"],
                            "added_by": row["added_by"]})
    return {
        "constructs": out_constructs,
        "buffers": out_buffers,
        "additives": [{"id": r["id"], "name": r["name"], "kind": r["kind"], "default_unit": r["default_unit"],
                       "added_by": r["added_by"]} for r in wanted("additives", additives)],
        "probes": [{"id": r["id"], "name": r["name"], "disp_name": r["disp_name"], "solvent": r["solvent"]}
                   for r in wanted("probes", probes)],
        "people": [{"id": r["id"], "netid": r["netid"], "name": r["name"]}
                   for r in _rows(conn, "SELECT * FROM temp.people ORDER BY id")],
    }


def experiment_inputs(root: Path) -> Dict[str, Any]:
    """Sequencing runs, samples, reaction groups and NMR reactions, with the registry entries they reference.

    The shapes are ``fixtures/inputs.json`` and ``fixtures/nmr.json``.
    A sample names its first reaction group (``reaction_group``) and all of
    them (``reaction_groups``); ``derived_samples`` lists samples made from
    another (``sample``) by subsampling or filtering.
    """
    from nerd.project import load_project
    from nerd.read import open_project_reader

    project = load_project(Path(root))
    conn = open_project_reader(project.root)
    try:
        runs = [{"id": r["id"], "name": r["run_name"], "date": r["date"], "sequencer": r["sequencer"],
                 "run_manager": r["run_manager"]}
                for r in _rows(conn, "SELECT * FROM temp.sequencing_runs ORDER BY date, run_name, id")]
        members: Dict[str, List[str]] = {}
        groups_of: Dict[str, List[str]] = {}
        for row in conn.execute(
                "SELECT m.group_id, m.sample_id FROM temp.reaction_group_members m JOIN temp.samples s "
                "ON s.id = m.sample_id JOIN temp.reaction_groups g ON g.id = m.group_id "
                "ORDER BY g.label, s.reaction_time_s, s.id"):
            members.setdefault(str(row[0]), []).append(str(row[1]))
            groups_of.setdefault(str(row[1]), []).append(str(row[0]))
        groups = []
        for row in _rows(conn, "SELECT * FROM temp.reaction_groups ORDER BY label"):
            fixed = {key: row[column] for column, key in _FIXED if row[column] is not None}
            groups.append({"id": row["id"], "label": row["label"], "varies": row["varies"], "fixed": fixed,
                           "sample_ids": members.get(row["id"], [])})
        sample_additives = _additives(conn, "sample_additives", "sample_id")
        samples = []
        for row in _rows(conn, "SELECT * FROM temp.samples ORDER BY sample_name, id"):
            in_groups = groups_of.get(row["id"], [])
            samples.append({
                "id": row["id"], "name": row["sample_name"], "reaction_group": in_groups[0] if in_groups else None,
                "reaction_groups": in_groups, "construct": row["construct_id"], "buffer": row["buffer_id"],
                "additives": sample_additives.get(row["id"], []), "temperature_c": row["temperature_c"],
                "probe": row["probe_id"], "probe_concentration_m": row["probe_concentration_m"],
                "reaction_time_s": row["reaction_time_s"], "treated": bool(row["treated"]),
                "replicate": row["replicate"], "rt_protocol": row["rt_protocol"],
                "sequencing_run": row["sequencing_run_id"], "r1": row["r1_file"], "r2": row["r2_file"],
                "fq_dir": row["fq_dir"], "fq_source": row["fq_source"], "done_by": row["done_by"],
            })
        derived = [{"id": r["id"], "name": r["child_name"], "sample": r["parent_sample_id"], "kind": r["kind"],
                    "tool": r["tool"]}
                   for r in _rows(conn, "SELECT * FROM temp.derived_samples ORDER BY child_name, id")]
        nmr_additives = _additives(conn, "nmr_reaction_additives", "nmr_reaction_id")
        nmr = []
        for row in _rows(conn, "SELECT * FROM temp.nmr_reactions ORDER BY reaction_type, temperature_c, "
                               "replicate, id"):
            nmr.append({
                "id": row["id"], "label": Path(str(row["kinetic_data_dir"])).name,
                "reaction_type": row["reaction_type"], "temperature_c": row["temperature_c"],
                "replicate": row["replicate"], "substrate": row["substrate"],
                "substrate_concentration_m": row["substrate_concentration_m"], "probe": row["probe_id"],
                "probe_concentration_m": row["probe_concentration_m"], "probe_solvent": row["probe_solvent"],
                "buffer": row["buffer_id"], "additives": nmr_additives.get(row["id"], []),
                "nmr_machine": row["nmr_machine"], "num_scans": row["num_scans"],
                "time_per_read_min": row["time_per_read_min"], "total_kinetic_reads": row["total_kinetic_reads"],
                "total_kinetic_time_s": row["total_kinetic_time_s"],
            })
        used = lambda key, *lists: {item[key] for items in lists for item in items if item.get(key)}  # noqa: E731
        additive_ids = {a["additive"] for item in samples + nmr for a in item["additives"]}
        registry = _registry(
            conn, used("construct", samples) | {g["fixed"]["construct"] for g in groups if "construct" in g["fixed"]},
            used("buffer", samples, nmr) | {g["fixed"]["buffer"] for g in groups if "buffer" in g["fixed"]},
            additive_ids, used("probe", samples, nmr) | {g["fixed"]["probe"] for g in groups if "probe" in g["fixed"]})
    finally:
        conn.close()
    return {
        "experiment": project.project_uuid, "owner": person(project.owner)["id"] if project.owner else None,
        "sequencing_runs": runs, "reaction_groups": groups, "samples": samples, "derived_samples": derived,
        "nmr_reactions": nmr, "registry": registry,
    }


# ---------------------------------------------------------------------------
# GET /lab/registry
# ---------------------------------------------------------------------------

def lab_registry(*, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The joined lab's registry, ``{constructs, buffers, additives, probes, people, sequencing_runs}``.

    Items have the shapes of the ``registry`` block of
    :func:`experiment_inputs`: the lab's entries are copied into an in-memory
    store as an import would copy them (:func:`nerd.inputs.registry.write_copy`)
    and read back the same way. nerd's built-in entries (the dms and etoh
    probes) are listed unless the lab has its own entry with that ID; with
    no lab joined (or one not synced yet) they are all there is. An entry
    that cannot be read is left out.
    """
    import sqlite3

    from nerd.inputs import registry as reg
    from nerd.inputs.issues import Issues
    from nerd.store import schema

    lab, _warning = _lab(environ)
    lab_root = lab.root if lab is not None else None
    issues = Issues()
    entries = reg.with_builtins(reg.lab_entries(lab_root, issues))
    people = reg.lab_people(lab_root, issues)
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        # TEMP tables: _registry reads temp.<table>, as it does over an experiment reader.
        for name, group, sql in schema.TABLES:
            if group == schema.REGISTRY:
                conn.execute(sql.replace("CREATE TABLE ", "CREATE TEMP TABLE ", 1))
        ids: Dict[str, set] = {kind: set() for kind in reg.KINDS}
        for entry in entries:
            try:
                conn.execute("SAVEPOINT entry")
                reg.write_copy(conn, entry, owner_id="")
                conn.execute("RELEASE entry")
            except (sqlite3.Error, KeyError, TypeError, ValueError):
                conn.execute("ROLLBACK TO entry")
                conn.execute("RELEASE entry")
                continue
            ids[entry.kind].add(entry.id)
        conn.executemany("INSERT OR IGNORE INTO people (id, netid, name) VALUES (?, ?, ?)",
                         [(p["id"], p["id"].split("_", 1)[1], p["name"]) for p in people])
        found = _registry(conn, ids["construct"], ids["buffer"], ids["additive"], ids["probe"])
    finally:
        conn.close()
    found["sequencing_runs"] = [
        {"id": entry.id, "name": entry.content["run_name"], "date": entry.content["date"],
         "sequencer": entry.content["sequencer"], "run_manager": entry.content["run_manager"],
         "added_by": entry.added_by}
        for entry in sorted(reg.lab_runs(lab_root, issues), key=lambda e: (e.content["date"], e.content["run_name"]))]
    return found


# ---------------------------------------------------------------------------
# GET /settings
# ---------------------------------------------------------------------------

#: Settings sources, as the API names them: a value no file sets is nerd's own default.
SETTING_SOURCES = {"spec": "nerd", "default": "nerd", "preset": "nerd"}


def _shown(value: Any) -> str:
    import json

    value = plain(value)
    return value if isinstance(value, str) else json.dumps(value)


def _overrides(lower: List[Any]) -> str:
    """``lab: 4``: the value of the next level down that this one replaces, or ""."""
    for source, value in lower:
        if value is not None:
            return "%s: %s" % (SETTING_SOURCES.get(source, source), _shown(value))
    return ""


def settings_levels(root: Optional[Path] = None, *,
                    environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Every setting the Settings page shows, with the level it comes from and what it overrides.

    ``{experiment, lab, lab_warning, sections: [{section, rows: [{key, value,
    source, origin, overrides}]}]}``. Sections are each step's defaults
    (``mut_count defaults``, ...: every key ``nerd defaults show`` lists,
    engine options included) and each executor the experiment or lab
    defines (``executor quest``). ``source`` is the level that set the
    value: ``nerd`` (nerd's default, or for an executor field a packaged
    ``preset``), ``lab``, ``experiment``, and for an executor field also
    ``user`` (your user config) or ``env``. ``overrides`` names the
    lower level's value it replaces (``lab: 4``), else "". ``origin`` is
    the file that set it ("" for nerd's default).
    """
    from nerd.settings.errors import SettingsError
    from nerd.settings.services import settings_for
    from nerd.settings.step_defaults import STEPS as DEFAULT_STEPS
    from nerd.settings.step_defaults import _layer_defaults, step_fields

    project = None
    if root is not None:
        from nerd.project import load_project

        project = load_project(Path(root))
    settings = settings_for(project, environ=environ)
    sections: List[Dict[str, Any]] = []
    for step in DEFAULT_STEPS:
        layers = {source: leaves for source, _origin, leaves in _layer_defaults(settings, step)}
        rows = []
        for field in step_fields(step, settings)["fields"]:
            below = {"experiment": [("lab", layers.get("lab", {}).get(field.key)), ("spec", field.default)],
                     "lab": [("spec", field.default)]}.get(field.source, [])
            rows.append({"key": field.key, "value": plain(field.effective),
                         "source": SETTING_SOURCES.get(field.source, field.source), "origin": field.origin or "",
                         "overrides": _overrides(below)})
        sections.append({"section": "%s defaults" % step, "rows": rows})
    for name in settings.executor_names():
        try:
            resolved = settings.executor(name)
        except SettingsError:
            continue
        rows = []
        for key, setting in resolved.fields.items():
            rows.append({"key": key, "value": plain(setting.effective),
                         "source": SETTING_SOURCES.get(setting.source, setting.source),
                         "origin": setting.origin or "",
                         "overrides": _overrides([(source, value) for source, _origin, value in setting.overridden])})
        sections.append({"section": "executor %s" % name, "rows": rows})
    return {"experiment": project.project_uuid if project is not None else None,
            "lab": str(settings.lab.path) if settings.lab else None, "lab_warning": settings.lab_warning,
            "sections": sections}


# ---------------------------------------------------------------------------
# GET /specs/{step}
# ---------------------------------------------------------------------------

def step_spec(step: str, *, root: Optional[Path] = None,
              environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """A step's JSON Schema (as ``nerd describe STEP --json``) and its form, with each default's source.

    ``properties`` has one entry per key a form shows (dotted, engine
    options included): ``type``, ``x-kind`` (how to ask), ``description``,
    ``default`` (the value a run gets: the experiment's default, else the
    lab's, else nerd's), ``x-nerd-default``, ``x-source`` (``nerd``, ``lab``
    or ``experiment``), ``x-origin`` (the file that set it), ``x-unit``,
    ``enum`` and ``x-optional``. ``schema`` is the full JSON Schema. With
    ``root``, the experiment's ``[defaults.STEP]`` count; without it, only
    the lab's.
    """
    from nerd.services.runs import step_name
    from nerd.settings.services import settings_for
    from nerd.settings.step_defaults import step_fields
    from nerd.specs import WORKFLOW_SPECS, workflow_schema

    name = step_name(step)
    project = None
    if root is not None:
        from nerd.project import load_project

        project = load_project(Path(root))
    form = step_fields(name, settings_for(project, environ=environ), include_extra=False)
    properties: Dict[str, Any] = {}
    for field in form["fields"]:
        properties[field.key] = {
            "type": field.type, "x-kind": field.kind, "description": field.meaning,
            "default": plain(field.effective), "x-nerd-default": plain(field.default),
            "x-source": SOURCES.get(field.source, field.source), "x-origin": field.origin or None,
            "x-unit": field.units, "enum": plain(field.choices), "x-optional": field.optional,
        }
    return {
        "step": name, "title": name, "description": WORKFLOW_SPECS[name].summary, "type": "object",
        "engine": form["engine"], "options_key": form["options_key"],
        "experiment": project.project_uuid if project is not None else None,
        "properties": properties, "schema": workflow_schema(name),
    }


# ---------------------------------------------------------------------------
# POST /executors/{name}/check (S9)
# ---------------------------------------------------------------------------

def _done(code: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], code, stdout, stderr)


def _bounded(call: Any, timeout: float) -> Optional[subprocess.CompletedProcess]:
    """``call()`` or None when it takes longer than ``timeout`` seconds.

    The runner's own timeout ends the ssh process at the same time; this
    bound holds even for a runner that ignores it, so the request never
    waits longer.
    """
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nerd-executor-check")
    try:
        return pool.submit(call).result(timeout=timeout)
    except FutureTimeout:
        return None
    except subprocess.TimeoutExpired:
        return None
    finally:
        pool.shutdown(wait=False)


def _detail(result: subprocess.CompletedProcess) -> str:
    for text in (result.stderr, result.stdout):
        lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
        if lines:
            return lines[-1]
    return "exit %s" % result.returncode


def check_executor(name: str, *, root: Optional[Path] = None, runner_factory: Any = None,
                   timeout: Optional[float] = None,
                   environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """A quick check of an executor (S9): connect and list its remote base folder, within ``timeout`` (≤ 10 s).

    One command goes over SSH (BatchMode: nerd never waits on a password
    prompt): ``ls -1A`` of ``remote_base_dir``. Returns ``{ok, executor,
    host, user, remote_base_dir, entries, message, hint, checked_at}``;
    ``entries`` is how many names the folder holds. A local executor needs
    no connection and is always ok. Nothing keeps running afterwards and
    nothing is created. ``nerd executor test`` checks more (Slurm,
    containers) and takes longer.
    """
    from nerd.settings import remote
    from nerd.settings.errors import SettingsError
    from nerd.settings.executors import executor_profile_for
    from nerd.settings.services import settings_for

    limit = float(min(timeout if timeout is not None else remote.SSH_TIMEOUT, remote.SSH_TIMEOUT))
    checked_at = _utc_now()
    project = None
    if root is not None:
        from nerd.project import load_project

        project = load_project(Path(root))
    settings = settings_for(project, environ=environ)
    out: Dict[str, Any] = {"ok": False, "executor": name, "host": None, "user": None, "remote_base_dir": None,
                           "entries": None, "message": "", "hint": None, "checked_at": checked_at}
    local = "%s runs on this computer; nothing to connect to." % name
    if name == "local" and name not in settings.executor_names():
        out.update(ok=True, host="localhost", message=local)  # nerd's built-in local executor
        return out
    try:
        profile = executor_profile_for(name, settings)
    except SettingsError:
        raise
    except ValueError as exc:  # a profile that does not validate
        raise SettingsError(str(exc), hint="`nerd executor show %s` lists its fields." % name) from exc
    resolved_user = settings.executor(name).user
    host = profile.options.get("host")
    user = profile.options.get("user") or (resolved_user.value if resolved_user is not None else None)
    base = profile.options.get("remote_base_dir")
    out.update(host=host, user=user, remote_base_dir=str(base) if base else None)
    if profile.executor_type == "local":
        out.update(ok=True, host="localhost", message=local)
        return out
    if not host:
        out.update(message="Executor %s has no host." % name, hint="Run `nerd executor add %s`." % name)
        return out
    factory = runner_factory or remote.default_runner_factory()
    runner = factory(profile)
    command = "ls -1A -- %s" % shlex.quote(str(base)) if base else "true"
    result = _bounded(lambda: runner.run(command, timeout=int(max(1, round(limit)))), limit)
    if result is None or result.returncode == 124:
        out.update(message="nerd could not reach %s within %g s." % (host, limit), hint=remote.login_hint(host))
    elif result.returncode == 255:
        out.update(message="nerd could not connect to %s without a prompt: %s" % (host, _detail(result)),
                   hint=remote.login_hint(host))
    elif result.returncode != 0:
        out.update(message="nerd connected to %s, but cannot list %s: %s" % (host, base, _detail(result)),
                   hint="Create the folder (ssh %s 'mkdir -p %s') or run `nerd executor add %s`."
                        % (host, base, name))
    elif not base:
        out.update(ok=True, message="nerd connected to %s; no remote_base_dir is set." % host,
                   hint="Run `nerd executor add %s` to set your folders." % name)
    else:
        names = [line for line in (result.stdout or "").splitlines() if line.strip()]
        out.update(ok=True, entries=len(names),
                   message="nerd connected to %s%s; %s holds %d item%s." % (
                       host, " as %s" % user if user else "", base, len(names), "" if len(names) == 1 else "s"))
    return out


__all__ = ["STEPS", "person", "me", "experiments", "experiment_header", "experiment_inputs", "lab_registry",
           "settings_levels", "step_spec", "check_executor"]
