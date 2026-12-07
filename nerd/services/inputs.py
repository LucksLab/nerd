"""Inputs: import samples, NMR reactions and reaction groups (the project owner only), and list them.

Every import is a create task (:mod:`nerd.tasks.create`), recorded in the
inputs store, and goes through :func:`nerd.inputs.create_inputs`: a sample
sheet, a create config and a new reaction group are checked by the same
rules. Each import runs in two steps, so a caller can start a run log
between them:

* ``prepare_*`` builds the create config and checks it against the spec
  (strict keys, did-you-mean), with the project's defaults; it writes
  nothing and raises :class:`~nerd.errors.NerdUserError` with a hint;
* :func:`run_create` plans (``dry_run``) or runs the import and returns
  the :class:`nerd.tasks.service.TaskOutcome` (``to_dict()`` is JSON):
  ``status``, ``task_id``, ``run_dir``, ``store``, ``summary`` and, for a
  dry run, ``plan`` (``plan["inputs"]`` is the import's report).

``create_samples``, ``create_entries`` (construct, buffer and sequencing
run files), ``create_nmr`` and ``create_group`` do both. The
``list_*`` functions read every store file and write nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from nerd.errors import ConfigError, NerdUserError
from nerd.services.common import PathLike, ProjectLike, names, open_reader

#: What each group's mut_count state means in :func:`list_groups`.
COUNTED_STATES = {
    "done": "counted", "partial": "partly counted", "running": "being counted", "failed": "failed",
    "not_run": "uncounted", "n/a": "no samples",
}


@dataclass
class CreateRequest:
    """An import, checked and ready to run.

    ``config`` is what the create task reads (a YAML path, or a config built
    in memory for a sheet or a new group); ``resolved`` is it with the
    project's defaults; ``task_kwargs`` go to the task (a sheet's rows).
    """

    kind: str
    config: Any
    resolved: Any
    task_kwargs: Optional[Dict[str, Any]] = None
    project_root: Optional[Path] = None

    @property
    def label(self) -> str:
        return str((self.resolved.get("run") or {}).get("label") or "")


def _check(kind: str, config: Any, project: ProjectLike) -> CreateRequest:
    from nerd.configuration import resolve_config, selected_workflow, validate_config
    from nerd.project import ProjectContext, ProjectConfig

    if isinstance(project, ProjectConfig):
        project = project.root
    context = ProjectContext(project=Path(project) if project is not None else None)
    resolved, project_cfg = resolve_config(config, context=context)
    steps = [name for name in ("mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit") if name in resolved]
    if steps and "create" not in resolved and "nmr_create" not in resolved:
        source = getattr(resolved, "source_path", None)
        raise ConfigError("%s is a %s config, not an import." % (Path(str(source)).name, steps[0]),
                          hint="Run it with `nerd run %s %s`." % (steps[0], Path(str(source)).name))
    if kind == "nmr" and "nmr_create" not in resolved:
        raise ConfigError("%s has no nmr_create: block, so it imports no NMR reactions."
                          % Path(str(resolved.source_path)).name,
                          hint="Import samples with `nerd create samples`; NMR reactions go under nmr_create: "
                               "reactions:.")
    selected_workflow(resolved, "create")
    validate_config(resolved, workflow="create", check_inputs=False)
    root = Path(project_cfg.root) if project_cfg is not None else None
    return CreateRequest(kind, config, resolved, project_root=root)


def prepare_samples(source: PathLike, *, label: Optional[str] = None,
                    project: ProjectLike = None) -> CreateRequest:
    """A sample sheet (CSV/TSV) or a create config (YAML), checked.

    ``label`` is a sheet's ``run.label`` (default: the sheet's file stem); a
    YAML config names its own.
    """
    from nerd.inputs import load_sheet_inputs
    from nerd.samples import is_sheet_path, sheet_run_config

    path = Path(source).expanduser().resolve()
    if path.is_dir():
        raise ConfigError(folder_message(path), hint=folder_hint(path))
    if not is_sheet_path(path):
        if label is not None:
            raise ConfigError("A label is only given for a sample sheet; %s names its own run.label." % path.name,
                              hint="Set run.label in the YAML config instead.")
        return _check("samples", path, project)
    request = _check("samples", sheet_run_config(path, label), project)
    # The sheet's rows go to the create task as they are read for the inputs
    # import, so the CLI, the web UI and `nerd samples check` agree on every column.
    request.task_kwargs = {"inputs": load_sheet_inputs(path), "origin": path}
    return request


def prepare_entries(paths: Sequence[PathLike], *, label: Optional[str] = None,
                    project: ProjectLike = None) -> CreateRequest:
    """Entry files (``.construct``, ``.buffer``, ``.seqrun``) and folders of them, as one import, checked.

    The import adds the constructs and buffers to the lab registry (when a
    lab is joined) and everything to the experiment, all or nothing, with
    the checks every import makes (see :mod:`nerd.inputs.entries`).
    """
    from nerd.inputs.entries import read_entry_files
    from nerd.services.common import find_project
    from nerd.utils.config import LoadedConfig

    sections = read_entry_files(paths)
    root = Path(find_project(project).root)
    data = {"run": {"label": label or "entries"}, "create": {key: [dict(row) for row in rows]
                                                             for key, rows in sections.items()}}
    # Built in memory, placed in the experiment for the path rule; each row names its own file.
    config = LoadedConfig(data, root / ".nerd" / "entries.yaml")
    request = _check("samples", config, root)
    request.task_kwargs = {"inputs": sections, "origin": root / ".nerd" / "entries.yaml"}
    return request


def create_entries(paths: Sequence[PathLike], *, label: Optional[str] = None, project: ProjectLike = None,
                   person: Optional[str] = None, dry_run: bool = False):
    """Import entry files (:func:`prepare_entries`, then :func:`run_create`)."""
    return run_create(prepare_entries(paths, label=label, project=project), project=project, person=person,
                      dry_run=dry_run)


def folder_message(path: Path) -> str:
    return "%s is a folder; `nerd create samples` takes a sample sheet or a create config." % path.name


def folder_hint(path: Path) -> str:
    return ("Build a sheet from its FASTQ names with `nerd samples infer %s -o samples.csv --pattern ...`, "
            "check it with `nerd samples check samples.csv`, then run `nerd create samples samples.csv`." % path)


def prepare_nmr(config: PathLike, *, project: ProjectLike = None) -> CreateRequest:
    """A create config with an ``nmr_create:`` block (NMR reactions), checked."""
    from nerd.samples import is_sheet_path

    path = Path(config).expanduser().resolve()
    if is_sheet_path(path):
        raise ConfigError("NMR reactions are imported from a YAML config, not a sample sheet (%s)." % path.name,
                          hint="Write a config with run: {label: ...} and nmr_create: {reactions: ...}; "
                               "`nerd config init create` writes a template.")
    return _check("nmr", path, project)


def _group_members(root: Path, ref: str) -> List[str]:
    """The sample IDs of a stored reaction group (by label or grp_ ID)."""
    from nerd.steps.stores import inputs_path, open_inputs

    store = inputs_path(root)
    if not store.is_file():
        raise NerdUserError("Experiment %s has no inputs yet, so it has no reaction group %s." % (root, ref),
                            hint="Import samples with `nerd create samples` first.")
    conn = open_inputs(store)
    try:
        row = conn.execute("SELECT id FROM reaction_groups WHERE label = ? OR id = ?", (ref, ref)).fetchone()
        if row is None:
            raise NerdUserError("There is no reaction group %s in this experiment." % ref,
                                hint="`nerd status` lists every reaction group.")
        return [str(r[0]) for r in conn.execute(
            "SELECT sample_id FROM reaction_group_members WHERE group_id = ? ORDER BY sample_id", (row[0],))]
    finally:
        conn.close()


def _group_exists(root: Path, label: str) -> bool:
    from nerd.steps.stores import inputs_path, open_inputs

    store = inputs_path(root)
    if not store.is_file():
        return False
    conn = open_inputs(store)
    try:
        return conn.execute("SELECT 1 FROM reaction_groups WHERE label = ?", (label,)).fetchone() is not None
    finally:
        conn.close()


def prepare_group(label: str, varies: str, samples: Sequence[str] = (), *, from_group: Optional[str] = None,
                  project: ProjectLike = None) -> CreateRequest:
    """A new reaction group of samples already imported, checked.

    ``samples`` are sample names or smp_ IDs; ``from_group`` (a label or
    grp_ ID) adds that group's samples first. Membership is many-to-many:
    the samples stay in their other groups. The group is planned exactly
    like a group in an import (only ``varies`` may differ among its treated
    samples; untreated controls are exempt), and its label must be new.
    """
    from nerd.inputs.conditions import parse_varies
    from nerd.services.common import find_project
    from nerd.utils.config import LoadedConfig

    label = str(label or "").strip()
    if not label:
        raise NerdUserError("A reaction group needs a label.", hint="Give the new group's label first.")
    try:
        condition = parse_varies(varies)
    except ValueError as exc:
        raise NerdUserError(str(exc)) from None
    if condition is None:
        raise NerdUserError("A reaction group needs the condition it varies.",
                            hint="Give time, temperature, probe_concentration or additive:<name>.")
    root = Path(find_project(project).root)
    if _group_exists(root, label):
        raise NerdUserError("Reaction group %s already exists in this experiment." % label,
                            hint="Choose a new label; `nerd status` lists the groups.")
    members = names(_group_members(root, from_group) if from_group else ()) + names(samples)
    members = list(dict.fromkeys(members))
    if not members:
        raise NerdUserError("Reaction group %s has no samples." % label,
                            hint="Name its samples (names or smp_ IDs), or start from a group with --from-group.")
    group = {"label": label, "varies": condition, "samples": members}
    data = {"run": {"label": "group_%s" % label}, "create": {"reaction_groups": [group]}}
    # Built in memory: the source path only places the config (project
    # discovery, the path rule); nothing reads it.
    config = LoadedConfig(data, Path.cwd() / ("nerd-create-group-%s.yaml" % label))
    request = _check("group", config, root)
    request.task_kwargs = {"inputs": {"reaction_groups": [dict(group)]}}
    return request


def run_create(request: CreateRequest, *, project: ProjectLike = None, person: Optional[str] = None,
               dry_run: bool = False):
    """Plan (``dry_run``) or run an import; only the project owner may (others get a NerdUserError)."""
    from nerd.project import ProjectConfig
    from nerd.tasks import service

    if isinstance(project, ProjectConfig):
        project = project.root
    if project is None and request.kind == "group":
        project = request.project_root
    kwargs: Dict[str, Any] = {"dry_run": dry_run, "project": project, "task_kwargs": request.task_kwargs}
    if person is not None:
        kwargs["person"] = person
    return service.run_task("create", request.config, **kwargs)


def create_samples(source: PathLike, *, label: Optional[str] = None, project: ProjectLike = None,
                   person: Optional[str] = None, dry_run: bool = False):
    """Import a sample sheet or a create config (:func:`prepare_samples`, then :func:`run_create`)."""
    return run_create(prepare_samples(source, label=label, project=project), project=project, person=person,
                      dry_run=dry_run)


def create_nmr(config: PathLike, *, project: ProjectLike = None, person: Optional[str] = None,
               dry_run: bool = False):
    """Import the NMR reactions of a create config (:func:`prepare_nmr`, then :func:`run_create`)."""
    return run_create(prepare_nmr(config, project=project), project=project, person=person, dry_run=dry_run)


def create_group(label: str, varies: str, samples: Sequence[str] = (), *, from_group: Optional[str] = None,
                 project: ProjectLike = None, person: Optional[str] = None, dry_run: bool = False):
    """Define a reaction group of imported samples (:func:`prepare_group`, then :func:`run_create`)."""
    request = prepare_group(label, varies, samples, from_group=from_group, project=project)
    return run_create(request, project=project, person=person, dry_run=dry_run)


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------

def list_groups(project: ProjectLike = None) -> List[Dict[str, Any]]:
    """Every reaction group, by label, with how far mut_count has counted its samples.

    Keys: ``id``, ``label``, ``varies``, ``construct``, ``probe``,
    ``temperature_c``, ``n_samples``, ``n_counted``, ``mut_count`` (the
    status matrix's state: done, partial, running, failed, not_run or n/a),
    ``counted`` (True when every sample has a usable result) and ``state``
    (in words: counted, partly counted, uncounted, ...).
    """
    from nerd.read import status_matrix

    _, conn = open_reader(project)
    try:
        matrix = status_matrix(conn)
    finally:
        conn.close()
    rows = []
    for row in matrix.groups:
        cell = row.cells["mut_count"]
        rows.append({
            "id": row.id, "label": row.label, "varies": row.info.get("varies"),
            "construct": row.info.get("construct"), "probe": row.info.get("probe"),
            "temperature_c": row.info.get("temperature_c"), "n_samples": row.info.get("n_samples"),
            "n_counted": cell.n_done, "mut_count": cell.state, "counted": cell.state == "done",
            "state": COUNTED_STATES.get(cell.state, cell.state),
        })
    return rows


def list_samples(project: ProjectLike = None, *, group: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every sample (or a reaction group's, by label or grp_ ID), with whether it is counted.

    Keys: the columns of ``v_samples`` (``sample_id``, ``sample_name``,
    ``reaction_groups``, conditions, ...) plus ``counted`` (True when it
    has a usable mut_count result).
    """
    _, conn = open_reader(project)
    try:
        sql = "SELECT s.* FROM temp.v_samples s"
        params: List[Any] = []
        if group:
            sql += (" WHERE s.sample_id IN (SELECT m.sample_id FROM temp.reaction_group_members m "
                    "JOIN temp.reaction_groups g ON g.id = m.group_id WHERE g.label = ? OR g.id = ?)")
            params += [group, group]
        rows = [dict(row) for row in conn.execute(sql + " ORDER BY s.sample_name, s.sample_id", params)]
        counted = {str(row[0]) for row in conn.execute(
            "SELECT subject_id FROM temp.v_results WHERE step = 'mut_count' AND is_latest = 1")}
    finally:
        conn.close()
    for row in rows:
        row["counted"] = row["sample_id"] in counted
    return rows


def list_nmr_reactions(project: ProjectLike = None) -> List[Dict[str, Any]]:
    """Every NMR reaction with its nmr_kinetic_fit state.

    Keys: ``id``, ``label`` (the kinetic data folder), ``reaction_type``,
    ``temperature_c``, ``replicate``, ``substrate``, ``nmr_kinetic_fit``
    (done, running, failed or not_run) and ``fitted``.
    """
    from nerd.read import status_matrix

    _, conn = open_reader(project)
    try:
        matrix = status_matrix(conn)
    finally:
        conn.close()
    return [dict({"id": row.id, "label": row.label}, **row.info,
                 nmr_kinetic_fit=row.cells["nmr_kinetic_fit"].state,
                 fitted=row.cells["nmr_kinetic_fit"].state == "done") for row in matrix.nmr]


def counted_lines(groups: Sequence[Mapping[str, Any]], *, limit: int = 12) -> List[str]:
    """Two lines naming the counted and the uncounted reaction groups (``label (n/m)`` when partly counted)."""
    def listed(items: List[str]) -> str:
        if not items:
            return "none"
        shown = ", ".join(items[:limit])
        return shown + (" and %d more" % (len(items) - limit) if len(items) > limit else "")

    done = [str(g["label"]) for g in groups if g["counted"]]
    rest = [("%s (%s/%s)" % (g["label"], g["n_counted"], g["n_samples"]) if g["n_counted"] else str(g["label"]))
            for g in groups if not g["counted"] and g["mut_count"] != "n/a"]
    return ["counted: %s" % listed(done), "uncounted: %s" % listed(rest)]


__all__ = [
    "CreateRequest", "COUNTED_STATES", "prepare_samples", "prepare_nmr", "prepare_group", "run_create",
    "create_samples", "create_nmr", "create_group", "list_groups", "list_samples", "list_nmr_reactions",
    "counted_lines",
]
