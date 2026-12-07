"""``create_inputs``: write a project's inputs into ``.nerd/inputs.sqlite``.

One call takes any of: registry definitions (constructs, buffers, additives,
probes), sequencing runs, samples, reaction groups and NMR reactions. It

1. reads every row and checks every file (FASTQs, nt_info, NMR traces);
2. resolves construct, buffer, additive and probe references against the
   import's own definitions, the project's copies and the lab registry;
3. plans the write against the store as it is, and checks each reaction
   group's ``varies``;
4. stops there when anything is an error, or on a dry run, writing nothing;
5. adds the import's registry definitions to the lab registry;
6. takes the store's writer lease, plans again inside one ``BEGIN
   IMMEDIATE`` transaction (in case the store changed meanwhile) and writes
   everything, or nothing if any check now fails.

Local paths are stored relative to the experiment root (``experiment:...``, see
:mod:`nerd.inputs.paths`), so the experiment works from every labmate's copy
of the synced folder. The store gets a ``people`` row for the owner and for
everyone its rows name who resolves to a NetID.

Importing the same rows again is a no-op. A sample is the same sample when
its sequencing run and name match; one whose values changed is an issue,
never a silent overwrite, since results may already use it. The same holds
for sequencing runs (by run name), groups (by label) and NMR reactions (by
kinetic_data_dir). Adding samples to an existing group, or a sample to a
further group, is allowed; taking one out is not.

The report lists every issue with the rows it concerns and a suggested fix;
the CLI, the terminal wizard and the web UI present it, nothing here prints.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from nerd import ids
from nerd.fastq_sources import LOCAL
from nerd.inputs import groups as group_rules
from nerd.inputs import normalize
from nerd.inputs import paths
from nerd.inputs import registry as reg
from nerd.inputs.conditions import ADDITIVE_PREFIX, condition_key, to_molar
from nerd.inputs.issues import InputsReport, Issues, Where
from nerd.settings import registry as lab_registry
from nerd.settings.errors import SettingsError, SettingsFileUnavailable
from nerd.settings.lab import LabConfig, load_lab
from nerd.settings.user import load_user_config
from nerd.specs.base import suggest
from nerd.store import schema
from nerd.store.connect import open_store, read_meta, transaction
from nerd.store.errors import RoleError
from nerd.store.lease import WriterLease

#: Sections an import may hold, in the order they are read.
SECTIONS: Tuple[str, ...] = (
    "constructs", "buffers", "additives", "probes", "sequencing_runs", "samples",
    "reaction_groups", "nmr_reactions",
)
#: The project file that holds a project's inputs, relative to its root.
INPUTS_STORE = Path(".nerd") / "inputs.sqlite"

LabArg = Union[None, bool, str, Path, Any]


def inputs_store_path(project_root: Union[str, Path]) -> Path:
    return Path(project_root) / INPUTS_STORE


# ------------------------------------------------------------------ resolved records

@dataclass
class _SampleRow:
    """A sample ready to write (or already written), with resolved IDs."""

    source: normalize.Sample
    sequencing_run_id: str
    construct_id: str
    buffer_id: str
    probe_id: str
    #: additive ID -> (concentration, unit) as written
    additives: Dict[str, Tuple[float, str]]
    id: Optional[str] = None
    status: str = "new"
    groups: List[str] = field(default_factory=list)
    #: Set when planning reported an error for this row.
    rejected: bool = False

    def molar_additives(self) -> Dict[str, float]:
        return {aid: to_molar(value, unit) for aid, (value, unit) in self.additives.items()
                if to_molar(value, unit) != 0}

    def comparable(self) -> Dict[str, Any]:
        s = self.source
        return {
            "fq_source": s.fq_source, "fq_dir": s.fq_dir, "r1_file": s.r1_file, "r2_file": s.r2_file,
            "construct": self.construct_id, "buffer": self.buffer_id, "probe": self.probe_id,
            "temperature_c": condition_key(s.temperature_c),
            "probe_concentration_m": condition_key(s.probe_concentration_m),
            "reaction_time_s": condition_key(s.reaction_time_s), "treated": s.treated,
            "replicate": s.replicate, "rt_protocol": s.rt_protocol, "done_by": s.done_by,
            "additives": sorted((aid, condition_key(m)) for aid, m in self.molar_additives().items()),
        }

    def member(self) -> group_rules.Member:
        s = self.source
        return group_rules.Member(
            s.sample_name, s.where, self.construct_id, self.buffer_id, self.probe_id, s.rt_protocol,
            s.temperature_c, s.probe_concentration_m, s.reaction_time_s, s.treated, self.molar_additives())


@dataclass
class _NmrRow:
    source: normalize.NmrReaction
    probe_id: str
    buffer_id: str
    additives: Dict[str, Tuple[float, str]]
    id: Optional[str] = None
    status: str = "new"
    new_traces: List[normalize.TraceFile] = field(default_factory=list)

    def comparable(self) -> Dict[str, Any]:
        r = self.source
        return {
            "reaction_type": r.reaction_type, "temperature_c": condition_key(r.temperature_c),
            "replicate": r.replicate, "num_scans": r.num_scans,
            "time_per_read_min": condition_key(r.time_per_read_min),
            "total_kinetic_reads": r.total_kinetic_reads,
            "total_kinetic_time_s": condition_key(r.total_kinetic_time_s), "probe": self.probe_id,
            "probe_concentration_m": condition_key(r.probe_concentration_m),
            "probe_solvent": r.probe_solvent, "substrate": r.substrate,
            "substrate_concentration_m": condition_key(r.substrate_concentration_m),
            "buffer": self.buffer_id, "nmr_machine": r.nmr_machine,
            "mnova_analysis_dir": r.mnova_analysis_dir, "raw_fid_dir": r.raw_fid_dir,
            "additives": sorted((aid, condition_key(to_molar(v, u))) for aid, (v, u) in self.additives.items()
                                if to_molar(v, u) != 0),
        }


@dataclass
class _Person:
    id: str
    name: Optional[str]
    status: str = "new"

    @property
    def netid(self) -> str:
        return self.id[len("ppl_"):]


class _People:
    """Whom a ``done_by`` or ``added_by`` can name: the owner, the lab's
    person entries and the project's people rows, by NetID, ID or name
    (case-insensitive). A name two people share resolves to nobody."""

    def __init__(self, owner_id: str, owner_name: Optional[str], lab: Sequence[Mapping[str, Any]]):
        self.owner_id = owner_id
        self.names: Dict[str, Optional[str]] = {}
        self._index: Dict[str, Optional[str]] = {}
        # The lab's name for a person wins over the user config's.
        for person in lab:
            self.add(person["id"], person.get("name"))
        self.add(owner_id, owner_name)

    def add(self, person_id: str, name: Optional[str]) -> None:
        if name and not self.names.get(person_id):
            self.names[person_id] = name
        self.names.setdefault(person_id, None)
        for key in (person_id, person_id[len("ppl_"):], name):
            if not key:
                continue
            key = str(key).strip().lower()
            if self._index.get(key, person_id) != person_id:
                self._index[key] = None  # two people answer to it
            else:
                self._index.setdefault(key, person_id)

    def lookup(self, text: Optional[str]) -> Optional[str]:
        value = str(text or "").strip()
        if not value:
            return None
        if ids.is_id(value, "person"):
            return value
        return self._index.get(value.lower())


@dataclass
class _Plan:
    issues: Issues
    registry: Dict[Tuple[str, str], reg.Resolved] = field(default_factory=dict)
    runs: List[Tuple[str, normalize.SequencingRun, str]] = field(default_factory=list)
    #: run ID -> where the run stands in the lab registry: added_to_lab, copied, unchanged or experiment_only.
    run_registry: Dict[str, Tuple[normalize.SequencingRun, str]] = field(default_factory=dict)
    samples: List[_SampleRow] = field(default_factory=list)
    groups: List[Tuple[str, group_rules.GroupPlan, str, int]] = field(default_factory=list)
    memberships: List[Tuple[str, str]] = field(default_factory=list)
    memberships_existing: int = 0
    nmr: List[_NmrRow] = field(default_factory=list)
    people: List[_Person] = field(default_factory=list)


@dataclass
class _Read:
    """Everything read from the import, before the store is consulted."""

    definitions: List[reg.Entry]
    runs: List[normalize.SequencingRun]
    samples: List[normalize.Sample]
    groups: List[normalize.GroupDeclaration]
    nmr: List[normalize.NmrReaction]
    #: Reaction groups with a sample row that could not be read.
    rejected_groups: Set[str] = field(default_factory=set)


# ------------------------------------------------------------------ public API

def create_inputs(
    store: Union[str, Path],
    inputs: Mapping[str, Any],
    *,
    owner: str,
    project_uuid: str,
    lab: LabArg = None,
    project_root: Optional[Union[str, Path]] = None,
    origin: Optional[Union[str, Path]] = None,
    dry_run: bool = False,
    check_files: bool = True,
    executors: Optional[Mapping[str, Any]] = None,
) -> InputsReport:
    """Validate ``inputs`` and write them to the inputs store at ``store`` in one transaction.

    Args:
        store: The inputs store, ``<experiment>/.nerd/inputs.sqlite``; created
            on the first write.
        inputs: A mapping with any of :data:`SECTIONS`, each a list of
            mappings (see :mod:`nerd.inputs` for the keys).
            :func:`nerd.inputs.inputs_from_sheet` and
            :func:`nerd.inputs.read_create_config` build one.
        owner: The project owner's NetID (or ``ppl_`` ID); only the owner
            writes the inputs store.
        project_uuid: The experiment's ``exp_`` ID, recorded when the store is
            created and checked after.
        lab: The lab whose registry references resolve against: ``None``
            for the lab joined in the user config (none is fine), a lab
            folder, a :class:`~nerd.settings.lab.LabConfig`, or ``False``
            for no lab.
        project_root: The folder local paths are stored relative to;
            by default the folder that holds the store's ``.nerd/`` (or
            the store's own folder, for a store elsewhere).
        origin: The file relative paths in rows without a ``file`` key
            resolve against (the YAML the rows came from).
        dry_run: Check and plan only; write nothing, not even to the lab.
        check_files: Check that local FASTQs exist (trace files and
            nt_info are always read).
        executors: Executor settings; when given, remote FASTQs are listed
            over SSH, otherwise they are reported as unchecked.

    Returns:
        An :class:`~nerd.inputs.issues.InputsReport`. ``written`` is true
        only when the transaction committed; any error means nothing was written.

    Raises:
        RoleError: ``owner`` does not own the store.
        LeaseError: another computer is writing the store.
    """
    store = Path(store)
    origin_path = Path(origin) if origin is not None else None
    owner_id = schema.person_id(owner)
    root = _project_root(store, project_root)
    issues = Issues()
    report = InputsReport(store=str(store), dry_run=dry_run, project_root=str(root))

    read = _read(inputs, issues, origin_path)
    if check_files:
        normalize.check_fastqs(read.samples, issues, executors)
    # Files are checked at the paths this computer sees; the store keeps them
    # relative to the project root, which every labmate's copy resolves.
    _store_paths(read, root, issues)
    lab_config = _lab(lab, issues)
    report.lab = str(lab_config.root) if lab_config is not None else None
    lab_root = lab_config.root if lab_config is not None else None
    lab_list = reg.with_builtins(reg.lab_entries(lab_root, issues))
    lab_list = lab_list + reg.lab_runs(lab_root, issues)
    people = _People(owner_id, _owner_name(owner_id), reg.lab_people(lab_root, issues))
    # A definition of a built-in probe (dms, etoh) is nerd's own entry, so it
    # is not "kept in this project only".
    builtin = {(entry.kind, entry.id) for entry in lab_list if entry.source == "builtin"}
    local = [entry for entry in read.definitions if (entry.kind, entry.id) not in builtin]
    if lab_config is None and local:
        issues.warning("no_lab", "No lab is joined, so the %d registry entr%s defined here %s kept in "
                       "this experiment only." % (len(local), "y" if len(local) == 1 else "ies",
                                               "is" if len(local) == 1 else "are"),
                       hint="Run `nerd lab join PATH` and import again to add them to the lab registry.")

    conn = _open_read_only(store, owner_id)
    try:
        plan = _plan(conn, read, lab_list, lab_config is not None, people)
    finally:
        if conn is not None:
            conn.close()
    issues.extend(plan.issues.items)
    to_lab = [resolved for resolved in plan.registry.values() if resolved.status == "added_to_lab"]
    runs_to_lab = [(run_id, run) for run_id, (run, status) in plan.run_registry.items() if status == "added_to_lab"]
    # Nothing new (a re-import of the same rows) leaves the store, its lease
    # and the lab untouched, so Dropbox has nothing to sync.
    if issues.has_errors or dry_run or not (to_lab or runs_to_lab or _has_changes(plan)):
        _fill(report, plan, issues)
        return report

    for resolved in to_lab:
        try:
            lab_registry.add_entry(lab_config.root, reg.lab_entry(resolved.entry),
                                   added_by=owner_id[len("ppl_"):])
        except SettingsError as exc:
            issues.error("registry_conflict", str(exc), hint=exc.hint, kind=resolved.entry.kind,
                         name=resolved.entry.name, where=resolved.entry.where)
            _fill(report, plan, issues)
            return report
    for run_id, run in runs_to_lab:
        try:
            lab_registry.add_entry(lab_config.root, reg.run_lab_entry(run_id, vars(run)),
                                   added_by=owner_id[len("ppl_"):])
        except SettingsError as exc:
            issues.error("registry_conflict", str(exc), hint=exc.hint, kind="sequencing_run",
                         name=run.run_name, where=run.where)
            _fill(report, plan, issues)
            return report
    if not _has_changes(plan):
        # Entries the project already had, now added to a lab joined since.
        _fill(report, plan, issues)
        return report

    with WriterLease(store, user=owner_id[len("ppl_"):]):
        conn = open_store(store, "inputs", create=True, owner=owner_id, project_uuid=project_uuid)
        try:
            with transaction(conn):
                # Plan again inside the transaction: the store may have changed
                # since the read-only pass, and this plan is the one written.
                final = _plan(conn, read, lab_list, lab_config is not None, people)
                if final.issues.has_errors:
                    conn.rollback()
                    issues.extend(i for i in final.issues.items if i.is_error)
                    _fill(report, final, issues)
                    return report
                _write(conn, final, owner_id)
        finally:
            conn.close()
    report.written = True
    _fill(report, final, issues)
    return report


# ------------------------------------------------------------------ reading

def _read(inputs: Mapping[str, Any], issues: Issues, origin: Optional[Path]) -> _Read:
    if not isinstance(inputs, Mapping):
        raise TypeError("create_inputs takes a mapping of sections, not %s." % type(inputs).__name__)
    for key in inputs:
        if key == "derived_samples":
            issues.error("not_supported", "create_inputs does not import derived_samples.",
                         hint="Import them with nerd.inputs.import_derived_samples after the samples "
                              "(the 0.3 create task does both).", field=key)
        elif key not in SECTIONS:
            issues.error("unknown_key", "inputs have no section %r.%s" % (key, suggest(str(key), SECTIONS)),
                         hint="Sections: %s." % ", ".join(SECTIONS), field=str(key))
    rows: Dict[str, List[Any]] = {}
    for section in SECTIONS:
        value = inputs.get(section) or []
        if isinstance(value, Mapping):
            value = [value]
        if not isinstance(value, (list, tuple)):
            issues.error("bad_value", "%s must be a list of mappings." % section, field=section)
            value = []
        rows[section] = list(value)
    definitions: List[reg.Entry] = []
    for kind in reg.KINDS:
        section = reg.SECTIONS[kind]
        for index, raw in enumerate(rows[section], start=1):
            where = normalize.where_of(raw if isinstance(raw, Mapping) else {}, section, index, origin)
            if not isinstance(raw, Mapping):
                issues.error("bad_value", "a %s must be a mapping." % kind, where=where)
                continue
            entry = reg.read_definition(kind, raw, where, issues,
                                        lambda value, here: normalize.resolve_path(value, here, origin))
            if entry is not None:
                definitions.append(entry)
    rejected_groups: Set[str] = set()
    return _Read(
        definitions=definitions,
        runs=normalize.read_runs(rows["sequencing_runs"], issues, origin),
        samples=normalize.read_samples(rows["samples"], issues, origin, rejected_groups),
        groups=normalize.read_groups(rows["reaction_groups"], issues, origin),
        nmr=normalize.read_nmr_reactions(rows["nmr_reactions"], issues, origin),
        rejected_groups=rejected_groups,
    )


def _project_root(store: Path, project_root: Optional[Union[str, Path]]) -> Path:
    if project_root is not None:
        return Path(project_root).expanduser().resolve()
    folder = store.expanduser().resolve().parent
    return folder.parent if folder.name == INPUTS_STORE.parent.name else folder


def _store_paths(read: _Read, root: Path, issues: Issues) -> None:
    """Rewrite local paths into the form the store holds (``experiment:...``)."""

    def stored(path: str, where: Where, field_name: str) -> str:
        value = paths.to_stored(path, root)
        if value is not None:
            return value
        issues.warning(
            "path_not_portable", "%s is on another drive or volume than the experiment (%s), so it is "
            "stored as an absolute path, which a labmate's computer may not have." % (path, root),
            hint="Keep the data inside the experiment's synced folder (or beside it in the same tree), "
                 "and import again with the new path.",
            where=where, field=field_name, value=path, merge_key=("path", path))
        return path

    for sample in read.samples:
        if sample.fq_source == LOCAL:
            sample.fq_dir = stored(sample.fq_dir, sample.where, "fq_dir")
    for reaction in read.nmr:
        for key in ("kinetic_data_dir", "mnova_analysis_dir", "raw_fid_dir"):
            value = getattr(reaction, key)
            if value is not None:
                setattr(reaction, key, stored(value, reaction.where, key))
        for trace in reaction.trace_files:
            trace.path = stored(trace.path, reaction.where, "trace_files.%s" % trace.role)


def _owner_name(owner_id: str) -> Optional[str]:
    """The owner's name from the user config, when the config is the owner's."""
    try:
        config = load_user_config()
    except SettingsError:
        return None
    try:
        mine = bool(config.netid) and schema.person_id(config.netid) == owner_id
    except ids.IdError:
        return None
    return config.name if mine and config.name else None


def _lab(lab: LabArg, issues: Issues):
    """The lab to resolve against, or None (with a warning when a joined lab is missing)."""
    if lab is False:
        return None
    if isinstance(lab, LabConfig):
        return lab
    if lab is not None:
        return load_lab(Path(lab))
    config = load_user_config()
    if config.lab_path is None:
        return None
    try:
        return load_lab(config.lab_path)
    except SettingsFileUnavailable as exc:
        issues.warning("lab_unavailable", "The joined lab is not available, so only this experiment's "
                       "registry copies are used: %s" % exc, hint=exc.hint)
        return None


def _open_read_only(store: Path, owner_id: str) -> Optional[sqlite3.Connection]:
    if not store.is_file() or store.stat().st_size == 0:
        return None
    conn = open_store(store, "inputs", read_only=True)
    recorded = read_meta(conn).get("owner")
    if recorded != owner_id:
        conn.close()
        raise RoleError("%s belongs to %s, so %s cannot write it; only the experiment owner imports inputs."
                        % (store, recorded, owner_id))
    return conn


# ------------------------------------------------------------------ planning

def _plan(conn: Optional[sqlite3.Connection], read: _Read, lab_list: Sequence[reg.Entry],
          lab_joined: bool, people: _People) -> _Plan:
    issues = Issues()
    plan = _Plan(issues)
    lab_runs = [entry for entry in lab_list if entry.kind == "sequencing_run"]
    lab_list = [entry for entry in lab_list if entry.kind != "sequencing_run"]
    view = reg.RegistryView(definitions=read.definitions, store=reg.store_entries(conn), lab=lab_list,
                            lab_joined=lab_joined, issues=issues)
    used: List[Tuple[str, str]] = []

    def resolve(kind: str, ref: str, where: Where, field_name: str) -> Optional[str]:
        found = view.resolve(kind, ref, where, field_name)
        if found is not None:
            used.append((kind, found))
        return found

    def additives(amounts, where: Where) -> Optional[Dict[str, Tuple[float, str]]]:
        result: Dict[str, Tuple[float, str]] = {}
        ok = True
        for amount in amounts:
            additive_id = resolve("additive", amount.ref, where, "additives")
            if additive_id is None:
                ok = False
                continue
            unit = amount.amount.unit
            if unit is None:
                entry = view.get("additive", additive_id)
                unit = entry.content.get("default_unit") if entry is not None else None
                if unit is None:
                    issues.error("bad_value", "additive %s: %s has no unit, and %s has no default unit." % (
                        amount.ref, amount.amount.text(), additive_id), where=where, field="additives",
                        hint="Write the unit, e.g. %s:%smM." % (amount.ref, amount.amount.text()))
                    ok = False
                    continue
            if additive_id in result:
                issues.error("bad_value", "additive %s is listed twice (as two names)." % additive_id,
                             where=where, field="additives")
                ok = False
                continue
            result[additive_id] = (amount.amount.value, unit)
        return result if ok else None

    def varies(value: Optional[str], where: Where) -> Tuple[bool, Optional[str]]:
        if value is None or not value.startswith(ADDITIVE_PREFIX):
            return True, value
        additive_id = resolve("additive", value[len(ADDITIVE_PREFIX):], where, "varies")
        return additive_id is not None, None if additive_id is None else ADDITIVE_PREFIX + additive_id

    # --- references
    sample_rows: List[Optional[_SampleRow]] = []
    for sample in read.samples:
        found = [resolve(kind, getattr(sample, kind), sample.where, kind)
                 for kind in ("construct", "buffer", "probe")]
        amounts = additives(sample.additives, sample.where)
        if None in found or amounts is None:
            sample_rows.append(None)
            continue
        sample_rows.append(_SampleRow(sample, "", found[0], found[1], found[2], amounts,
                                      groups=list(sample.groups)))
    nmr_rows: List[_NmrRow] = []
    for reaction in read.nmr:
        probe_id = resolve("probe", reaction.probe, reaction.where, "probe")
        buffer_id = resolve("buffer", reaction.buffer, reaction.where, "buffer")
        amounts = additives(reaction.additives, reaction.where)
        if probe_id is not None and buffer_id is not None and amounts is not None:
            nmr_rows.append(_NmrRow(reaction, probe_id, buffer_id, amounts))
    declared: Dict[str, List[Tuple[str, Where]]] = {}
    unresolved_labels: Set[str] = set(read.rejected_groups)
    for decl in read.groups:
        ok, value = varies(decl.varies, decl.where)
        if not ok:
            unresolved_labels.add(decl.label)
        elif value is not None:
            declared.setdefault(decl.label, []).append((value, decl.where))
    for sample in read.samples:
        if sample.varies is None:
            continue
        ok, value = varies(sample.varies, sample.where)
        for label in sample.groups:
            if not ok:
                unresolved_labels.add(label)
            else:
                declared.setdefault(label, []).append((value, sample.where))
        if not sample.groups:
            issues.warning("varies_unused", "sample %s gives varies but no reaction_group, so the varies "
                           "is not used." % sample.sample_name, where=sample.where, field="varies")

    plan.registry = view.settle(used)
    # ID -> name, so messages say 4U_wt rather than con_f01ceb25def5e905.
    names = {entry_id: (view.get(kind, entry_id).name if view.get(kind, entry_id) else entry_id)
             for kind, entry_id in used}

    run_ids = _plan_runs(conn, read.runs, plan, lab_runs, lab_joined,
                         [sample.sequencing_run for sample in read.samples if sample.sequencing_run])
    _plan_samples(conn, [row for row in sample_rows if row is not None], read.runs, run_ids, plan, names)
    # A group with a sample that has an error of its own is checked once
    # that error is fixed; checking it now would only report the same row again.
    unresolved_labels.update(label for sample, row in zip(read.samples, sample_rows)
                             if row is None or row.rejected for label in sample.groups)
    named = _plan_group_samples(conn, read.groups, plan, unresolved_labels)
    _plan_groups(conn, plan, read.groups, declared, unresolved_labels, names, named)
    _plan_nmr(conn, nmr_rows, plan, names)
    _plan_people(conn, plan, people)
    return plan


def _plan_people(conn, plan: _Plan, people: _People) -> None:
    """A people row for the owner and for every added_by and done_by that resolves to a NetID."""
    stored: Dict[str, Optional[str]] = {}
    if conn is not None:
        stored = {row["id"]: row["name"] for row in conn.execute("SELECT id, name FROM people")}
    for person, name in stored.items():
        people.add(person, name)
    wanted: List[str] = [people.owner_id]
    for resolved in plan.registry.values():
        person = reg.added_by_id(resolved.entry, people.owner_id)
        if person is not None:
            wanted.append(person)
    for row in plan.samples:
        person = people.lookup(row.source.done_by)
        if person is not None:
            wanted.append(person)
    for person in dict.fromkeys(wanted):
        if person in stored:
            # Never changed once written, like every other row of the store.
            plan.people.append(_Person(person, stored[person], "unchanged"))
        else:
            plan.people.append(_Person(person, people.names.get(person), "new"))


def _plan_runs(conn, runs: Sequence[normalize.SequencingRun], plan: _Plan,
               lab_runs: Sequence[reg.Entry] = (), lab_joined: bool = False,
               refs: Sequence[str] = ()) -> Dict[str, str]:
    """run_name (and ID) -> sequencing run ID, for every run the import, the store or the lab has.

    Sequencing runs are lab registry entries, like constructs and buffers: a
    run's ID is a slug of its run_name, so the same run has the same ID in
    every experiment. A run the import defines is checked against the
    experiment and the lab (the same run_name with another date, sequencer
    or run_manager is an error) and added to the lab; a run the samples name
    that only the lab has is copied into the experiment. Runs written by
    0.3.6 and older keep their UUIDv7 IDs and are matched by run_name.
    """
    issues = plan.issues
    stored: Dict[str, List[sqlite3.Row]] = {}
    stored_ids: Dict[str, str] = {}
    if conn is not None:
        for row in conn.execute("SELECT * FROM sequencing_runs"):
            stored.setdefault(row["run_name"], []).append(row)
            stored_ids[row["id"]] = row["run_name"]
    lab_by_name = {entry.content["run_name"]: entry for entry in lab_runs}
    lab_by_id = {entry.id: entry for entry in lab_runs}
    lookup: Dict[str, str] = {}
    for name, rows in stored.items():
        lookup[name] = rows[0]["id"] if len(rows) == 1 else ""
        for row in rows:
            lookup[row["id"]] = row["id"]

    def lab_fields(entry: reg.Entry) -> Tuple[str, str, str]:
        return (entry.content["date"], entry.content["sequencer"], entry.content["run_manager"])

    def lab_conflict(run: normalize.SequencingRun, entry: reg.Entry) -> None:
        issues.error("registry_conflict", "sequencing run %s is in the lab registry with date %s, sequencer %s, "
                     "run_manager %s; this import says %s, %s, %s." % (run.run_name, *lab_fields(entry), *run.fields()),
                     hint="A registry entry is never changed in place; correct the row to match the lab's (%s)."
                          % (entry.path or entry.id),
                     where=run.where, kind="sequencing_run", name=run.run_name)

    def new_id(run: normalize.SequencingRun) -> Optional[str]:
        """The ID a new run gets, or None (with an error) when another run already has it."""
        try:
            run_id = ids.run_id(run.run_name)
        except ids.IdError as exc:
            issues.error("bad_value", "sequencing run %r: %s" % (run.run_name, exc), where=run.where,
                         kind="sequencing_run", name=run.run_name)
            return None
        other = stored_ids.get(run_id) or (lab_by_id[run_id].content["run_name"] if run_id in lab_by_id else None)
        if other is not None and other != run.run_name:
            issues.error("sequencing_run_id_taken", "sequencing run %s would get ID %s, which run %s already has."
                         % (run.run_name, run_id, other), hint="Name the run as the other is named, or rename it.",
                         where=run.where, kind="sequencing_run", name=run.run_name)
            return None
        return run_id

    seen: Dict[str, normalize.SequencingRun] = {}
    new_ids: Dict[str, str] = {}
    for run in runs:
        first = seen.get(run.run_name)
        if first is not None:
            if first.fields() != run.fields():
                issues.error("duplicate_sequencing_run", "sequencing run %s is given twice with different "
                             "date, sequencer or run_manager." % run.run_name, where=run.where,
                             rows=[first.where.row] if first.where.row else [], kind="sequencing_run",
                             name=run.run_name)
            continue
        seen[run.run_name] = run
        labbed = lab_by_name.get(run.run_name)
        existing = stored.get(run.run_name)
        same = [row for row in existing or [] if (row["date"], row["sequencer"], row["run_manager"]) == run.fields()]
        if existing and not same:
            row = existing[0]
            issues.error("sequencing_run_changed", "sequencing run %s is in the experiment with date %s, "
                         "sequencer %s, run_manager %s; this import says %s, %s, %s." % (
                             run.run_name, row["date"], row["sequencer"], row["run_manager"], *run.fields()),
                         hint="nerd never changes a sequencing run samples use; correct the row to match.",
                         where=run.where, kind="sequencing_run", name=run.run_name)
            continue
        if labbed is not None and lab_fields(labbed) != run.fields():
            lab_conflict(run, labbed)
            continue
        if existing:
            run_id = same[0]["id"]
            plan.runs.append((run_id, run, "unchanged"))
            lookup[run.run_name] = run_id
            if labbed is not None:
                plan.run_registry[run_id] = (run, "unchanged")
            elif lab_joined:
                # In the experiment since before the lab had it: the lab gets it under its own ID.
                lab_id = new_id(run)
                if lab_id is not None:
                    plan.run_registry[lab_id] = (run, "added_to_lab")
            continue
        run_id = labbed.id if labbed is not None else new_id(run)
        if run_id is None:
            continue
        if run_id in new_ids and new_ids[run_id] != run.run_name:
            issues.error("sequencing_run_id_taken", "sequencing runs %s and %s would both get ID %s."
                         % (new_ids[run_id], run.run_name, run_id), hint="Rename one of them.",
                         where=run.where, kind="sequencing_run", name=run.run_name)
            continue
        new_ids[run_id] = run.run_name
        plan.runs.append((run_id, run, "new"))
        lookup[run.run_name] = run_id
        plan.run_registry[run_id] = (run, "copied" if labbed is not None
                                     else "added_to_lab" if lab_joined else "experiment_only")
    # Runs the samples name that only the lab has: copied into the experiment.
    for ref in dict.fromkeys(refs):
        if lookup.get(ref) is not None or ref in seen:
            continue
        labbed = lab_by_name.get(ref) or lab_by_id.get(ref)
        if labbed is None:
            continue
        run_name = labbed.content["run_name"]
        existing_id = lookup.get(run_name)
        if existing_id:
            lookup[ref] = existing_id
            continue
        run = normalize.SequencingRun(Where("sequencing_runs", None, labbed.path), run_name, *lab_fields(labbed))
        if labbed.id in stored_ids:
            issues.error("sequencing_run_id_taken", "sequencing run %s is in the lab as %s, which run %s already "
                         "has in this experiment." % (run_name, labbed.id, stored_ids[labbed.id]),
                         hint="Name the run as the experiment's is named.", kind="sequencing_run", name=run_name)
            continue
        plan.runs.append((labbed.id, run, "new"))
        plan.run_registry[labbed.id] = (run, "copied")
        lookup[run_name] = lookup[labbed.id] = lookup[ref] = labbed.id
        seen[run_name] = run
    return lookup


def _sample_query(conn, where_sql: str, params: Sequence[Any]) -> Dict[str, Dict[str, Any]]:
    """Stored samples (with additives and group labels) by ID."""
    found: Dict[str, Dict[str, Any]] = {}
    for row in conn.execute("SELECT * FROM samples WHERE %s" % where_sql, params):
        found[row["id"]] = dict(row, additives={}, groups=[])
    if not found:
        return found
    marks = ",".join("?" * len(found))
    for row in conn.execute("SELECT sample_id, additive_id, concentration, unit FROM sample_additives "
                            "WHERE sample_id IN (%s)" % marks, list(found)):
        found[row["sample_id"]]["additives"][row["additive_id"]] = (row["concentration"], row["unit"])
    for row in conn.execute("SELECT m.sample_id, g.label FROM reaction_group_members m "
                            "JOIN reaction_groups g ON g.id = m.group_id WHERE m.sample_id IN (%s)" % marks,
                            list(found)):
        found[row["sample_id"]]["groups"].append(row["label"])
    return found


def _stored_sample_row(stored: Mapping[str, Any]) -> _SampleRow:
    source = normalize.Sample(
        where=None, sample_name=stored["sample_name"], sequencing_run=stored["sequencing_run_id"],
        fq_source=stored["fq_source"], fq_dir=stored["fq_dir"], r1_file=stored["r1_file"],
        r2_file=stored["r2_file"], construct=stored["construct_id"], buffer=stored["buffer_id"],
        probe=stored["probe_id"], additives=[], temperature_c=stored["temperature_c"],
        probe_concentration_m=stored["probe_concentration_m"], reaction_time_s=stored["reaction_time_s"],
        treated=stored["treated"], replicate=stored["replicate"], rt_protocol=stored["rt_protocol"],
        done_by=stored["done_by"], groups=list(stored["groups"]))
    return _SampleRow(source, stored["sequencing_run_id"], stored["construct_id"], stored["buffer_id"],
                      stored["probe_id"], dict(stored["additives"]), id=stored["id"], status="stored",
                      groups=list(stored["groups"]))


def _differing(left: Mapping[str, Any], right: Mapping[str, Any], names: Mapping[str, str]) -> List[str]:
    def show(value: Any) -> str:
        if isinstance(value, list):
            return "[%s]" % ", ".join("%s %s" % (names.get(a, a), m) for a, m in value) if value else "none"
        return str(names.get(value, value)) if isinstance(value, str) else repr(value)
    return ["%s %s vs %s" % (key, show(left[key]), show(right[key])) for key in left if left[key] != right[key]]


def _plan_samples(conn, rows: Sequence[_SampleRow], runs: Sequence[normalize.SequencingRun],
                  run_ids: Mapping[str, str], plan: _Plan, names: Mapping[str, str]) -> None:
    issues = plan.issues
    defined_runs = list(dict.fromkeys(run.run_name for run in runs))
    keyed: Dict[Tuple[str, str], _SampleRow] = {}
    for row in rows:
        sample = row.source
        ref = sample.sequencing_run
        if ref is None:
            if len(defined_runs) != 1:
                issues.error("missing_sequencing_run", "samples without a sequencing_run need exactly one "
                             "sequencing run in the import; it has %d." % len(defined_runs),
                             hint="Fill the sequencing_run_name column.", where=sample.where,
                             field="sequencing_run", merge_key=("no_run",))
                row.rejected = True
                continue
            ref = defined_runs[0]
        run_id = run_ids.get(ref)
        if not run_id:
            message = ("sequencing run %r is in the experiment more than once; refer to it by ID." % ref
                       if run_id == "" else "sequencing run %r is not in this import, the experiment or the lab "
                       "registry." % ref)
            issues.error("unknown_sequencing_run", message, where=sample.where, field="sequencing_run",
                         kind="sequencing_run", name=ref,
                         hint="Define it under sequencing_runs (run_name, date, sequencer, run_manager), "
                              "or add it to the lab with `nerd lab add seqrun`.",
                         fix={"action": "add_sequencing_run", "run_name": ref}, merge_key=("run", ref))
            row.rejected = True
            continue
        row.sequencing_run_id = run_id
        key = (run_id, sample.sample_name)
        first = keyed.get(key)
        if first is None:
            keyed[key] = row
            continue
        # Old sheets list a control shared by two groups on two rows; that is
        # one sample in both groups, as long as the rows agree.
        diffs = _differing(first.comparable(), row.comparable(), names)
        if diffs:
            row.rejected = first.rejected = True
            issues.error("duplicate_sample", "sample %s of sequencing run %s is given twice with "
                         "different values: %s." % (sample.sample_name, ref, "; ".join(diffs)),
                         hint="Give the rows different sample names, or make them agree.", where=sample.where,
                         rows=[first.source.where.row] if first.source.where.row else [], field="sample_name",
                         kind="sample", name=sample.sample_name)
            continue
        for label in row.groups:
            if label not in first.groups:
                first.groups.append(label)
    stored: Dict[Tuple[str, str], Dict[str, Any]] = {}
    run_list = sorted({key[0] for key in keyed})
    if conn is not None and run_list:
        found = _sample_query(conn, "sequencing_run_id IN (%s)" % ",".join("?" * len(run_list)), run_list)
        stored = {(item["sequencing_run_id"], item["sample_name"]): item for item in found.values()}
    for key, row in keyed.items():
        existing = stored.get(key)
        if existing is None:
            row.id = ids.new_id("sample")
            row.status = "new"
            plan.samples.append(row)
            continue
        old = _stored_sample_row(existing)
        diffs = _differing(old.comparable(), row.comparable(), names)
        if diffs:
            row.rejected = True
            issues.error("sample_changed", "sample %s is in the experiment with other values: %s (experiment vs "
                         "here)." % (row.source.sample_name, "; ".join(diffs)),
                         hint="nerd never changes an imported sample, since results may use it; correct "
                              "the row to match, or import it under a new sample name.",
                         where=row.source.where, field="sample_name", kind="sample", name=row.source.sample_name)
            continue
        dropped = [label for label in old.groups if row.groups and label not in row.groups]
        if dropped:
            row.rejected = True
            issues.error("sample_changed", "sample %s is in reaction group %s in the experiment, which this "
                         "import leaves out." % (row.source.sample_name, ", ".join(dropped)),
                         hint="nerd adds a sample to further groups but never takes it out of one; list "
                              "every group it is in, separated by ';'.",
                         where=row.source.where, field="reaction_group", kind="sample",
                         name=row.source.sample_name)
            continue
        row.id = existing["id"]
        row.status = "unchanged"
        added = [label for label in row.groups if label not in old.groups]
        row.groups = old.groups + added
        plan.samples.append(row)


def _plan_group_samples(conn, declarations: Sequence[normalize.GroupDeclaration], plan: _Plan,
                        unresolved: Set[str]) -> Dict[str, Dict[str, _SampleRow]]:
    """The members groups name in ``samples:``, beyond the rows that name the group.

    A name or ``smp_`` ID is first looked up among this import's sample rows
    (which then join the group like a row naming it in ``reaction_group``),
    then among the samples already in the project, which join the group and
    stay in the groups they are in: label -> {sample ID: row}. A name that
    matches no sample, or several, is an error and the group is not checked
    further.
    """
    issues = plan.issues
    wanted = [(decl, ref) for decl in declarations for ref in decl.samples]
    named: Dict[str, Dict[str, _SampleRow]] = {}
    if not wanted:
        return named
    by_name: Dict[str, List[_SampleRow]] = {}
    by_id: Dict[str, _SampleRow] = {}
    for row in plan.samples:
        by_name.setdefault(row.source.sample_name, []).append(row)
        if row.status != "new":
            by_id[row.id] = row
    refs = sorted({ref for _, ref in wanted})
    sample_ids = [ref for ref in refs if ids.is_id(ref, "sample")]
    sample_names = [ref for ref in refs if not ids.is_id(ref, "sample")]
    stored: Dict[str, Dict[str, Any]] = {}
    if conn is not None:
        clauses, params = [], []
        if sample_ids:
            clauses.append("id IN (%s)" % ",".join("?" * len(sample_ids)))
            params += sample_ids
        if sample_names:
            clauses.append("sample_name IN (%s)" % ",".join("?" * len(sample_names)))
            params += sample_names
        stored = _sample_query(conn, " OR ".join(clauses), params)
    stored_by_name: Dict[str, List[Dict[str, Any]]] = {}
    for item in stored.values():
        stored_by_name.setdefault(item["sample_name"], []).append(item)
    for decl, ref in wanted:
        label = decl.label

        def error(code: str, message: str, hint: str) -> None:
            issues.error(code, "reaction group %s: %s" % (label, message), hint=hint, where=decl.where,
                         field="samples", value=ref, kind="reaction_group", name=label)
            unresolved.add(label)

        if ids.is_id(ref, "sample"):
            found = [by_id[ref]] if ref in by_id else []
            in_import = bool(found)
            if not found and ref in stored:
                found = [_stored_sample_row(stored[ref])]
        else:
            found = list(by_name.get(ref, []))
            in_import = bool(found)
            if not found:
                found = [_stored_sample_row(item) for item in stored_by_name.get(ref, [])]
        if not found:
            error("unknown_sample", "sample %r is not in this import or the experiment." % ref,
                  "Name an imported sample by its sample_name or smp_ ID; `nerd query \"SELECT sample_id, "
                  "sample_name, reaction_groups FROM v_samples\"` lists them.")
            continue
        if len(found) > 1:
            error("ambiguous_sample", "%d samples are named %s (sequencing runs %s), so nerd cannot tell "
                  "which is meant." % (len(found), ref, ", ".join(sorted({r.sequencing_run_id for r in found}))),
                  "Name the sample by its smp_ ID instead.")
            continue
        row = found[0]
        if in_import:
            if label not in row.groups:
                row.groups.append(label)
        else:
            named.setdefault(label, {})[row.id] = row
    return named


def _plan_groups(conn, plan: _Plan, declarations: Sequence[normalize.GroupDeclaration],
                 declared: Mapping[str, List[Tuple[str, Where]]], unresolved: Set[str],
                 names: Mapping[str, str], named: Optional[Mapping[str, Mapping[str, _SampleRow]]] = None) -> None:
    issues = plan.issues
    labels: List[str] = []
    for decl in declarations:
        if decl.label not in labels:
            labels.append(decl.label)
    for row in plan.samples:
        for label in row.groups:
            if label not in labels:
                labels.append(label)
    stored_groups: Dict[str, sqlite3.Row] = {}
    stored_members: Dict[str, Dict[str, _SampleRow]] = {}
    stored_links: Set[Tuple[str, str]] = set()
    if conn is not None and labels:
        marks = ",".join("?" * len(labels))
        for row in conn.execute("SELECT * FROM reaction_groups WHERE label IN (%s)" % marks, labels):
            stored_groups[row["label"]] = row
        if stored_groups:
            group_ids = [row["id"] for row in stored_groups.values()]
            gmarks = ",".join("?" * len(group_ids))
            links = conn.execute("SELECT group_id, sample_id FROM reaction_group_members WHERE group_id IN (%s)"
                                 % gmarks, group_ids).fetchall()
            stored_links = {(link["group_id"], link["sample_id"]) for link in links}
            sample_ids = sorted({link["sample_id"] for link in links})
            found = _sample_query(conn, "id IN (%s)" % ",".join("?" * len(sample_ids)), sample_ids) \
                if sample_ids else {}
            by_group = {row["id"]: row["label"] for row in stored_groups.values()}
            for link in links:
                stored_members.setdefault(by_group[link["group_id"]], {})[link["sample_id"]] = \
                    _stored_sample_row(found[link["sample_id"]])
    for label in labels:
        if label in unresolved:
            continue
        members: Dict[str, _SampleRow] = dict(stored_members.get(label, {}))
        for row in plan.samples:
            if label in row.groups:
                members[row.id] = row
        for sample_id, row in (named or {}).get(label, {}).items():
            members.setdefault(sample_id, row)
        values = declared.get(label, [])
        distinct = list(dict.fromkeys(value for value, _ in values))
        if len(distinct) > 1:
            first_where = values[0][1]
            issues.error("varies_conflict", "reaction group %s: its rows give different varies (%s)." % (
                label, ", ".join(distinct)), hint="Give one varies for the whole group.", where=first_where,
                rows=[w.row for _, w in values[1:] if w.row is not None], field="varies",
                kind="reaction_group", name=label)
            continue
        if not members:
            where = next((d.where for d in declarations if d.label == label), None)
            issues.error("group_empty", "reaction group %s has no samples." % label, where=where,
                         hint="List the group in the samples' reaction_group column.",
                         kind="reaction_group", name=label)
            continue
        existing = stored_groups.get(label)
        result = group_rules.settle(
            label, [m.member() for m in members.values()], declared=distinct[0] if distinct else None,
            stored_varies=existing["varies"] if existing is not None else None, issues=issues,
            display=dict(names))
        if result is None:
            continue
        if existing is not None:
            changed = [key for key, value in result.fixed.items() if not _same_value(existing[key], value)]
            if changed:
                issues.error("group_changed", "reaction group %s: its shared %s would change." % (
                    label, ", ".join(changed)), hint="Give the new samples their own group.",
                    kind="reaction_group", name=label)
                continue
            group_id, status = existing["id"], "unchanged"
        else:
            group_id, status = ids.new_id("reaction_group"), "new"
        plan.groups.append((group_id, result, status, len(members)))
        for sample_id in members:
            if (group_id, sample_id) in stored_links:
                plan.memberships_existing += 1
            else:
                plan.memberships.append((group_id, sample_id))


def _same_value(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return condition_key(float(left)) == condition_key(float(right))
    return left == right


def _plan_nmr(conn, rows: Sequence[_NmrRow], plan: _Plan, names: Mapping[str, str]) -> None:
    issues = plan.issues
    keyed: Dict[str, _NmrRow] = {}
    for row in rows:
        key = row.source.kinetic_data_dir
        first = keyed.get(key)
        if first is None:
            keyed[key] = row
            continue
        diffs = _differing(first.comparable(), row.comparable(), names)
        traces = {t.role: (t.path, t.species) for t in first.source.trace_files} != \
            {t.role: (t.path, t.species) for t in row.source.trace_files}
        if diffs or traces:
            issues.error("duplicate_nmr_reaction", "NMR reaction %s is given twice with different values." % key,
                         where=row.source.where, rows=[first.source.where.row] if first.source.where.row else [],
                         field="kinetic_data_dir", kind="nmr_reaction", name=key)
    stored: Dict[str, Dict[str, Any]] = {}
    if conn is not None and keyed:
        marks = ",".join("?" * len(keyed))
        for row in conn.execute("SELECT * FROM nmr_reactions WHERE kinetic_data_dir IN (%s)" % marks, list(keyed)):
            stored[row["kinetic_data_dir"]] = dict(row, additives={}, traces={})
        by_id = {item["id"]: item for item in stored.values()}
        if by_id:
            imarks = ",".join("?" * len(by_id))
            for row in conn.execute("SELECT * FROM nmr_reaction_additives WHERE nmr_reaction_id IN (%s)" % imarks,
                                    list(by_id)):
                by_id[row["nmr_reaction_id"]]["additives"][row["additive_id"]] = (row["concentration"], row["unit"])
            for row in conn.execute("SELECT * FROM nmr_trace_files WHERE nmr_reaction_id IN (%s)" % imarks,
                                    list(by_id)):
                by_id[row["nmr_reaction_id"]]["traces"][row["role"]] = row
    for key, row in keyed.items():
        existing = stored.get(key)
        if existing is None:
            row.id = ids.new_id("nmr_reaction")
            row.new_traces = list(row.source.trace_files)
            plan.nmr.append(row)
            continue
        old = _NmrRow(
            normalize.NmrReaction(
                where=row.source.where, reaction_type=existing["reaction_type"],
                temperature_c=existing["temperature_c"], replicate=existing["replicate"],
                num_scans=existing["num_scans"], time_per_read_min=existing["time_per_read_min"],
                total_kinetic_reads=existing["total_kinetic_reads"],
                total_kinetic_time_s=existing["total_kinetic_time_s"], probe=existing["probe_id"],
                probe_concentration_m=existing["probe_concentration_m"],
                probe_solvent=existing["probe_solvent"], substrate=existing["substrate"],
                substrate_concentration_m=existing["substrate_concentration_m"], buffer=existing["buffer_id"],
                nmr_machine=existing["nmr_machine"], kinetic_data_dir=existing["kinetic_data_dir"],
                mnova_analysis_dir=existing["mnova_analysis_dir"], raw_fid_dir=existing["raw_fid_dir"],
                additives=[], trace_files=[]),
            existing["probe_id"], existing["buffer_id"], dict(existing["additives"]))
        diffs = _differing(old.comparable(), row.comparable(), names)
        for trace in row.source.trace_files:
            stored_trace = existing["traces"].get(trace.role)
            if stored_trace is None:
                row.new_traces.append(trace)
                continue
            if stored_trace["path"] != trace.path or (stored_trace["species"] or None) != trace.species:
                diffs.append("trace %s %s (%s) vs %s (%s)" % (trace.role, stored_trace["path"],
                                                              stored_trace["species"], trace.path, trace.species))
            elif stored_trace["checksum"] and stored_trace["checksum"] != trace.checksum:
                issues.warning("trace_changed", "NMR trace %s of %s changed since it was imported; the "
                               "experiment keeps the checksum it recorded then." % (trace.role, key),
                               hint="Fits read the file as it is now; import the new data as a new reaction "
                                    "if it is a new measurement.",
                               where=row.source.where, field="trace_files.%s" % trace.role)
        if diffs:
            issues.error("nmr_reaction_changed", "NMR reaction %s is in the experiment with other values: %s "
                         "(experiment vs here)." % (key, "; ".join(diffs)),
                         hint="nerd never changes an imported reaction; correct the entry to match.",
                         where=row.source.where, field="kinetic_data_dir", kind="nmr_reaction", name=key)
            continue
        row.id = existing["id"]
        row.status = "unchanged"
        plan.nmr.append(row)


# ------------------------------------------------------------------ writing

def _has_changes(plan: _Plan) -> bool:
    return bool(
        any(not resolved.in_store for resolved in plan.registry.values())
        or any(status == "new" for _, _, status in plan.runs)
        or any(row.status == "new" for row in plan.samples)
        or any(status == "new" for _, _, status, _ in plan.groups)
        or plan.memberships
        or any(row.status == "new" or row.new_traces for row in plan.nmr)
        or any(person.status == "new" for person in plan.people))


def _write(conn: sqlite3.Connection, plan: _Plan, owner_id: str) -> None:
    conn.executemany("INSERT INTO people (id, netid, name) VALUES (?, ?, ?)",
                     [(p.id, p.netid, p.name) for p in plan.people if p.status == "new"])
    for resolved in plan.registry.values():
        if not resolved.in_store:
            reg.write_copy(conn, resolved.entry, owner_id)
    conn.executemany(
        "INSERT INTO sequencing_runs (id, run_name, date, sequencer, run_manager) VALUES (?, ?, ?, ?, ?)",
        [(run_id, run.run_name, run.date, run.sequencer, run.run_manager)
         for run_id, run, status in plan.runs if status == "new"])
    new_samples = [row for row in plan.samples if row.status == "new"]
    conn.executemany(
        "INSERT INTO samples (id, sample_name, sequencing_run_id, fq_source, fq_dir, r1_file, r2_file, "
        "construct_id, buffer_id, probe_id, temperature_c, probe_concentration_m, reaction_time_s, treated, "
        "replicate, rt_protocol, done_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(row.id, s.sample_name, row.sequencing_run_id, s.fq_source, s.fq_dir, s.r1_file, s.r2_file,
          row.construct_id, row.buffer_id, row.probe_id, s.temperature_c, s.probe_concentration_m,
          s.reaction_time_s, s.treated, s.replicate, s.rt_protocol, s.done_by)
         for row, s in ((row, row.source) for row in new_samples)])
    conn.executemany(
        "INSERT INTO sample_additives (sample_id, additive_id, concentration, unit) VALUES (?, ?, ?, ?)",
        [(row.id, additive_id, value, unit) for row in new_samples
         for additive_id, (value, unit) in sorted(row.additives.items())])
    conn.executemany(
        "INSERT INTO reaction_groups (id, label, varies, construct_id, buffer_id, probe_id, temperature_c, "
        "probe_concentration_m, reaction_time_s, rt_protocol) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(group_id, result.label, result.varies, result.fixed["construct_id"], result.fixed["buffer_id"],
          result.fixed["probe_id"], result.fixed["temperature_c"], result.fixed["probe_concentration_m"],
          result.fixed["reaction_time_s"], result.fixed["rt_protocol"])
         for group_id, result, status, _ in plan.groups if status == "new"])
    conn.executemany("INSERT INTO reaction_group_members (group_id, sample_id) VALUES (?, ?)", plan.memberships)
    new_nmr = [row for row in plan.nmr if row.status == "new"]
    conn.executemany(
        "INSERT INTO nmr_reactions (id, reaction_type, temperature_c, replicate, num_scans, time_per_read_min, "
        "total_kinetic_reads, total_kinetic_time_s, probe_id, probe_concentration_m, probe_solvent, substrate, "
        "substrate_concentration_m, buffer_id, nmr_machine, kinetic_data_dir, mnova_analysis_dir, raw_fid_dir) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(row.id, r.reaction_type, r.temperature_c, r.replicate, r.num_scans, r.time_per_read_min,
          r.total_kinetic_reads, r.total_kinetic_time_s, row.probe_id, r.probe_concentration_m, r.probe_solvent,
          r.substrate, r.substrate_concentration_m, row.buffer_id, r.nmr_machine, r.kinetic_data_dir,
          r.mnova_analysis_dir, r.raw_fid_dir) for row, r in ((row, row.source) for row in new_nmr)])
    conn.executemany(
        "INSERT INTO nmr_reaction_additives (nmr_reaction_id, additive_id, concentration, unit) VALUES (?, ?, ?, ?)",
        [(row.id, additive_id, value, unit) for row in new_nmr
         for additive_id, (value, unit) in sorted(row.additives.items())])
    conn.executemany(
        "INSERT INTO nmr_trace_files (nmr_reaction_id, role, path, species, checksum) VALUES (?, ?, ?, ?, ?)",
        [(row.id, trace.role, trace.path, trace.species, trace.checksum)
         for row in plan.nmr for trace in row.new_traces])


# ------------------------------------------------------------------ the report

def _count(items: Iterable[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for status in items:
        counts[status] = counts.get(status, 0) + 1
    return counts


def _fill(report: InputsReport, plan: _Plan, issues: Issues) -> None:
    """Copy the plan into the report. A new row's ID is drawn again when the
    write plans inside its transaction, so a dry run (or a stopped import)
    shows no ID for new rows."""
    report.issues = issues.items
    final = report.written

    def shown(row_id: Optional[str], status: str) -> Optional[str]:
        return row_id if final or status != "new" else None

    new_runs = {run_id for run_id, _, status in plan.runs if status == "new"}

    report.registry = [
        {"kind": kind, "id": entry_id, "name": resolved.entry.name, "status": resolved.status}
        for (kind, entry_id), resolved in plan.registry.items()] + [
        {"kind": "sequencing_run", "id": run_id, "name": run.run_name, "status": status}
        for run_id, (run, status) in plan.run_registry.items()]
    report.sequencing_runs = [{"id": shown(run_id, status), "run_name": run.run_name, "status": status}
                              for run_id, run, status in plan.runs]
    report.samples = [{"id": shown(row.id, row.status), "sample_name": row.source.sample_name,
                       "sequencing_run_id": shown(row.sequencing_run_id,
                                                  "new" if row.sequencing_run_id in new_runs else "stored"),
                       "status": row.status,
                       "reaction_groups": list(row.groups), "row": row.source.where.row}
                      for row in plan.samples]
    report.reaction_groups = [{"id": shown(group_id, status), "label": result.label, "varies": result.varies,
                               "varies_from": result.varies_from, "status": status, "members": members,
                               "fixed": dict(result.fixed)}
                              for group_id, result, status, members in plan.groups]
    report.nmr_reactions = [{"id": shown(row.id, row.status), "kinetic_data_dir": row.source.kinetic_data_dir,
                             "status": row.status, "trace_files": [t.role for t in row.source.trace_files]}
                            for row in plan.nmr]
    report.counts = {
        "registry": _count(r.status for r in plan.registry.values()),
        "sequencing_runs": _count(status for _, _, status in plan.runs),
        "samples": _count(row.status for row in plan.samples),
        "reaction_groups": _count(status for _, _, status, _ in plan.groups),
        "reaction_group_members": {"new": len(plan.memberships), "unchanged": plan.memberships_existing},
        "nmr_reactions": _count(row.status for row in plan.nmr),
        "nmr_trace_files": {"new": sum(len(row.new_traces) for row in plan.nmr)},
        "people": _count(person.status for person in plan.people),
    }
    report.people = [{"id": p.id, "netid": p.netid, "name": p.name, "status": p.status} for p in plan.people]


__all__ = ["create_inputs", "inputs_store_path", "SECTIONS", "INPUTS_STORE"]
