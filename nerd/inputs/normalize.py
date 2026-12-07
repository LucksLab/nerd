"""Read the rows of an import into typed records, collecting every problem.

Keys are strict: an unknown key is an error with a did-you-mean, as
everywhere in nerd. Each section accepts its canonical keys and the
spellings today's create sheets and YAML use (``temperature`` for
``temperature_c``, ``RT`` for ``rt_protocol``, ...).

Paths follow the one path rule: a relative path resolves against the file
it is written in (the YAML or the sheet), named by the row's ``file`` key or
by the ``origin`` the caller passes; never against the working directory.
Local FASTQ directories and NMR trace files are checked here, once, before
anything is written.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import hashlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from nerd.inputs.conditions import (
    AdditiveAmount, is_blank, parse_additives, parse_number, parse_replicate, parse_treated,
    parse_varies,
)
from nerd.inputs.issues import Issues, Where
from nerd.specs.base import suggest

#: Keys every row may carry to say where it came from.
WHERE_KEYS = ("row", "file")

_SAMPLE_KEYS: Dict[str, str] = {
    "sample_name": "sample_name",
    "sequencing_run": "sequencing_run", "sequencing_run_name": "sequencing_run",
    "fq_source": "fq_source", "fastq_source": "fq_source",
    "fq_dir": "fq_dir", "fastq_dir": "fq_dir",
    "r1_file": "r1_file", "r1": "r1_file", "r2_file": "r2_file", "r2": "r2_file",
    "construct": "construct", "construct_disp": "construct", "construct_id": "construct",
    "buffer": "buffer", "buffer_disp": "buffer", "buffer_id": "buffer",
    "probe": "probe", "probe_id": "probe",
    "additives": "additives", "additive": "additives",
    "temperature_c": "temperature_c", "temperature": "temperature_c",
    "probe_concentration_m": "probe_concentration_m", "probe_concentration": "probe_concentration_m",
    "probe_conc": "probe_concentration_m",
    "reaction_time_s": "reaction_time_s", "reaction_time": "reaction_time_s",
    "treated": "treated", "replicate": "replicate",
    "rt_protocol": "rt_protocol", "rt": "rt_protocol",
    "done_by": "done_by",
    "reaction_group": "reaction_group", "reaction_groups": "reaction_group", "rxn_group": "reaction_group",
    "varies": "varies",
}
_SAMPLE_REQUIRED = (
    "sample_name", "fq_dir", "r1_file", "r2_file", "construct", "buffer", "probe",
    "temperature_c", "probe_concentration_m", "reaction_time_s", "treated", "replicate",
    "rt_protocol", "done_by",
)
_RUN_KEYS: Dict[str, str] = {
    "run_name": "run_name", "name": "run_name", "date": "date", "sequencer": "sequencer",
    "run_manager": "run_manager", "operator": "run_manager",
}
_GROUP_KEYS: Dict[str, str] = {
    "label": "label", "reaction_group": "label", "varies": "varies", "samples": "samples",
}
_NMR_KEYS: Dict[str, str] = {
    "reaction_type": "reaction_type",
    "temperature_c": "temperature_c", "temperature": "temperature_c",
    "replicate": "replicate", "num_scans": "num_scans",
    "time_per_read_min": "time_per_read_min", "time_per_read": "time_per_read_min",
    "total_kinetic_reads": "total_kinetic_reads",
    "total_kinetic_time_s": "total_kinetic_time_s", "total_kinetic_time": "total_kinetic_time_s",
    "probe": "probe", "probe_id": "probe",
    "probe_concentration_m": "probe_concentration_m", "probe_conc": "probe_concentration_m",
    "probe_concentration": "probe_concentration_m",
    "probe_solvent": "probe_solvent", "substrate": "substrate",
    "substrate_concentration_m": "substrate_concentration_m", "substrate_conc": "substrate_concentration_m",
    "buffer": "buffer", "buffer_id": "buffer",
    "nmr_machine": "nmr_machine", "kinetic_data_dir": "kinetic_data_dir",
    "mnova_analysis_dir": "mnova_analysis_dir", "raw_fid_dir": "raw_fid_dir",
    "additives": "additives", "additive": "additives", "trace_files": "trace_files",
}
_NMR_REQUIRED = (
    "reaction_type", "temperature_c", "replicate", "num_scans", "time_per_read_min",
    "total_kinetic_reads", "total_kinetic_time_s", "probe", "probe_concentration_m",
    "probe_solvent", "substrate", "substrate_concentration_m", "buffer", "nmr_machine",
    "kinetic_data_dir",
)


@dataclass
class SequencingRun:
    where: Where
    run_name: str
    date: str
    sequencer: str
    run_manager: str

    def fields(self) -> Tuple[str, str, str]:
        return (self.date, self.sequencer, self.run_manager)


@dataclass
class Sample:
    where: Where
    sample_name: str
    sequencing_run: Optional[str]
    fq_source: str
    fq_dir: str
    r1_file: str
    r2_file: str
    construct: str
    buffer: str
    probe: str
    additives: List[AdditiveAmount]
    temperature_c: float
    probe_concentration_m: float
    reaction_time_s: float
    treated: int
    replicate: int
    rt_protocol: str
    done_by: str
    groups: List[str] = field(default_factory=list)
    varies: Optional[str] = None
    #: fq_dir as written, before a relative local path was resolved.
    fq_dir_written: Optional[str] = None


@dataclass
class GroupDeclaration:
    where: Where
    label: str
    varies: Optional[str]
    #: Members the group names itself (sample names or smp_ IDs): rows of the
    #: same import, or samples already in the project.
    samples: List[str] = field(default_factory=list)


@dataclass
class TraceFile:
    role: str
    path: str
    species: Optional[str]
    checksum: Optional[str]


@dataclass
class NmrReaction:
    where: Where
    reaction_type: str
    temperature_c: float
    replicate: int
    num_scans: int
    time_per_read_min: float
    total_kinetic_reads: int
    total_kinetic_time_s: float
    probe: str
    probe_concentration_m: float
    probe_solvent: str
    substrate: str
    substrate_concentration_m: float
    buffer: str
    nmr_machine: str
    kinetic_data_dir: str
    mnova_analysis_dir: Optional[str]
    raw_fid_dir: Optional[str]
    additives: List[AdditiveAmount]
    trace_files: List[TraceFile]


def resolve_path(value: Any, where: Where, origin: Optional[Path]) -> str:
    """An absolute path by the path rule; ValueError when relative with nothing to resolve against."""
    from nerd.utils.config import ConfigPathError, resolve_relative

    anchor = where.file or (str(origin) if origin is not None else None)
    try:
        return str(resolve_relative(str(value), anchor))
    except ConfigPathError as exc:
        raise ValueError(str(exc)) from None


def _keys(raw: Mapping[str, Any], keys: Mapping[str, str], what: str, where: Where,
          issues: Issues) -> Optional[Dict[str, Any]]:
    """Canonical keys -> values (blank values dropped); None when a key is unknown."""
    values: Dict[str, Any] = {}
    ok = True
    canonical = sorted(set(keys.values()))
    for key, value in raw.items():
        if key in WHERE_KEYS:
            continue
        name = keys.get(str(key)) or keys.get(str(key).strip().lower())
        if name is None:
            issues.error("unknown_key", "%s has no key %r.%s" % (what, key, suggest(str(key), canonical)),
                         hint="Keys of a %s: %s." % (what, ", ".join(canonical)), where=where, field=str(key))
            ok = False
            continue
        if not is_blank(value):
            if name in values and values[name] != value:
                issues.error("bad_value", "%s gives %s twice (as %r and %r)." % (what, name, values[name], value),
                             where=where, field=name)
                ok = False
            values[name] = value
    return values if ok else None


def where_of(raw: Mapping[str, Any], section: str, index: int, origin: Optional[Path]) -> Where:
    row = raw.get("row")
    file = raw.get("file")
    try:
        row_number = int(row) if not is_blank(row) else index
    except (TypeError, ValueError):
        row_number = index
    return Where(section, row_number, str(file) if not is_blank(file) else (str(origin) if origin else None))


class _Cells:
    """Parse a row's cells one at a time, reporting every bad cell (not just
    the first) before the row is left out."""

    def __init__(self, values: Dict[str, Any], where: Where, issues: Issues):
        self.values, self.where, self.issues = values, where, issues
        self.bad = False

    def get(self, key: str, parser: Callable[[Any], Any], default: Any = None) -> Any:
        if key not in self.values:
            return default
        try:
            return parser(self.values[key])
        except ValueError as exc:
            self.issues.error("bad_value", str(exc), where=self.where, field=key, value=self.values[key])
            self.bad = True
            return None


class _Skip(Exception):
    """A row with a problem that has been reported; the row is left out."""


def _text(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _labels(value: Any) -> List[str]:
    """``'45_3'`` or ``'45_3;45_4'`` (a control shared by two groups) or a list."""
    if is_blank(value):
        return []
    items = value if isinstance(value, (list, tuple)) else str(value).split(";")
    labels = []
    for item in items:
        text = _text(item)
        if text and text not in labels:
            labels.append(text)
    return labels


def read_runs(rows: Sequence[Mapping[str, Any]], issues: Issues, origin: Optional[Path]) -> List[SequencingRun]:
    runs = []
    for index, raw in enumerate(rows, start=1):
        where = where_of(raw, "sequencing_runs", index, origin)
        if not isinstance(raw, Mapping):
            issues.error("bad_value", "a sequencing run must be a mapping.", where=where)
            continue
        values = _keys(raw, _RUN_KEYS, "sequencing run", where, issues)
        if values is None:
            continue
        missing = [key for key in ("run_name", "date", "sequencer", "run_manager") if key not in values]
        for key in missing:
            issues.error("missing_value", "sequencing run %s has no %s." % (values.get("run_name", "?"), key),
                         where=where, field=key)
        if missing:
            continue
        runs.append(SequencingRun(where, _text(values["run_name"]), _text(values["date"]),
                                  _text(values["sequencer"]), _text(values["run_manager"])))
    return runs


def read_samples(rows: Sequence[Mapping[str, Any]], issues: Issues, origin: Optional[Path],
                 rejected_groups: Optional[Set[str]] = None) -> List[Sample]:
    """The samples whose rows read cleanly. The reaction groups of the rows
    left out are added to ``rejected_groups``: a group missing a member is
    checked once the row is fixed, not reported again now."""
    from nerd.fastq_sources import LOCAL, normalize_source

    def reject(raw: Mapping[str, Any]) -> None:
        if rejected_groups is None:
            return
        for key, value in raw.items():
            if (_SAMPLE_KEYS.get(str(key)) or _SAMPLE_KEYS.get(str(key).strip().lower())) == "reaction_group":
                rejected_groups.update(_labels(value))

    samples = []
    for index, raw in enumerate(rows, start=1):
        where = where_of(raw, "samples", index, origin)
        if not isinstance(raw, Mapping):
            issues.error("bad_value", "a sample must be a mapping.", where=where)
            continue
        values = _keys(raw, _SAMPLE_KEYS, "sample", where, issues)
        if values is None:
            reject(raw)
            continue
        missing = [key for key in _SAMPLE_REQUIRED if key not in values]
        for key in missing:
            issues.error("missing_value", "sample %s has no %s." % (values.get("sample_name", "?"), key),
                         where=where, field=key, hint="Every sample needs %s." % ", ".join(_SAMPLE_REQUIRED))
        if missing:
            reject(raw)
            continue
        cells = _Cells(values, where, issues)
        source = cells.get("fq_source", normalize_source, default=LOCAL)
        fq_dir = _text(values["fq_dir"])
        if source == LOCAL:
            fq_dir = cells.get("fq_dir", lambda value: resolve_path(value, where, origin))
        sample = Sample(
            where=where,
            sample_name=_text(values["sample_name"]),
            sequencing_run=_text(values["sequencing_run"]) if "sequencing_run" in values else None,
            fq_source=source,
            fq_dir=fq_dir,
            fq_dir_written=_text(values["fq_dir"]),
            r1_file=_text(values["r1_file"]),
            r2_file=_text(values["r2_file"]),
            construct=_text(values["construct"]),
            buffer=_text(values["buffer"]),
            probe=_text(values["probe"]),
            additives=cells.get("additives", parse_additives, default=[]),
            temperature_c=cells.get("temperature_c", lambda v: parse_number(v, "temperature")),
            probe_concentration_m=cells.get(
                "probe_concentration_m", lambda v: _non_negative(parse_number(v, "probe_concentration"))),
            reaction_time_s=cells.get("reaction_time_s",
                                      lambda v: _non_negative(parse_number(v, "reaction_time"))),
            treated=cells.get("treated", parse_treated),
            replicate=cells.get("replicate", parse_replicate),
            rt_protocol=_text(values["rt_protocol"]),
            done_by=_text(values["done_by"]),
            groups=_labels(values.get("reaction_group")),
            varies=cells.get("varies", parse_varies),
        )
        if cells.bad:
            reject(raw)
        else:
            samples.append(sample)
    return samples


def _non_negative(value: float) -> float:
    if value < 0:
        raise ValueError("%s is negative." % value)
    return value


def read_groups(rows: Sequence[Mapping[str, Any]], issues: Issues, origin: Optional[Path]) -> List[GroupDeclaration]:
    groups = []
    for index, raw in enumerate(rows, start=1):
        where = where_of(raw, "reaction_groups", index, origin)
        if not isinstance(raw, Mapping):
            issues.error("bad_value", "a reaction group must be a mapping.", where=where)
            continue
        values = _keys(raw, _GROUP_KEYS, "reaction group", where, issues)
        if values is None:
            continue
        if "label" not in values:
            issues.error("missing_value", "a reaction group has no label.", where=where, field="label")
            continue
        cells = _Cells(values, where, issues)
        varies = cells.get("varies", parse_varies)
        if cells.bad:
            continue
        groups.append(GroupDeclaration(where, _text(values["label"]), varies, _labels(values.get("samples"))))
    return groups


def _checksum(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _traces(value: Any, where: Where, origin: Optional[Path], issues: Issues) -> List[TraceFile]:
    if not isinstance(value, Mapping):
        issues.error("bad_value", "trace_files must map a role to a path or to {path, species}.",
                     where=where, field="trace_files")
        raise _Skip()
    traces = []
    for role, item in value.items():
        species = None
        if isinstance(item, Mapping):
            unknown = sorted(set(item) - {"path", "species"})
            if unknown:
                issues.error("unknown_key", "trace file %s has no key %r.%s" % (
                    role, unknown[0], suggest(unknown[0], ("path", "species"))),
                    where=where, field="trace_files.%s" % role)
                raise _Skip()
            path, species = item.get("path"), item.get("species")
        else:
            path = item
        if is_blank(path):
            issues.error("missing_value", "trace file %s has no path." % role, where=where,
                         field="trace_files.%s" % role)
            raise _Skip()
        try:
            resolved = resolve_path(path, where, origin)
        except ValueError as exc:
            issues.error("bad_value", str(exc), where=where, field="trace_files.%s" % role, value=path)
            raise _Skip() from None
        if not Path(resolved).is_file():
            issues.error("missing_file", "trace file %s %r resolves to %s, which does not exist." % (
                role, str(path), resolved), where=where, field="trace_files.%s" % role, value=str(path),
                hint="A relative path resolves against the file it is written in.")
            raise _Skip()
        traces.append(TraceFile(str(role), resolved, None if is_blank(species) else _text(species),
                                _checksum(resolved)))
    return traces


def read_nmr_reactions(rows: Sequence[Mapping[str, Any]], issues: Issues,
                       origin: Optional[Path]) -> List[NmrReaction]:
    reactions = []
    for index, raw in enumerate(rows, start=1):
        where = where_of(raw, "nmr_reactions", index, origin)
        if not isinstance(raw, Mapping):
            issues.error("bad_value", "an NMR reaction must be a mapping.", where=where)
            continue
        values = _keys(raw, _NMR_KEYS, "NMR reaction", where, issues)
        if values is None:
            continue
        missing = [key for key in _NMR_REQUIRED if key not in values]
        for key in missing:
            issues.error("missing_value", "NMR reaction %s has no %s." % (
                values.get("kinetic_data_dir", "?"), key), where=where, field=key)
        if missing:
            continue
        cells = _Cells(values, where, issues)
        directory = lambda value: resolve_path(value, where, origin)  # noqa: E731
        number = lambda key: cells.get(key, lambda v: parse_number(v, key))  # noqa: E731
        whole = lambda key: cells.get(key, lambda v: _whole(parse_number(v, key), key))  # noqa: E731
        try:
            traces = _traces(values["trace_files"], where, origin, issues) if "trace_files" in values else []
        except _Skip:
            cells.bad = True
            traces = []
        reaction = NmrReaction(
            where=where,
            reaction_type=_text(values["reaction_type"]),
            temperature_c=number("temperature_c"),
            replicate=cells.get("replicate", parse_replicate),
            num_scans=whole("num_scans"),
            time_per_read_min=number("time_per_read_min"),
            total_kinetic_reads=whole("total_kinetic_reads"),
            total_kinetic_time_s=number("total_kinetic_time_s"),
            probe=_text(values["probe"]),
            probe_concentration_m=number("probe_concentration_m"),
            probe_solvent=_text(values["probe_solvent"]),
            substrate=_text(values["substrate"]),
            substrate_concentration_m=number("substrate_concentration_m"),
            buffer=_text(values["buffer"]),
            nmr_machine=_text(values["nmr_machine"]),
            kinetic_data_dir=cells.get("kinetic_data_dir", directory),
            mnova_analysis_dir=cells.get("mnova_analysis_dir", directory),
            raw_fid_dir=cells.get("raw_fid_dir", directory),
            additives=cells.get("additives", parse_additives, default=[]),
            trace_files=traces,
        )
        if not cells.bad:
            reactions.append(reaction)
    return reactions


def _whole(value: float, key: str) -> int:
    if not float(value).is_integer():
        raise ValueError("%s %s is not a whole number." % (key, value))
    return int(value)


def check_fastqs(samples: Sequence[Sample], issues: Issues,
                 executors: Optional[Mapping[str, Any]] = None) -> None:
    """Local FASTQ pairs must exist; remote ones are listed over SSH when executors are given."""
    from nerd.fastq_sources import (
        FastqSourceError, LOCAL, SRA, check_remote_fastqs, profile_for_source,
    )

    remote: Dict[Tuple[str, str], List[Sample]] = {}
    for sample in samples:
        if sample.fq_source == SRA:
            issues.warning("fastq_unchecked", "The sra source is reserved; these FASTQs were not checked.",
                           where=sample.where, field="fq_source", merge_key=("sra",))
            continue
        if sample.fq_source != LOCAL:
            remote.setdefault((sample.fq_source, sample.fq_dir), []).append(sample)
            continue
        base = Path(sample.fq_dir)
        if not base.is_dir():
            written = sample.fq_dir_written or sample.fq_dir
            message = ("fq_dir %s does not exist." % base if written == str(base) else
                       "fq_dir %r resolves to %s, which does not exist." % (written, base))
            issues.error("missing_file", message, where=sample.where, field="fq_dir", value=written,
                         hint="A relative fq_dir resolves against the sheet or YAML it is written in.",
                         merge_key=("fq_dir", str(base)))
            continue
        for key in ("r1_file", "r2_file"):
            path = base / getattr(sample, key)
            if not path.is_file():
                issues.error("missing_file", "%s %s is not in %s." % (key, getattr(sample, key), base),
                             where=sample.where, field=key, value=getattr(sample, key))
            elif path.stat().st_size == 0:
                issues.warning("empty_file", "%s %s is empty." % (key, path), where=sample.where,
                               field=key, value=getattr(sample, key))
    for (source, directory), group in remote.items():
        if executors is None:
            issues.warning("fastq_unchecked", "FASTQs on %s were not checked from here; mut_count "
                           "checks them when it runs." % source, where=group[0].where,
                           rows=[s.where.row for s in group[1:] if s.where.row is not None],
                           field="fq_dir", merge_key=("remote", source))
            continue
        try:
            profile = profile_for_source(source, executors)
            check_remote_fastqs(directory, [name for s in group for name in (s.r1_file, s.r2_file)], profile)
        except (FastqSourceError, FileNotFoundError) as exc:
            issues.error("missing_file", str(exc), where=group[0].where,
                         rows=[s.where.row for s in group[1:] if s.where.row is not None], field="fq_dir",
                         value=directory)


__all__ = [
    "SequencingRun", "Sample", "GroupDeclaration", "NmrReaction", "TraceFile", "read_runs",
    "read_samples", "read_groups", "read_nmr_reactions", "check_fastqs", "resolve_path", "where_of",
]
