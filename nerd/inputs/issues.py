"""Issues and the report that :func:`nerd.inputs.create_inputs` returns.

An import never prints. It returns a report whose issues say what is wrong,
where (section, rows, file, field) and how to fix it, so the CLI, the
terminal wizard and the web UI can each present them in their own way:

* ``message``: one plain line naming the problem;
* ``hint``: one line naming the fix;
* ``fix``: the same fix as data, for a UI that offers to apply it, e.g.
  ``{"action": "add_to_registry", "kind": "probe", "name": "etoh"}``.

An error means nothing was written; a warning does not stop the import.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

ERROR = "error"
WARNING = "warning"


@dataclass
class Where:
    """Where an item came from: its section, its row and the file it is written in.

    ``row`` is the line number in a sheet (the line a spreadsheet shows) or the
    1-based position in a YAML or dict list.
    """

    section: str
    row: Optional[int] = None
    file: Optional[str] = None


@dataclass
class Issue:
    severity: str
    code: str
    message: str
    hint: Optional[str] = None
    #: The section the rows are in: samples, sequencing_runs, reaction_groups,
    #: nmr_reactions, constructs, buffers, additives or probes.
    section: Optional[str] = None
    rows: List[int] = field(default_factory=list)
    file: Optional[str] = None
    #: The column or key the problem is in.
    field: Optional[str] = None
    value: Any = None
    #: The registry kind or input kind the issue is about, and its name as given.
    kind: Optional[str] = None
    name: Optional[str] = None
    fix: Optional[Dict[str, Any]] = None

    @property
    def is_error(self) -> bool:
        return self.severity == ERROR

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def line(self) -> str:
        """The message prefixed with where it is: ``samples rows 2, 5: ...``."""
        where = []
        if self.section:
            where.append(self.section)
        if self.rows:
            shown = ", ".join(str(r) for r in self.rows[:8])
            more = " and %d more" % (len(self.rows) - 8) if len(self.rows) > 8 else ""
            where.append("row%s %s%s" % ("s" if len(self.rows) > 1 else "", shown, more))
        if self.field:
            where.append(self.field)
        return "%s: %s" % (" ".join(where), self.message) if where else self.message


class Issues:
    """Collects issues; issues with the same key are merged into one with all their rows."""

    def __init__(self) -> None:
        self._items: List[Issue] = []
        self._by_key: Dict[Tuple[Any, ...], Issue] = {}

    def add(self, severity: str, code: str, message: str, *, hint: Optional[str] = None,
            where: Optional[Where] = None, rows: Iterable[int] = (), field: Optional[str] = None,
            value: Any = None, kind: Optional[str] = None, name: Optional[str] = None,
            fix: Optional[Dict[str, Any]] = None, merge_key: Optional[Tuple[Any, ...]] = None) -> Issue:
        """Add one issue. With ``merge_key``, a second issue with the same key adds its rows
        to the first instead of repeating it (one issue per missing probe, not per row)."""
        # Rows in sheet order, whichever row the issue was found on.
        all_rows = sorted(set(rows) | ({where.row} if where is not None and where.row is not None else set()))
        if merge_key is not None:
            key = (severity, code) + tuple(merge_key)
            existing = self._by_key.get(key)
            if existing is not None:
                existing.rows = sorted(set(existing.rows) | set(all_rows))
                if where is not None and existing.file != where.file:
                    existing.file = None  # the rows span files
                return existing
        issue = Issue(severity, code, message, hint=hint,
                      section=where.section if where is not None else None,
                      rows=all_rows, file=where.file if where is not None else None,
                      field=field, value=value, kind=kind, name=name, fix=fix)
        self._items.append(issue)
        if merge_key is not None:
            self._by_key[(severity, code) + tuple(merge_key)] = issue
        return issue

    def error(self, code: str, message: str, **kwargs: Any) -> Issue:
        return self.add(ERROR, code, message, **kwargs)

    def warning(self, code: str, message: str, **kwargs: Any) -> Issue:
        return self.add(WARNING, code, message, **kwargs)

    def extend(self, issues: Iterable[Issue]) -> None:
        for issue in issues:
            self._items.append(issue)

    @property
    def items(self) -> List[Issue]:
        return list(self._items)

    @property
    def has_errors(self) -> bool:
        return any(issue.is_error for issue in self._items)

    def __len__(self) -> int:
        return len(self._items)


@dataclass
class InputsReport:
    """What an import did (or, in a dry run, would do), and every issue found.

    ``counts`` maps a table to ``{"new": n, "unchanged": n}``; a
    ``reaction_group_members`` link is new when a sample joins a group,
    whether the sample or the group is new or not. ``registry`` lists each
    registry entry the import uses, with its ``status``: ``copied`` (from the
    lab into the project), ``added_to_lab`` (defined in the import, added to
    the lab and copied), ``experiment_only`` (defined in the import with no lab
    to add it to) or ``unchanged`` (already in the project).
    """

    store: str
    dry_run: bool
    written: bool = False
    #: The folder local paths are stored relative to (see nerd.inputs.paths).
    project_root: Optional[str] = None
    lab: Optional[str] = None
    issues: List[Issue] = field(default_factory=list)
    counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    registry: List[Dict[str, Any]] = field(default_factory=list)
    sequencing_runs: List[Dict[str, Any]] = field(default_factory=list)
    samples: List[Dict[str, Any]] = field(default_factory=list)
    reaction_groups: List[Dict[str, Any]] = field(default_factory=list)
    nmr_reactions: List[Dict[str, Any]] = field(default_factory=list)
    people: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def errors(self) -> List[Issue]:
        return [issue for issue in self.issues if issue.is_error]

    @property
    def warnings(self) -> List[Issue]:
        return [issue for issue in self.issues if not issue.is_error]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "1.0",
            "store": self.store,
            "experiment_root": self.project_root,
            "lab": self.lab,
            "dry_run": self.dry_run,
            "written": self.written,
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "counts": self.counts,
            "registry": self.registry,
            "sequencing_runs": self.sequencing_runs,
            "samples": self.samples,
            "reaction_groups": self.reaction_groups,
            "nmr_reactions": self.nmr_reactions,
            "people": self.people,
            "issues": [issue.to_dict() for issue in self.issues],
        }


#: Statuses that mean a row was already there: everything else was added
#: (``new`` rows, and registry entries ``copied``, ``added_to_lab`` or
#: ``experiment_only``).
KEPT_STATUSES = ("unchanged", "stored")

_ADDED_LABELS = (
    ("registry", "registry entry", "registry entries"),
    ("sequencing_runs", "sequencing run", "sequencing runs"),
    ("samples", "sample", "samples"),
    ("reaction_groups", "reaction group", "reaction groups"),
    ("nmr_reactions", "NMR reaction", "NMR reactions"),
    ("people", "person", "people"),
)


def added_counts(counts: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    """Rows an import added, per table, from ``InputsReport.counts``."""
    return {kind: sum(n for status, n in by_status.items() if status not in KEPT_STATUSES)
            for kind, by_status in counts.items()}


def added_message(counts: Dict[str, Dict[str, int]]) -> str:
    """One line saying what an import added, e.g. ``Imported 4 samples, 2 reaction groups.``"""
    added = added_counts(counts)
    parts = ["%d %s" % (added[kind], one if added[kind] == 1 else many)
             for kind, one, many in _ADDED_LABELS if added.get(kind)]
    if not parts:
        return "Nothing new to import; every row is already in the experiment."
    return "Imported %s." % ", ".join(parts)


__all__ = ["ERROR", "WARNING", "Where", "Issue", "Issues", "InputsReport", "KEPT_STATUSES",
           "added_counts", "added_message"]
