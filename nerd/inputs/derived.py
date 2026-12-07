"""Derived samples: subsampled or filtered children of a sample, written to the inputs store.

A derived sample is a definition, not data: nerd makes its FASTQs inside
each mut_count job that counts it (see :mod:`nerd.tasks.derived`), and its
mut_count result has ``subject_kind = 'derived_sample'``. 0.2 kept the
definitions in ``sequencing_derived_samples``; 0.3 keeps them in
``derived_samples`` (one ``smp_`` ID each, under its parent sample).

Each row has:

``child_name``
    The derived sample's name, used in commands and as its mut_count output
    folder; letters, digits, ``.``, ``_`` and ``-`` only. Unique among derived
    samples, and not the name of a sample.
``parent_sample``
    The sample it is made from: a sample name, or a ``smp_`` ID.
``sequencing_run``
    Optional: the parent's sequencing run, when its name is not unique.
``kind``
    ``subsample`` (default) or ``filter_singlehit``.
``tool``
    The tool that makes it (``seqtk``, ...), recorded with it.
``cmd_template``
    ``subsample``: the command, with ``{R1}``, ``{R2}``, ``{OUT_R1}``,
    ``{OUT_R2}`` and each ``params`` key filled in at run time.
``params``
    A mapping (or JSON text): template values, or ``max_mutations`` for
    ``filter_singlehit``.

Importing a definition again is a no-op; one whose values changed is an
error (results may already use it), as for samples. Everything is checked
first, and written in one transaction under the store's lease, or not at
all. :func:`nerd.tasks.create` runs this after :func:`nerd.inputs.create_inputs`,
so a derived sample may name a sample imported in the same task.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Union

from nerd import ids
from nerd.inputs.issues import Issue, Issues, Where
from nerd.specs.base import suggest
from nerd.store import schema
from nerd.store.connect import open_store, transaction
from nerd.store.lease import WriterLease
from nerd.utils.hashing import config_hash

SECTION = "derived_samples"
KINDS = ("subsample", "filter_singlehit")
KEYS = ("child_name", "parent_sample", "sequencing_run", "kind", "tool", "cmd_template", "params", "row", "file")
_SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]+")


@dataclass
class DerivedReport:
    """What a derived-sample import did, and its issues (an error means nothing was written)."""

    store: str
    dry_run: bool
    written: bool = False
    issues: List[Issue] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    derived_samples: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def errors(self) -> List[Issue]:
        return [issue for issue in self.issues if issue.is_error]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> Dict[str, Any]:
        return {"store": self.store, "dry_run": self.dry_run, "written": self.written, "ok": self.ok,
                "counts": dict(self.counts), "derived_samples": list(self.derived_samples),
                "issues": [issue.to_dict() for issue in self.issues]}


@dataclass
class _Row:
    where: Where
    child_name: str
    parent_ref: str
    sequencing_run: Optional[str]
    kind: str
    tool: str
    cmd_template: str
    params: Dict[str, Any]
    parent_id: Optional[str] = None
    status: str = "new"
    id: Optional[str] = None

    @property
    def params_json(self) -> str:
        return json.dumps(self.params, sort_keys=True)

    def cache_key(self) -> str:
        return config_hash({"parent_sample_id": self.parent_id, "child_name": self.child_name, "kind": self.kind,
                            "tool": self.tool, "cmd_template": self.cmd_template, "params": self.params}, length=64)


def _read(rows: Sequence[Mapping[str, Any]], issues: Issues) -> List[_Row]:
    read: List[_Row] = []
    for index, raw in enumerate(rows, start=1):
        if not isinstance(raw, Mapping):
            issues.error("bad_value", "Each derived sample must be a mapping.", where=Where(SECTION, index))
            continue
        where = Where(SECTION, int(raw.get("row") or index), str(raw["file"]) if raw.get("file") else None)
        for key in raw:
            if key not in KEYS:
                issues.error("unknown_key", "derived_samples have no key %r.%s" % (key, suggest(str(key), KEYS)),
                             hint="Keys: %s." % ", ".join(KEYS[:7]), where=where, field=str(key))
        text = {key: str(raw.get(key) or "").strip() for key in ("child_name", "parent_sample", "sequencing_run",
                                                                 "kind", "tool", "cmd_template")}
        kind = (text["kind"] or "subsample").lower()
        missing = [key for key in ("child_name", "parent_sample", "tool") if not text[key]]
        if kind == "subsample" and not text["cmd_template"]:
            missing.append("cmd_template")
        if missing:
            issues.error("missing_value", "A derived sample needs %s." % ", ".join(missing),
                         hint="Give child_name, parent_sample, tool, and for subsample a cmd_template.",
                         where=where, field=missing[0])
            continue
        if kind not in KINDS:
            issues.error("bad_value", "Derived sample kind %r is not one of %s.%s" % (
                text["kind"], ", ".join(KINDS), suggest(kind, KINDS)), where=where, field="kind")
            continue
        if _SAFE_NAME.fullmatch(text["child_name"]) is None:
            issues.error("bad_value", "child_name %r has characters a command cannot take." % text["child_name"],
                         hint="Use letters, digits, '.', '_' and '-'.", where=where, field="child_name")
            continue
        params = raw.get("params")
        if isinstance(params, str) and params.strip():
            try:
                params = json.loads(params)
            except ValueError:
                issues.error("bad_value", "params is not JSON: %s" % params, where=where, field="params")
                continue
        if params in (None, ""):
            params = {}
        if not isinstance(params, Mapping):
            issues.error("bad_value", "params must be a mapping.", where=where, field="params")
            continue
        if kind == "filter_singlehit":
            try:
                int(params.get("max_mutations", 1))
            except (TypeError, ValueError):
                issues.error("bad_value", "params.max_mutations must be a whole number.", where=where, field="params")
                continue
        read.append(_Row(where, text["child_name"], text["parent_sample"], text["sequencing_run"] or None, kind,
                         text["tool"], text["cmd_template"], dict(params)))
    return read


def _resolve(conn, rows: List[_Row], issues: Issues, pending: Mapping[str, Set[str]]) -> None:
    """Resolve parents and compare with stored definitions; ``pending`` holds samples not yet written."""
    seen: Dict[str, _Row] = {}
    sample_names = {str(r[0]) for r in conn.execute("SELECT sample_name FROM samples")} if conn else set()
    for row in rows:
        if row.child_name in seen and seen[row.child_name].parent_ref != row.parent_ref:
            issues.error("duplicate", "Derived sample %s is defined twice with different parents." % row.child_name,
                         where=row.where, field="child_name")
            continue
        seen[row.child_name] = row
        if row.child_name in sample_names or row.child_name in pending:
            issues.error("name_taken", "child_name %s is already the name of a sample." % row.child_name,
                         hint="Give the derived sample its own name.", where=row.where, field="child_name")
            continue
        if ids.is_id(row.parent_ref, "sample"):
            found = conn.execute("SELECT id FROM samples WHERE id = ?", (row.parent_ref,)).fetchall() if conn else []
        else:
            sql = ("SELECT s.id FROM samples s JOIN sequencing_runs r ON r.id = s.sequencing_run_id "
                   "WHERE s.sample_name = ?")
            params: List[Any] = [row.parent_ref]
            if row.sequencing_run:
                sql += " AND (r.run_name = ? OR r.id = ?)"
                params += [row.sequencing_run, row.sequencing_run]
            found = conn.execute(sql, params).fetchall() if conn else []
        if not found and row.parent_ref in pending:
            row.status = "new"
            continue  # imported alongside; resolved when written
        if not found:
            issues.error("unknown_sample", "Derived sample %s names parent sample %r, which is not in the inputs.%s"
                         % (row.child_name, row.parent_ref, suggest(row.parent_ref, sample_names)),
                         hint="Import the sample first, or fix parent_sample.", where=row.where, field="parent_sample")
            continue
        if len(found) > 1:
            issues.error("ambiguous", "Parent sample %r of %s is in %d sequencing runs." % (
                row.parent_ref, row.child_name, len(found)), hint="Add sequencing_run, or use the smp_ ID.",
                where=row.where, field="parent_sample")
            continue
        row.parent_id = str(found[0][0])
        stored = conn.execute("SELECT * FROM derived_samples WHERE child_name = ?", (row.child_name,)).fetchone()
        if stored is None:
            continue
        if str(stored["parent_sample_id"]) != row.parent_id:
            issues.error("name_taken", "Derived sample %s already exists under another parent sample." % row.child_name,
                         hint="Give it another name.", where=row.where, field="child_name")
            continue
        changed = [key for key, value in (("kind", row.kind), ("tool", row.tool), ("cmd_template", row.cmd_template),
                                          ("params", row.params))
                   if (json.loads(stored["params_json"] or "{}") if key == "params" else stored[key]) != value]
        if changed:
            issues.error("changed", "Derived sample %s differs from the stored one in %s." % (
                row.child_name, ", ".join(changed)),
                hint="Results may already use it; give the new definition another child_name.",
                where=row.where, field=changed[0])
            continue
        row.status, row.id = "unchanged", str(stored["id"])


def import_derived_samples(
    store: Union[str, Path],
    rows: Iterable[Mapping[str, Any]],
    *,
    owner: str,
    project_uuid: str,
    dry_run: bool = False,
    pending_samples: Iterable[str] = (),
) -> DerivedReport:
    """Check derived-sample definitions and write the new ones to the inputs store at ``store``.

    ``pending_samples`` are sample names a dry run of the same import would
    add; a definition naming one is accepted in a dry run (its parent is
    written first in a real import).
    """
    store = Path(store)
    issues = Issues()
    report = DerivedReport(store=str(store), dry_run=dry_run)
    read = _read(list(rows or []), issues)
    pending = {str(name): set() for name in pending_samples}  # type: Dict[str, Set[str]]

    def plan(conn) -> None:
        _resolve(conn, read, issues, pending if dry_run else {})

    if store.exists():
        conn = open_store(store, "inputs", read_only=True, project_uuid=project_uuid)
        try:
            plan(conn)
        finally:
            conn.close()
    else:
        plan(None)
    if not issues.has_errors and not dry_run and any(row.status == "new" for row in read):
        with WriterLease(store):
            conn = open_store(store, "inputs", create=True, owner=owner, project_uuid=project_uuid)
            try:
                with transaction(conn):
                    # Plan again inside the transaction, in case the store changed meanwhile.
                    for row in read:
                        row.status, row.id, row.parent_id = "new", None, None
                    check = Issues()
                    _resolve(conn, read, check, {})
                    if check.has_errors:
                        issues.extend(check.items)
                    else:
                        for row in read:
                            if row.status != "new":
                                continue
                            row.id = ids.new_id("sample")
                            conn.execute(
                                "INSERT INTO derived_samples (id, parent_sample_id, child_name, kind, tool, "
                                "cmd_template, params_json, cache_key, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                (row.id, row.parent_id, row.child_name, row.kind, row.tool, row.cmd_template,
                                 row.params_json, row.cache_key(), schema.utc_now()))
                        report.written = True
            finally:
                conn.close()
    report.issues = issues.items
    report.counts = {"new": sum(r.status == "new" for r in read), "unchanged": sum(r.status == "unchanged" for r in read)}
    report.derived_samples = [{"id": r.id if (report.written or r.status != "new") else None,
                               "child_name": r.child_name, "parent_sample_id": r.parent_id, "kind": r.kind,
                               "status": r.status, "row": r.where.row} for r in read]
    return report


__all__ = ["DerivedReport", "import_derived_samples", "KINDS", "SECTION"]
