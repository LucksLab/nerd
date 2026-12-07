"""The sample draft: one sample sheet per experiment, built in steps, then imported.

The draft is what the New samples wizard builds (the web UI's five steps:
source, names, details, groups, create) and what the terminal wizard will
share. It is the file ``.nerd/sample-draft.json`` in the experiment, so a
browser refresh, a server restart or a switch to the terminal loses nothing.

**Revision.** The draft carries a ``revision`` that every change raises by
one. A change names the revision it was based on; when the draft has moved
on since (another window, the terminal wizard), it is refused with
:class:`~nerd.errors.ConflictError` (the API's 409), so nobody overwrites
work they have not seen. ``revision=None`` skips the check (the old web UI
and scripts). Changes are serialized with a lock file beside the draft.

**Who.** Anyone with the experiment folder may read the draft; only the
experiment owner may change it, import it or write its config files
(:class:`~nerd.errors.NotOwnerError`, 403).

**The steps**, each a :class:`Draft` method (on a draft in memory) and a
module function (load, check the owner and revision, change, save):

* source: :func:`list_fastqs` lists the FASTQ folder, locally or on a
  cluster over SSH through the experiment's executor (or takes a pasted
  listing, or plain sample names) and pairs R1 with R2;
* names: :func:`preview_patterns` and :func:`apply_patterns` read each
  name with the first of several patterns that matches it, recording
  which one did; :func:`suggest_pattern` suggests one for a name none reads;
* details: :func:`fill` sets a column on every row or on some;
  :func:`stage` and :func:`unstage` add or drop a new construct, buffer or
  sequencing run (imported with the samples), :func:`nt_rows` seeds a new
  construct's numbering and :func:`entity_fields` lists what each form asks;
  :func:`update` takes hand edits, staged entities and group labels;
* groups: :func:`find_groups` finds the time courses and
  :func:`set_ladder` gives a group its reaction times;
* create: :func:`check` is the checklist, :func:`import_samples` imports
  the draft all or nothing, and :func:`write_config` writes the YAML and
  CSV files ``nerd create samples`` reads.

**Tokens and ladders** are not part of a draft. :func:`list_tokens`,
:func:`save_token` and :func:`delete_token` manage your own name tokens,
kept in your user config beside nerd's built-in ones. Saved time ladders
(:func:`list_ladders`, :func:`save_ladder`) go to the lab registry
(``<lab>/registry/ladders/``) when you have joined a lab, since anyone in
the lab may add registry entries, and to your user config otherwise.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from nerd.errors import ConflictError, NerdUserError, NotFoundError, NotOwnerError
from nerd.fastq_sources import (
    LOCAL, REMOTE_PREFIX, SRA, FastqSourceError, list_remote_directory, normalize_source, profile_for_source,
    remote_alias,
)
from nerd.services.common import ProjectLike, find_project
from nerd.sheetbuilder import fillers
from nerd.sheetbuilder.catalog import ENTITY_FIELDS, EntityCatalog
from nerd.sheetbuilder.groups import GroupSet, parse_ladder_text
from nerd.sheetbuilder.model import (
    ALL_COLUMNS, ENTITY_COLUMNS, FASTQ, GROUP, MANUAL, SAMPLES_SHEET, SAMPLE_COLUMNS, Row, Sheet, columns_for,
)
from nerd.sheetbuilder.pattern import TokenRegistry, TokenSpec, compile_pattern, parse_name
from nerd.sheetbuilder.pattern.compile import PatternError
from nerd.sheetbuilder.pattern.tokens import WILDCARD_ALIASES, spec_fields, spec_from_fields

log = logging.getLogger(__name__)

DRAFT_FILENAME = "sample-draft.json"
#: Where drafts were kept before the experiment's .nerd/ folder (read only).
LEGACY_DRAFT_FILENAME = ".nerd_sample_draft.json"
#: Version 4 adds the revision and several patterns; version 3 drafts load.
DRAFT_VERSION = 4
#: Serializes changes; ``.~`` keeps Dropbox from syncing it.
LOCK_FILENAME = ".~sample-draft.lock"

#: The checklist's steps, in order (the wizard's first four).
STEPS = ("source", "names", "details", "groups")
#: Which step a sheet column belongs to, for the checklist.
SOURCE_COLUMNS = ("sample_name", "fq_source", "fq_dir", "r1_file", "r2_file")
GROUP_COLUMNS = ("reaction_group", "reaction_time", "varies")
#: The columns a name pattern usually fills.
NAME_COLUMNS = ("construct", "temperature", "replicate", "treated")


# ---------------------------------------------------------------------------
# The draft
# ---------------------------------------------------------------------------

class Draft:
    """One experiment's sample draft in memory: the sheet, staged entities, groups and patterns.

    :func:`open_draft` loads one; the module functions load, change and
    save it in one step. The methods change the draft in memory only.
    """

    def __init__(self) -> None:
        self.root: Optional[Path] = None
        self.project_config: Any = None
        self.label: str = "sample_import"
        self.sheet: Sheet = Sheet()
        self.catalog: EntityCatalog = EntityCatalog()
        self.groups: GroupSet = GroupSet()
        self.patterns: List[str] = []
        self.fq_dir: str = ""
        self.fq_source: str = LOCAL
        self.revision: int = 0
        self.updated_at: Optional[str] = None
        self.updated_by: Optional[str] = None
        self.last_import: Optional[Dict[str, Any]] = None
        #: What the last write_config wrote (not saved with the draft).
        self.last_export: Optional[Dict[str, Any]] = None

    # -- where it lives ------------------------------------------------------

    @property
    def path(self) -> Optional[Path]:
        return self.root / ".nerd" / DRAFT_FILENAME if self.root is not None else None

    @property
    def registry(self) -> TokenRegistry:
        """The name tokens: nerd's built-in ones and yours."""
        return TokenRegistry.for_user()

    @property
    def pattern(self) -> str:
        """The first pattern ('' when there is none), for callers that use one."""
        return self.patterns[0] if self.patterns else ""

    @pattern.setter
    def pattern(self, value: str) -> None:
        self.patterns = [value] if value else []

    def open(self, project_config: Any) -> None:
        """Point at ``project_config``'s experiment and read its draft (empty when it has none)."""
        from nerd.samples.check import project_catalog

        self.reset()
        self.project_config = project_config
        self.root = Path(project_config.root)
        self.catalog = project_catalog(project_config)
        payload = _read_payload(self.root)
        if payload is not None:
            self.restore(payload)

    def reset(self) -> None:
        keep = (self.root, self.project_config, self.label)
        self.__init__()
        self.root, self.project_config, self.label = keep

    def refresh_catalog(self) -> None:
        """Re-read the inputs store and the lab registry, keeping the staged entities."""
        from nerd.samples.check import project_catalog

        staged = self.catalog.staged
        self.catalog = project_catalog(self.project_config)
        self.catalog.staged = staged

    # -- the file --------------------------------------------------------------

    def payload(self) -> Dict[str, Any]:
        """What the draft file holds."""
        return {
            "version": DRAFT_VERSION, "revision": self.revision,
            "updated_at": self.updated_at, "updated_by": self.updated_by,
            "label": self.label, "patterns": list(self.patterns),
            "fq_dir": self.fq_dir, "fq_source": self.fq_source,
            "sheet": self.sheet.to_dict(), "catalog": self.catalog.to_dict(), "groups": self.groups.to_dict(),
            "last_import": self.last_import,
        }

    def restore(self, payload: Mapping[str, Any]) -> bool:
        """Load a draft file's content; True when it has rows or staged entities."""
        version = int(payload.get("version", 1))
        if version not in (3, DRAFT_VERSION):
            return False
        patterns = payload.get("patterns")
        if patterns is None:  # version 3 kept one pattern
            patterns = [payload["pattern"]] if payload.get("pattern") else []
        self.patterns = [str(item) for item in patterns if str(item or "").strip()]
        self.revision = int(payload.get("revision") or 0)
        self.updated_at = payload.get("updated_at")
        self.updated_by = payload.get("updated_by")
        self.fq_dir = payload.get("fq_dir", "") or ""
        self.fq_source = payload.get("fq_source", LOCAL) or LOCAL
        self.label = payload.get("label") or self.label
        self.sheet = Sheet.from_dict(payload.get("sheet") or {})
        self.catalog.load_staged(payload.get("catalog") or {})
        self.groups = GroupSet.from_dict(payload.get("groups") or {})
        self.last_import = payload.get("last_import")
        return bool(self.sheet.rows or any(self.catalog.staged.values()))

    def save(self, *, person: Optional[str] = None, check_revision: bool = True) -> int:
        """Write the draft (the owner only); refused when the file has moved past this draft's revision.

        Returns the new revision.
        """
        cfg = self.project_config
        require_owner(cfg, person)
        with _locked(self.root):
            current = _file_revision(self.root)
            if check_revision and current != self.revision:
                raise _stale(self.revision, current)
            return _write(self, person)

    # -- step 1: source ------------------------------------------------------

    def list_fastqs(self, *, source: Optional[str] = None, dir: Optional[str] = None,
                    listing: Any = None, names: Any = None, replace: bool = True,
                    runner_factory: Any = None) -> Dict[str, Any]:
        """Fill the rows from a FASTQ folder, a pasted listing or plain sample names.

        ``source`` is ``local`` or an ssh_slurm executor of the experiment
        (``quest``; ``remote_hpc:quest`` also works), whose folder ``dir`` is
        listed over SSH. ``listing`` is pasted ``ls`` output (text or a list)
        and ``names`` plain sample names, for when the folder cannot be
        listed. R1 and R2 files are paired into one row each.

        Returns ``files`` (FASTQ files seen), ``pairs`` (rows made from
        pairs), ``unpaired`` (files without a mate), ``rows`` and where
        the reads are (``source``, ``fq_source``, ``fq_dir``).
        """
        if names is not None:
            items = names.splitlines() if isinstance(names, str) else list(names)
            clean = [str(item).strip() for item in items if str(item or "").strip()]
            if not clean:
                raise NerdUserError("No sample names given.", hint="Give one sample name per line.")
            if replace:
                self.sheet.clear()
            for name in clean:
                self.sheet.add_row({"sample_name": name, "fq_source": LOCAL}, origin=FASTQ)
            self.fq_dir, self.fq_source = "", LOCAL
            return self._listed(0, 0, [], len(clean))

        fq_source = self._fq_source(source)
        if listing is not None:
            text = listing if isinstance(listing, str) else "\n".join(str(item) for item in listing)
            filenames = fillers.parse_listing(text)
            if not filenames:
                raise NerdUserError("No FASTQ file names in that listing.",
                                    hint="Paste the output of `ls` (or `ls -l`) in the folder that holds the "
                                         "FASTQ files (.fastq.gz, .fq.gz, .fastq or .fq).")
            fq_dir = self._local_dir(dir) if (dir and fq_source == LOCAL) else str(dir or "")
        elif fq_source == LOCAL:
            if not dir:
                raise NerdUserError("Give the FASTQ folder to list.", hint="Choose the folder that holds the reads.")
            folder = Path(self._local_dir(dir))
            try:
                filenames = fillers.scan_directory(str(folder))
            except FileNotFoundError:
                raise NerdUserError("%s is not a folder on this computer." % folder,
                                    hint="Check the path, or paste the folder's listing instead.") from None
            if not filenames:
                raise NerdUserError("%s has no FASTQ files." % folder,
                                    hint="nerd lists .fastq.gz, .fq.gz, .fastq and .fq files.")
            fq_dir = str(folder)
        else:
            filenames = self._remote_listing(str(dir or ""), fq_source, runner_factory)
            fq_dir = str(dir)
        scan = fillers.fastq_scan(self.sheet, filenames, fq_dir, fq_source=fq_source, replace=replace)
        self.fq_dir, self.fq_source = fq_dir, fq_source
        return self._listed(scan["total_files"], scan["added"], scan["unpaired"], scan["added"])

    def _listed(self, files: int, pairs: int, unpaired: List[str], added: int) -> Dict[str, Any]:
        return {"files": files, "pairs": pairs, "unpaired": list(unpaired), "added": added,
                "rows": len(self.sheet.rows), "source": _source_name(self.fq_source),
                "fq_source": self.fq_source, "fq_dir": self.fq_dir}

    def _fq_source(self, source: Optional[str]) -> str:
        text = str(source or LOCAL).strip()
        low = text.lower()
        if low == LOCAL:
            return LOCAL
        if low == SRA:
            raise NerdUserError("Pulling reads from SRA is not built yet.", hint="Choose local or your cluster.")
        if low.startswith(("remote_hpc", "remote-hpc")):
            try:
                return normalize_source(text)
            except FastqSourceError as exc:
                raise NerdUserError(str(exc)) from None
        return REMOTE_PREFIX + text

    def _local_dir(self, folder: str) -> str:
        """A local folder as an absolute path; a relative one is relative to the experiment."""
        path = Path(str(folder)).expanduser()
        if not path.is_absolute():
            path = Path(self.root) / path
        return str(path.resolve())

    def _remote_listing(self, folder: str, fq_source: str, runner_factory: Any) -> List[str]:
        from nerd.settings import remote

        alias = remote_alias(fq_source)
        if not folder:
            raise NerdUserError("Give the FASTQ folder on %s to list." % alias,
                                hint="A path on the cluster, e.g. /projects/b1044/Sequencing/RUN.")
        executors = getattr(self.project_config, "executors", None) or {}
        try:
            profile = profile_for_source(fq_source, executors)
        except FastqSourceError as exc:
            raise NerdUserError(str(exc), hint="Add it with `nerd executor add %s`, or choose Local." % alias) from None
        host = str(profile.options.get("host") or alias)
        factory = runner_factory or remote.default_runner_factory()
        try:
            listed = list_remote_directory(folder, profile, runner=factory(profile))
        except FastqSourceError as exc:
            missing = "No such file or directory" in str(exc)
            raise NerdUserError(str(exc), hint=("Check the folder's path on %s." % alias) if missing
                                else remote.login_hint(host)) from None
        filenames = [name for name in listed if name.lower().endswith(fillers.FASTQ_SUFFIXES)]
        if not filenames:
            raise NerdUserError("%s on %s has no FASTQ files." % (folder, alias),
                                hint="Check the folder; nerd lists .fastq.gz, .fq.gz, .fastq and .fq files.")
        return filenames

    # -- step 2: names -------------------------------------------------------

    def _compiled(self, patterns: Sequence[str], registry: TokenRegistry, *, strict: bool):
        compiled: List[Any] = []
        info: List[Dict[str, Any]] = []
        for index, pattern in enumerate(patterns):
            try:
                item = compile_pattern(str(pattern), registry)
            except PatternError as exc:
                if strict:
                    raise NerdUserError("Pattern %d (%s): %s" % (index + 1, pattern, exc),
                                        hint="`nerd samples tokens` lists the tokens; text between them is "
                                             "matched as written.") from None
                compiled.append(None)
                info.append({"pattern": str(pattern), "matched": 0, "warnings": [], "error": str(exc)})
                continue
            compiled.append(item)
            info.append({"pattern": item.raw, "matched": 0, "warnings": list(item.warnings), "error": None})
        return compiled, info

    def preview_patterns(self, patterns: Optional[Sequence[str]] = None, *,
                         limit: Optional[int] = None) -> Dict[str, Any]:
        """How each row's name reads with ``patterns`` (default: the draft's), tried in order.

        Changes nothing. Returns ``patterns`` (each with how many names it
        reads, its warnings and, for one that does not compile, its
        ``error``), ``rows`` (``uid``, ``sample_name``, ``pattern``: the index
        of the pattern that read it or None, ``values``, ``raw`` and
        ``trailing``), ``unmatched`` (the rows none reads), ``matched`` and
        ``total``.
        """
        patterns = list(self.patterns if patterns is None else patterns)
        registry = self.registry
        compiled, info = self._compiled(patterns, registry, strict=False)
        rows: List[Dict[str, Any]] = []
        unmatched: List[Dict[str, Any]] = []
        for row in self.sheet.rows:
            name = str(row.get("sample_name") or "")
            hit: Optional[int] = None
            parsed: Dict[str, Any] = {"values": {}, "raw": {}, "trailing": ""}
            for index, item in enumerate(compiled):
                if item is None or not name:
                    continue
                result = parse_name(name, item, registry)
                if result["matched"]:
                    hit, parsed = index, result
                    break
            if hit is None:
                unmatched.append({"uid": row.uid, "sample_name": name})
            else:
                info[hit]["matched"] += 1
            rows.append({"uid": row.uid, "sample_name": name, "pattern": hit, "values": parsed["values"],
                         "raw": parsed["raw"], "trailing": parsed["trailing"]})
        if limit is not None:
            rows = rows[:max(0, int(limit))]
        total = len(self.sheet.rows)
        return {"patterns": info, "rows": rows, "unmatched": unmatched, "matched": total - len(unmatched),
                "total": total}

    def apply_patterns(self, patterns: Sequence[str], *, force: bool = False,
                       rows: Optional[Iterable[int]] = None) -> Dict[str, Any]:
        """Read every row's name (or the rows' given) with ``patterns``, the first that matches winning.

        The patterns are kept as the draft's. Cells filled in bulk, from a
        group or by hand stay unless ``force``.
        Returns each pattern's count, ``matched``, ``unmatched`` (rows),
        ``columns_written``, ``protected_cells`` and ``warnings``.
        """
        patterns = [str(item) for item in patterns if str(item or "").strip()]
        if not patterns:
            raise NerdUserError("Give at least one pattern.", hint="Build one from the tokens, e.g. "
                                "[id]-[construct]-[temp]c-[replicate]-[tp_num]-[treated].")
        registry = self.registry
        compiled, _ = self._compiled(patterns, registry, strict=True)
        result = fillers.apply_patterns(self.sheet, compiled, registry, force=force,
                                        uids=list(rows) if rows is not None else None)
        self.patterns = patterns
        unmatched = set(result.pop("unmatched_uids"))
        result["unmatched_rows"] = [{"uid": row.uid, "sample_name": str(row.get("sample_name") or "")}
                                    for row in self.sheet.rows if row.uid in unmatched]
        return result

    def suggest_pattern(self, name: Optional[str] = None,
                        patterns: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """A pattern for ``name`` (default: the first name no pattern reads), edited from ``patterns``.

        Returns ``name``, ``pattern`` (None when nothing reads the name),
        ``based_on`` (the pattern it edits, or None for a guess from the
        name alone), the ``values`` it reads, and ``reads``: how many of the
        names the current patterns leave unread it would read.
        """
        from nerd.sheetbuilder.pattern.suggest import suggest_pattern

        patterns = list(self.patterns if patterns is None else patterns)
        preview = self.preview_patterns(patterns)
        unread = [item["sample_name"] for item in preview["unmatched"] if item["sample_name"]]
        if name is None:
            if not unread:
                return {"name": None, "pattern": None, "based_on": None, "values": {}, "raw": {}, "reads": 0,
                        "unread": 0, "message": "Every name is read already."}
            name = unread[0]
        registry = self.registry
        usable = [item["pattern"] for item in preview["patterns"] if item["error"] is None]
        constructs = [record.get("disp_name") or record.get("name")
                      for kind in ("db", "staged") for record in getattr(self.catalog, kind).get("construct", [])]
        found = suggest_pattern(str(name), usable, registry, constructs=constructs)
        if found is None:
            return {"name": name, "pattern": None, "based_on": None, "values": {}, "raw": {}, "reads": 0,
                    "unread": len(unread), "message": "nerd could not suggest a pattern for %s." % name}
        compiled = compile_pattern(found.pattern, registry)
        reads = sum(1 for item in unread if parse_name(item, compiled, registry)["matched"])
        return dict(found.to_dict(), name=name, reads=reads, unread=len(unread), message=None)

    # -- step 3: details -----------------------------------------------------

    def fill(self, column: str, value: Any, rows: Optional[Iterable[int]] = None) -> Dict[str, Any]:
        """Set ``column`` to ``value`` on every row, or on the rows (uids) given."""
        name = _column(column)
        uids = None
        if rows is not None:
            uids = [int(uid) for uid in rows]
            missing = [uid for uid in uids if self.sheet.by_uid(uid) is None]
            if missing:
                raise NotFoundError("The draft has no row %s." % ", ".join(str(uid) for uid in missing),
                                    hint="Reload the draft; the rows may have changed.")
        result = fillers.batch_fill(self.sheet, name, value, uids=uids)
        return {"column": name, "written": result["written"]}

    def stage(self, entity_type: str, record: Mapping[str, Any],
              nt_rows: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
        """Stage a new construct, buffer or sequencing run for the import (checked first)."""
        from nerd.sheetbuilder import export as export_mod

        if entity_type not in ENTITY_FIELDS:
            raise NerdUserError("Unknown entity type %r." % entity_type,
                                hint="Stage a construct, buffer or sequencing_run.")
        record = dict(record)
        missing = [item["name"] for item in ENTITY_FIELDS[entity_type]
                   if item.get("required") and not str(record.get(item["name"], "") or "").strip()]
        if missing:
            raise NerdUserError("The new %s needs %s." % (entity_type.replace("_", " "), ", ".join(missing)))
        collision = self.catalog.collision(entity_type, record)
        if collision:
            raise ConflictError(collision)
        if entity_type == "construct":
            try:
                rows = [dict(item) for item in (nt_rows or record.get("nt_rows") or [])]
                record["nt_rows"] = rows or export_mod.default_nt_rows(record.get("sequence", ""))
                export_mod.validate_primer_annotations(record["nt_rows"])
            except ValueError as exc:
                raise NerdUserError(str(exc)) from None
        checked = self.registry_plan({entity_type: [record]})
        if checked["errors"]:
            first = checked["errors"][0]
            line = re.sub(r"^\w+ row \d+: ", "", str(first["line"]))
            error = ConflictError if first.get("code") in ("registry_conflict", "sequencing_run_changed") \
                else NerdUserError
            raise error(line, hint=first.get("hint") or None)
        registry = next((item["status"] for item in checked["entries"] if item.get("kind") == entity_type), None)
        self.catalog.stage(entity_type, record)
        return dict(record, registry=registry)

    def stage_files(self, paths: Sequence[Any]) -> Dict[str, Any]:
        """Stage the constructs, buffers and sequencing runs of entry files (.construct, .buffer, .seqrun).

        Each file is staged on its own, with the checks :meth:`stage` makes;
        one that fails is reported and the others are still staged.
        """
        from nerd.inputs import entries as entry_files

        staged: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        for path in entry_files.collect(paths):
            try:
                kind, record = self._entry_record(path)
                done = self.stage(kind, record)
            except (NerdUserError, ConflictError) as exc:
                errors.append({"file": str(path), "error": str(exc), "hint": getattr(exc, "hint", None)})
                continue
            label = done.get("run_name") if kind == "sequencing_run" else done.get("disp_name")
            staged.append({"file": str(path), "type": kind, "value": label, "registry": done.get("registry")})
        return {"staged": staged, "errors": errors}

    def _entry_record(self, path: Path) -> Tuple[str, Dict[str, Any]]:
        """One entry file as the record :meth:`stage` takes."""
        from nerd.inputs import entries as entry_files
        from nerd.inputs import registry as reg
        from nerd.inputs.issues import Issues, Where

        kind, row = entry_files.read_entry_file(path)
        if kind == "sequencing_run":
            return kind, {key: str(row.get(key) or "") for key in ("run_name", "date", "sequencer", "run_manager")}
        issues = Issues()
        entry = reg.read_definition(kind, row, Where(entry_files.SECTION[kind], 1, str(path)), issues,
                                    lambda value, where: value)
        if entry is None:
            first = next(issue for issue in issues.items if issue.is_error)
            raise NerdUserError(first.message, hint=first.hint)
        content = entry.content
        if kind == "buffer":
            composition = content.get("composition") or reg.composition_text(content.get("components") or [])
            return kind, {"disp_name": content.get("disp_name") or content["name"], "name": content["name"],
                          "pH": content.get("ph"), "composition": composition}
        return kind, _construct_record(content)

    def known_constructs(self) -> List[Dict[str, Any]]:
        """:meth:`known_entries` for constructs."""
        return self.known_entries("construct")

    def known_entries(self, entity_type: str) -> List[Dict[str, Any]]:
        """Every construct or buffer samples may be assigned: staged, this experiment's, the lab's, your other
        experiments'.

        One item per entry (a construct's ID comes from its sequence, a
        buffer's from its name), with ``sources`` saying where it is and
        ``ref``, the value samples will name it by: its disp_name when only it
        has that name, else its ID. An entry only another experiment has is
        staged (``copy``) when used.
        """
        from nerd.inputs import nucleotides as nt
        from nerd.inputs import registry as reg

        if entity_type not in ASSIGNABLE:
            raise NerdUserError("Only a construct or a buffer can be assigned this way.",
                                hint="Type the sequencing run in its column.")
        items: Dict[str, Dict[str, Any]] = {}

        def add(key: str, content: Mapping[str, Any], source: Dict[str, Any], entry_id: Optional[str]) -> None:
            item = items.get(key)
            if item is None:
                item = items[key] = {"key": key, "id": entry_id, "type": entity_type,
                                     "disp_name": content.get("disp_name") or content.get("name"),
                                     "name": content.get("name"), "sources": []}
                if entity_type == "construct":
                    sequence = str(content.get("sequence") or "")
                    item.update(family=content.get("family"), version=content.get("version"), sequence=sequence,
                                length=len(re.sub(r"\s+", "", sequence)), sites=content.get("sites"),
                                regions=content.get("regions"))
                else:
                    ph = content.get("ph", content.get("pH"))
                    item.update(ph=float(ph) if ph not in (None, "") else None,
                                composition=content.get("composition")
                                or reg.composition_text(content.get("components") or []) or None)
            item["sources"].append(source)

        for record in self.catalog.staged.get(entity_type, []):
            content = dict(record)
            rows = record.get("nt_rows") or []
            if rows:
                try:
                    content["sites"], content["regions"] = nt.compact(
                        [(int(r["site"]), str(r["base"]), str(r["base_region"])) for r in rows])
                except (KeyError, TypeError, ValueError):
                    pass
            add("staged:%s" % str(record.get("disp_name") or "").lower(), content, {"kind": "staged"}, None)
        for entry, source in self._registry_entries(entity_type):
            add(entry.id, entry.content, source, entry.id)
        # The value samples name each by: a disp_name only one entry has, else its ID.
        names: Dict[str, set] = {}
        for item in items.values():
            for value in {str(item.get("disp_name") or "").lower(), str(item.get("name") or "").lower()} - {""}:
                names.setdefault(value, set()).add(item["key"])
        for item in items.values():
            kinds = {source["kind"] for source in item["sources"]}
            item["copy"] = kinds == {"other"}
            unique = len(names.get(str(item.get("disp_name") or "").lower(), ())) == 1
            item["ref"] = item["disp_name"] if unique or item["copy"] or item["id"] is None else item["id"]
        order = {"staged": 0, "experiment": 1, "lab": 2, "other": 3}
        return sorted(items.values(), key=lambda item: (min(order[s["kind"]] for s in item["sources"]),
                                                        str(item.get("disp_name") or "").lower()))

    def _registry_entries(self, entity_type: str) -> List[Tuple[Any, Dict[str, Any]]]:
        """(entry, source) for the constructs or buffers of this experiment, the lab and your recent experiments."""
        from nerd.inputs.issues import Issues
        from nerd.inputs.registry import lab_entries
        from nerd.settings.errors import SettingsError
        from nerd.settings.lab import load_lab
        from nerd.settings.user import load_user_config

        found: List[Tuple[Any, Dict[str, Any]]] = []
        own = Path(self.project_config.inputs_store) if self.project_config is not None else None
        for entry in _store_registry(own, entity_type):
            found.append((entry, {"kind": "experiment"}))
        user = load_user_config()
        if user.lab_path is not None:
            try:
                lab_root = load_lab(user.lab_path).root
            except SettingsError:
                lab_root = None
            for entry in lab_entries(lab_root, Issues()) if lab_root is not None else []:
                if entry.kind == entity_type:
                    found.append((entry, {"kind": "lab"}))
        here = Path(self.root).resolve() if self.root is not None else None
        for recent in user.recent_projects:
            root = Path(recent.path).expanduser()
            try:
                if here is not None and root.resolve() == here:
                    continue
            except OSError:
                continue
            for entry in _store_registry(root / ".nerd" / "inputs.sqlite", entity_type):
                found.append((entry, {"kind": "other", "experiment": recent.name or root.name, "path": str(root)}))
        return found

    def assign(self, entity_type: str, value: str, key: str) -> Dict[str, Any]:
        """Point the samples that name ``value`` at a known construct or buffer (a ``key`` of
        :meth:`known_entries`).

        One only another of your experiments has is staged first (a construct
        with its numbering), so the import copies it here (and into the lab).
        """
        if entity_type not in ASSIGNABLE:
            raise NerdUserError("Only a construct or a buffer can be assigned this way.",
                                hint="Type the sequencing run in its column.")
        label = entity_type.replace("_", " ")
        target = next((item for item in self.known_entries(entity_type) if item["key"] == key), None)
        if target is None:
            raise NotFoundError("No %s %r in the draft, this experiment, the lab or your other experiments."
                                % (label, key), hint="Reload the list.")
        column = ASSIGNABLE[entity_type]
        needle = str(value or "").strip().lower()
        uids = [row.uid for row in self.sheet.rows if str(row.get(column) or "").strip().lower() == needle]
        if not uids:
            raise NotFoundError("No sample names %s %r." % (label, value))
        staged = False
        if target["copy"]:
            record = _construct_record(target) if entity_type == "construct" else {
                "disp_name": str(target.get("disp_name") or ""), "name": str(target.get("name") or ""),
                "pH": target.get("ph"), "composition": str(target.get("composition") or "")}
            self.stage(entity_type, record)
            staged = True
        written = self.fill(column, target["ref"], uids)["written"]
        picked = {k: target[k] for k in ("key", "id", "disp_name", "name", "sources")}
        return {"value": value, "ref": target["ref"], "rows": written, "staged": staged,
                "entity_type": entity_type, "entry": picked, entity_type: picked}

    def unstage(self, entity_type: str, value: str) -> Dict[str, Any]:
        """Drop a staged construct, buffer or sequencing run (by the name samples use)."""
        if entity_type not in ENTITY_FIELDS:
            raise NerdUserError("Unknown entity type %r." % entity_type,
                                hint="Unstage a construct, buffer or sequencing_run.")
        if not self.catalog.unstage(entity_type, value):
            raise NotFoundError("No new %s named %r in the draft." % (entity_type.replace("_", " "), value))
        return {"entity_type": entity_type, "value": value}

    def nt_rows(self, sequence: str, copy_from: Optional[str] = None) -> Dict[str, Any]:
        """A construct's numbering for the form: from the sequence's case, or copied from another construct.

        ``copy_from`` names a construct staged in the draft, in the
        experiment or in the lab registry; its site numbers and primer-site
        labels are kept and the bases come from ``sequence`` (same length).
        """
        from nerd.sheetbuilder import export as export_mod

        sequence = re.sub(r"\s+", "", str(sequence or ""))
        if not sequence:
            raise NerdUserError("Enter the construct's sequence first.")
        try:
            if not copy_from:
                return {"nt_rows": export_mod.default_nt_rows(sequence), "source": "case"}
            template, source = self._template_rows(str(copy_from).strip())
            return {"nt_rows": export_mod.copy_nt_row_annotations(sequence, template), "source": source}
        except NerdUserError:
            raise
        except ValueError as exc:
            raise NerdUserError(str(exc)) from None

    def _template_rows(self, name: str) -> Tuple[List[Dict[str, Any]], str]:
        from nerd.inputs import nucleotides as nt

        needle = name.lower()
        for record in self.catalog.staged.get("construct", []):
            if needle in (str(record.get("disp_name", "")).lower(), str(record.get("name", "")).lower()):
                if record.get("nt_rows"):
                    return [dict(row) for row in record["nt_rows"]], "staged"
        found = self.catalog.resolve("construct", name)
        if found.status != "db" or not found.record:
            raise NotFoundError("No construct named %r in the draft, the experiment or the lab registry." % name)
        record = found.record
        rows = self._stored_nt_rows(found.entity_id)
        if rows:
            return rows, "experiment"
        # A lab registry entry: its own numbering (sites, regions), else the sequence's case.
        own = bool(record.get("sites") or record.get("regions"))
        expanded = nt.expand(str(record.get("sequence") or ""), record.get("sites"), record.get("regions"))
        return ([{"site": site, "base": base, "base_region": region} for site, base, region in expanded],
                "lab" if own else "case")

    def _stored_nt_rows(self, construct_id: Any) -> List[Dict[str, Any]]:
        from nerd.store.connect import open_store

        store = Path(self.project_config.inputs_store) if self.project_config is not None else None
        if construct_id is None or store is None or not store.is_file():
            return []
        conn = open_store(store, "inputs", read_only=True)
        try:
            return [{"site": row[0], "base": row[1], "base_region": row[2]} for row in conn.execute(
                "SELECT site, base, base_region FROM nucleotides WHERE construct_id = ? ORDER BY site",
                (str(construct_id),))]
        finally:
            conn.close()

    def update(self, *, label: Optional[str] = None, patterns: Optional[Sequence[str]] = None,
               label_template: Optional[str] = None, rows: Optional[Sequence[Mapping[str, Any]]] = None,
               staged: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
               groups: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
        """Replace parts of the draft; what is not given stays.

        * ``rows``: the sheet becomes these rows, in this order. A row names
          its ``uid`` (a new row leaves it out) and the ``values`` to set; a
          value that differs from the cell is typed by hand (origin
          ``manual``, which later fills leave alone). Rows left out are
          deleted.
        * ``staged``: the staged constructs, buffers or sequencing runs of
          each type given, checked as :meth:`stage` checks them.
        * ``groups``: ``{key_id, label}`` for groups to relabel.
        * ``patterns`` are kept (apply them with :meth:`apply_patterns`).
        """
        changed: List[str] = []
        if label is not None:
            if not str(label).strip():
                raise NerdUserError("The import's label cannot be empty.")
            self.label = str(label).strip()
            changed.append("label")
        if patterns is not None:
            self.patterns = [str(item) for item in patterns if str(item or "").strip()]
            changed.append("patterns")
        if label_template is not None:
            self.groups.label_template = str(label_template) or self.groups.label_template
            changed.append("label_template")
        if rows is not None:
            self._replace_rows(rows)
            changed.append("rows")
        if staged is not None:
            for entity_type, records in staged.items():
                if entity_type not in ENTITY_FIELDS:
                    raise NerdUserError("Unknown entity type %r." % entity_type,
                                        hint="Stage a construct, buffer or sequencing_run.")
                previous = list(self.catalog.staged.get(entity_type, []))
                self.catalog.staged[entity_type] = []
                try:
                    for record in records or []:
                        self.stage(entity_type, record)
                except NerdUserError:
                    self.catalog.staged[entity_type] = previous
                    raise
            changed.append("staged")
        if groups is not None:
            for edit in groups:
                self._relabel(str(edit.get("key_id") or ""), str(edit.get("label") or ""))
            self.groups.apply(self.sheet, write_times=False)
            changed.append("groups")
        return {"changed": changed}

    def _replace_rows(self, edits: Sequence[Mapping[str, Any]]) -> None:
        new_rows: List[Row] = []
        seen: set = set()
        for edit in edits:
            values = dict(edit.get("values") or {})
            unknown = [key for key in values if key not in ALL_COLUMNS]
            if unknown:
                raise NerdUserError("Unknown sheet column %s." % ", ".join(repr(key) for key in unknown),
                                    hint="Sheet columns: %s." % ", ".join(ALL_COLUMNS))
            uid = edit.get("uid")
            if uid is None:
                row = Row(uid=self.sheet.new_uid())
                for column in SAMPLE_COLUMNS:
                    row.values[column], row.origins[column] = "", ""
                row.values["fq_source"], row.origins["fq_source"] = LOCAL, FASTQ
                for column, value in values.items():
                    if _text(value):
                        row.set(column, value, MANUAL, force=True)
            else:
                row = self.sheet.by_uid(int(uid))
                if row is None:
                    raise NotFoundError("The draft has no row %s." % uid,
                                        hint="Reload the draft; the rows may have changed.")
                if row.uid in seen:
                    raise NerdUserError("Row %s is listed twice." % uid)
                for column, value in values.items():
                    if _text(row.get(column)) != _text(value):
                        row.set(column, value, MANUAL, force=True)
            seen.add(row.uid)
            new_rows.append(row)
        self.sheet.rows = new_rows

    def _relabel(self, key_id: str, label: str) -> None:
        group = next((item for item in self.groups.groups if item.key_id == key_id), None)
        if group is None:
            raise NotFoundError("The draft has no reaction group %s." % key_id,
                                hint="Find the groups again; they follow the sheet.")
        label = label.strip()
        if not label:
            raise NerdUserError("A reaction group needs a label.")
        if any(item.label == label for item in self.groups.groups if item is not group):
            raise NerdUserError("Another reaction group is already called %s." % label,
                                hint="Labels must be unique in the experiment.")
        group.label = label

    # -- step 4: groups ------------------------------------------------------

    def find_groups(self, *, label_template: Optional[str] = None, relabel: bool = False) -> Dict[str, Any]:
        """Find the time courses (one per construct, buffer, temperature and replicate) and label them.

        Groups keep their labels and ladders when found again; ``relabel``
        labels every group afresh from ``label_template``
        (``{temperature}_{n}`` by default). Rows get their group's label and,
        where the group has a ladder, their reaction time.
        """
        if label_template:
            self.groups.label_template = str(label_template)
        if relabel:
            for group in self.groups.groups:
                group.label = ""
        derived = self.groups.derive(self.sheet)
        applied = self.groups.apply(self.sheet)
        return dict(derived, **applied)

    def _group(self, label: str):
        group = next((item for item in self.groups.groups if item.label == label or item.key_id == label), None)
        if group is None:
            raise NotFoundError("The draft has no reaction group %s." % label,
                                hint="Find the groups first, or reload the draft.")
        return group

    def set_ladder(self, label: str, *, ladder: Optional[str] = None, points: Optional[Sequence[float]] = None,
                   text: Optional[str] = None, name: Optional[str] = None) -> Dict[str, Any]:
        """Give group ``label`` its reaction times: a saved ladder by name, ``points`` (s) or pasted ``text``.

        With none of them the group's ladder is cleared. Its rows then get the
        time of their time point (tp1 is the first time, ...).
        """
        group = self._group(label)
        if ladder is not None:
            saved = next((item for item in list_ladders()["ladders"] if item["name"] == ladder), None)
            if saved is None:
                raise NotFoundError("There is no saved time ladder called %s." % ladder,
                                    hint="Save it first, or give the times.")
            values, title = list(saved["points_s"]), saved["name"]
        elif points is not None or text is not None:
            values = _points(points, text)
            title = name or group.label or "ladder"
        else:
            group.ladder_id = None
            for row in self.groups.members(self.sheet).get(group.key_id, []):
                if row.origin("reaction_time") == GROUP:
                    row.values["reaction_time"], row.origins["reaction_time"] = "", ""
            return dict(self.groups.apply(self.sheet), ladder=None)
        found = next((item for item in self.groups.ladders.values()
                      if item.points == values and item.name == title), None)
        if found is None:
            found = self.groups.new_ladder(title, values)
        group.ladder_id = found.id
        applied = self.groups.apply(self.sheet)
        return dict(applied, ladder={"name": found.name, "points_s": list(found.points)})

    # -- step 5: check, import, write ---------------------------------------

    def validation(self, *, limit: Optional[int] = 300) -> Dict[str, Any]:
        """The sheet checked as ``nerd create`` would (sheetbuilder.validate)."""
        from nerd.sheetbuilder.validate import validate

        if not self.sheet.rows:
            return {"ok": False, "error_count": 0, "warning_count": 0, "by_code": {}, "resolution_queue": [],
                    "issues": [], "truncated": False}
        executors = getattr(self.project_config, "executors", None) or {}
        return validate(self.sheet, self.catalog, project_dir=str(self.root) if self.root else None,
                        executors=dict(executors), issue_limit=limit)

    def check(self) -> Dict[str, Any]:
        """The checklist: ``checks`` is ``[{step, ok, message}]`` for source, names, details and groups.

        Also ``ok`` (every step), ``errors`` and ``warnings`` (every issue,
        each with its ``step``) and ``summary`` (what would be imported).
        """
        report = self.validation(limit=None)
        issues = [dict(item, step=_step_of(item)) for item in report["issues"]]
        # New constructs and buffers that clash with the lab registry or the experiment.
        try:
            registry = self.registry_plan()
        except NerdUserError:  # not the owner, or nothing to plan: the import will say
            registry = {"errors": [], "entries": []}
        issues += [{"severity": "error", "code": item.get("code") or "registry_conflict", "column": None,
                    "row_uid": None, "message": re.sub(r"^\w+ row \d+: ", "", str(item["line"])),
                    "hint": item.get("hint"), "step": "details"} for item in registry["errors"]]
        errors = [item for item in issues if item["severity"] == "error"]
        checks = [self._check_source(errors), self._check_names(), self._check_details(errors),
                  self._check_groups(errors)]
        rows = self.sheet.rows
        summary = {
            "samples": len(rows),
            "reaction_groups": sorted(self.sheet.distinct("reaction_group")),
            "constructs": self.sheet.distinct("construct"), "buffers": self.sheet.distinct("buffer"),
            "probes": self.sheet.distinct("probe"), "sequencing_runs": self.sheet.distinct("sequencing_run_name"),
            "source": _source_name(self.fq_source),
        }
        return {"revision": self.revision, "ok": all(item["ok"] for item in checks) and not errors,
                "checks": checks, "errors": errors,
                "warnings": [item for item in issues if item["severity"] != "error"], "summary": summary}

    def _check_source(self, errors: List[Dict[str, Any]]) -> Dict[str, Any]:
        rows = self.sheet.rows
        if not rows:
            return _step("source", False, "No FASTQ folder listed yet.")
        mine = [item for item in errors if item["step"] == "source"]
        where = " on %s" % _source_name(self.fq_source) if self.fq_source != LOCAL else ""
        if mine:
            no_reads = len({item["row_uid"] for item in mine
                            if item["code"] == "missing_required" and item["column"] in ("r1_file", "r2_file")})
            if no_reads:
                return _step("source", False, "%d row%s have no FASTQ files." % (no_reads, _s(no_reads)))
            return _step("source", False, _first_messages(mine))
        return _step("source", True, "%d FASTQ pair%s listed%s." % (len(rows), _s(len(rows)), where))

    def _check_names(self) -> Dict[str, Any]:
        rows = self.sheet.rows
        if not rows:
            return _step("names", False, "Names not read yet.")
        unread = [row for row in rows if row.unmatched]
        if unread:
            return _step("names", False, "%d name%s don't match a pattern, e.g. %s." % (
                len(unread), _s(len(unread)), unread[0].get("sample_name")))
        if not self.patterns:
            if all(_text(row.get(column)) for row in rows for column in NAME_COLUMNS):
                return _step("names", True, "Names not read; their columns are filled.")
            return _step("names", False, "Names not read yet.")
        return _step("names", True, "Every name read (%d pattern%s)." % (len(self.patterns), _s(len(self.patterns))))

    def _check_details(self, errors: List[Dict[str, Any]]) -> Dict[str, Any]:
        mine = [item for item in errors if item["step"] == "details"]
        if not self.sheet.rows:
            return _step("details", False, "No rows yet.")
        if not mine:
            return _step("details", True, "Every column filled, every value known.")
        parts: List[str] = []
        empty: Dict[str, set] = {}
        for item in mine:
            if item["code"] == "missing_required":
                empty.setdefault(item["column"], set()).add(item["row_uid"])
        for column, uids in empty.items():
            parts.append("%s is empty in %d row%s" % (column, len(uids), _s(len(uids))))
        for item in mine:
            if item["code"] == "unresolved_entity":
                parts.append("%s %r isn't in the experiment or the lab registry" % (item["column"], item["value"]))
        others = [item for item in mine if item["code"] not in ("missing_required", "unresolved_entity")]
        if others:
            parts.append(_first_messages(others))
        return _step("details", False, "; ".join(parts) + ".")

    def _check_groups(self, errors: List[Dict[str, Any]]) -> Dict[str, Any]:
        rows = self.sheet.rows
        if not rows:
            return _step("groups", False, "Reaction groups not found yet.")
        summary = self.groups.summary(self.sheet) if self.groups.groups else []
        labels = self.sheet.distinct("reaction_group")
        if not summary and not labels:
            return _step("groups", False, "Reaction groups not found yet.")
        need = [entry["label"] for entry in summary if entry["needs_ladder"] or entry["ladder_too_short"]]
        if need:
            return _step("groups", False, "%d group%s need reaction times: %s." % (
                len(need), _s(len(need)), ", ".join(need[:6]) + (" ..." if len(need) > 6 else "")))
        mine = [item for item in errors if item["step"] == "groups"]
        if mine:
            untimed = len({item["row_uid"] for item in mine if item["column"] == "reaction_time"})
            if untimed:
                return _step("groups", False, "%d row%s have no reaction time." % (untimed, _s(untimed)))
            return _step("groups", False, _first_messages(mine))
        count = len(labels)
        return _step("groups", True, "%d reaction group%s, every time point has a time." % (count, _s(count)))

    def _sheet_for_file(self, sheet_path: Path) -> Sheet:
        """The sheet as written to ``sheet_path``: a local absolute fq_dir becomes relative to it."""
        sheet = Sheet.from_dict(copy.deepcopy(self.sheet.to_dict()))
        for row in sheet.rows:
            folder = _text(row.get("fq_dir"))
            if folder and _text(row.get("fq_source") or LOCAL) == LOCAL and Path(folder).is_absolute():
                try:
                    row.values["fq_dir"] = Path(os.path.relpath(folder, sheet_path.parent)).as_posix()
                except ValueError:  # another drive (Windows)
                    pass
        return sheet

    def _staged_constructs(self, records: Optional[Sequence[Mapping[str, Any]]] = None
                           ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """(the staged constructs as import rows, errors): nt_rows become sites and regions."""
        from nerd.inputs import nucleotides as nt

        rows: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        if records is None:
            records = self.catalog.staged.get("construct", [])
        for index, record in enumerate(records, start=1):
            entry = {key: value for key, value in record.items() if key != "nt_rows"}
            numbering = record.get("nt_rows") or []
            if numbering:
                try:
                    found = [(int(item["site"]), str(item["base"]).strip().upper().replace("T", "U"),
                              str(item["base_region"]).strip()) for item in numbering]
                    nt.check_against_sequence(found, str(record.get("sequence") or ""))
                    entry["sites"], entry["regions"] = nt.compact(found)
                except (KeyError, TypeError, ValueError) as exc:
                    message = str(exc) if not isinstance(exc, KeyError) else "nt_rows need site, base and base_region."
                    errors.append({"source": "draft", "severity": "error", "code": "bad_nt_info", "rows": [index],
                                   "column": "nt_info", "section": "constructs",
                                   "line": "constructs row %d: construct %s: %s" % (index, record.get("name"), message),
                                   "hint": "Fix the construct's numbering, or its sequence."})
            rows.append(dict(entry, row=index))
        return rows, errors

    def _create_request(self):
        """The import as one create request: staged entities and samples, in one transaction.

        Returns (the request, errors in the staged entities).
        """
        from nerd.inputs.sheets import inputs_from_sheet
        from nerd.services import inputs as inputs_service
        from nerd.utils.config import LoadedConfig

        sheet_path = Path(self.root) / SAMPLES_SHEET
        sections: Dict[str, List[Dict[str, Any]]] = {}
        constructs, errors = self._staged_constructs()
        if constructs:
            sections["constructs"] = constructs
        for entity_type, section in (("buffer", "buffers"), ("sequencing_run", "sequencing_runs")):
            records = [dict(record, row=index)
                       for index, record in enumerate(self.catalog.staged.get(entity_type, []), start=1)]
            if records:
                sections[section] = records
        samples = inputs_from_sheet(self.sheet, sheet_path)["samples"]
        if samples:
            sections["samples"] = samples
        if not sections:
            raise NerdUserError("The draft has nothing to import.", hint="List the FASTQ folder first.")
        data = {"run": {"label": self.label}, "create": copy.deepcopy(sections)}
        # Built in memory: the source path only places the config (the
        # experiment, the path rule); nothing reads it.
        config = LoadedConfig(data, Path(self.root) / ".nerd" / "sample-draft.yaml")
        request = inputs_service._check("samples", config, self.root)
        request.task_kwargs = {"inputs": sections, "origin": sheet_path}
        return request, errors

    def registry_plan(self, staged: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None
                      ) -> Dict[str, Any]:
        """Check new constructs, buffers and sequencing runs against the lab registry and the experiment.

        A dry run of the import's registry part (the same check the import
        makes, :class:`nerd.inputs.registry.RegistryView`): a construct's ID
        comes from its sequence and a buffer's from its name, so one already
        registered with other content (another name, pH, composition or site
        numbering) is a conflict. ``staged`` defaults to the draft's.

        Returns ``errors`` (each with a ``line`` and ``hint``) and ``entries``
        (``{kind, id, name, status}``; status ``added_to_lab`` for a new
        entry the import adds to the lab, ``copied`` for one the lab already
        has identically, ``unchanged`` for one the experiment has, and
        ``experiment_only`` when no lab is joined).
        """
        from nerd.services import inputs as inputs_service
        from nerd.utils.config import LoadedConfig

        staged = self.catalog.staged if staged is None else staged
        sections: Dict[str, List[Dict[str, Any]]] = {}
        constructs, errors = self._staged_constructs(staged.get("construct") or [])
        if errors:
            return {"errors": errors, "entries": []}
        if constructs:
            sections["constructs"] = constructs
        for entity_type, section in (("buffer", "buffers"), ("sequencing_run", "sequencing_runs")):
            records = [dict(record, row=index) for index, record in enumerate(staged.get(entity_type) or [], start=1)]
            if records:
                sections[section] = records
        if not sections:
            return {"errors": [], "entries": []}
        data = {"run": {"label": self.label}, "create": copy.deepcopy(sections)}
        config = LoadedConfig(data, Path(self.root) / ".nerd" / "sample-draft.yaml")
        request = inputs_service._check("samples", config, self.root)
        request.task_kwargs = {"inputs": sections, "origin": Path(self.root) / SAMPLES_SHEET}
        planned = inputs_service.run_create(request, project=self.root, dry_run=True)
        plan = planned.plan or {}
        return {"errors": [item for item in _import_issues(plan) if item["severity"] == "error"],
                "entries": list((plan.get("inputs") or {}).get("registry") or [])}

    def import_samples(self, *, person: Optional[str] = None, dry_run: bool = False) -> Dict[str, Any]:
        """Import the draft into the experiment, all or nothing (the owner only).

        The sheet is checked first, then the import is planned (a dry run of
        the create task); any error in either is returned and nothing is
        written, not even a task record. Only then does the create task run,
        writing the staged constructs, buffers and sequencing runs and every
        sample and reaction group in one transaction: if it fails part way
        (the store changed meanwhile), nothing of it is kept and only the
        failed task's record remains.

        Returns ``ok``, ``status`` (completed, cached, invalid, failed or
        dry_run), ``task_id``, ``counts`` (rows added, by table),
        ``errors`` and ``warnings`` (each with a ``line`` to show).
        """
        from nerd.inputs.issues import added_counts
        from nerd.services.inputs import run_create

        require_owner(self.project_config, person)
        report = self.validation(limit=None)
        draft_errors = [_draft_issue(item) for item in report["issues"] if item["severity"] == "error"]
        if draft_errors:
            return _imported(False, "invalid", errors=draft_errors)
        request, staged_errors = self._create_request()
        if staged_errors:
            return _imported(False, "invalid", errors=staged_errors)
        planned = run_create(request, project=self.root, person=person, dry_run=True)
        plan = planned.plan or {}
        issues = _import_issues(plan)
        errors = [item for item in issues if item["severity"] == "error"]
        warnings = [item for item in issues if item["severity"] != "error"]
        counts = added_counts((plan.get("inputs") or {}).get("counts") or {})
        if errors:
            return _imported(False, "invalid", errors=errors, warnings=warnings)
        if dry_run:
            return _imported(True, "dry_run", counts=counts, warnings=warnings)
        try:
            outcome = run_create(request, project=self.root, person=person)
        except NerdUserError:
            raise
        except Exception as exc:  # the task recorded its failure, and its transaction kept nothing
            return _imported(False, "failed", errors=[{
                "source": "import", "severity": "error", "code": "failed", "rows": [], "column": None,
                "line": "The import failed: %s" % (str(exc) or type(exc).__name__),
                "hint": "Nothing was imported. Fix the cause and import again."}])
        summary = outcome.summary
        metrics = (getattr(summary, "metrics", None) or {}) if summary is not None else {}
        report_dict = metrics.get("inputs") or {}
        issues = _import_issues({"inputs": report_dict, "derived_samples": metrics.get("derived_samples")})
        errors = [item for item in issues if item["severity"] == "error"]
        warnings = [item for item in issues if item["severity"] != "error"]
        ok = outcome.status in ("completed", "completed_with_warnings", "cached")
        if not ok and not errors:
            errors = [{"source": "import", "severity": "error", "code": "failed", "rows": [], "column": None,
                       "line": getattr(summary, "message", None) or "The create task failed.", "hint": None}]
        counts = added_counts(report_dict.get("counts") or {}) if ok else {}
        result = _imported(ok, outcome.status, task_id=outcome.task_id, counts=counts, errors=errors,
                           warnings=warnings)
        result["added_to_lab"] = [{"kind": item["kind"], "id": item["id"], "name": item["name"]}
                                  for item in report_dict.get("registry") or []
                                  if item.get("status") == "added_to_lab"] if ok else []
        if ok:
            from nerd.settings.user import utc_now

            self.last_import = {"at": utc_now(), "task_id": outcome.task_id, "status": outcome.status,
                                "counts": counts}
            self.refresh_catalog()
        return result

    def write_config(self, *, csv: bool = False, ignore_errors: bool = False,
                     person: Optional[str] = None) -> Dict[str, Any]:
        """Write the create configs and sheets ``nerd create samples`` imports (the owner only).

        ``configs/create_meta.yaml`` holds the staged constructs, buffers and
        sequencing runs (``csv`` writes them as CSV sheets instead) and
        ``configs/to_import/probing_samples.csv`` the samples, with a local
        FASTQ folder written relative to the sheet. Refused while the sheet
        has errors, unless ``ignore_errors``. Returns ``paths`` (every file
        written), ``configs`` (to import, in order) and ``commands``.
        """
        from nerd.sheetbuilder import export as export_mod

        require_owner(self.project_config, person)
        if not ignore_errors:
            report = self.validation(limit=None)
            if not report["ok"]:
                count = report["error_count"]
                raise NerdUserError("%d problem%s still need fixing before the config files are written."
                                    % (count, _s(count)), hint="`check` lists them; fix them, or write anyway.")
        sheet = self._sheet_for_file(Path(self.root) / SAMPLES_SHEET)
        result = export_mod.export(sheet, self.catalog, str(self.root), self.label,
                                   mode=export_mod.CSV_ONLY if csv else export_mod.HYBRID,
                                   project_config=self.project_config)
        self.last_export = result
        return {"paths": list(result["written"]), "configs": list(result["configs"]),
                "commands": list(result["commands"]), "mode": result["mode"],
                "sample_count": result["sample_count"], "entity_counts": dict(result["entity_counts"])}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _construct_record(content: Mapping[str, Any]) -> Dict[str, Any]:
    """A construct in the registry's form (sites, regions) as the record :meth:`Draft.stage` takes."""
    from nerd.inputs import nucleotides as nt

    sequence = re.sub(r"\s+", "", str(content.get("sequence") or ""))
    record = {"disp_name": str(content.get("disp_name") or content.get("name") or ""),
              "family": str(content.get("family") or ""), "name": str(content.get("name") or ""),
              "version": str(content.get("version") or ""), "sequence": sequence}
    if content.get("sites") or content.get("regions"):
        try:
            rows = nt.expand(sequence, content.get("sites"), content.get("regions"))
        except ValueError as exc:
            raise NerdUserError("construct %s: %s" % (record["name"], exc)) from None
        record["nt_rows"] = [{"site": site, "base": base, "base_region": region} for site, base, region in rows]
    return record


#: What :meth:`Draft.assign` takes, and the sheet column it fills.
ASSIGNABLE: Dict[str, str] = {"construct": "construct", "buffer": "buffer"}


def _store_registry(store: Optional[Path], entity_type: str) -> List[Any]:
    """The constructs or buffers of an inputs store, read only; none when it is missing or unreadable."""
    from nerd.inputs.registry import store_entries
    from nerd.store.connect import open_store

    if store is None or not store.is_file():
        return []
    try:
        conn = open_store(store, "inputs", read_only=True)
    except Exception as exc:  # another nerd version's store, a locked file: leave it out
        log.debug("Could not read %s: %s", store, exc)
        return []
    try:
        return [entry for entry in store_entries(conn) if entry.kind == entity_type]
    except Exception as exc:
        log.debug("Could not read %ss from %s: %s", entity_type, store, exc)
        return []
    finally:
        conn.close()


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _s(count: int) -> str:
    return "" if count == 1 else "s"


def _step(step: str, ok: bool, message: str) -> Dict[str, Any]:
    return {"step": step, "ok": ok, "message": message}


def _first_messages(items: Sequence[Mapping[str, Any]], limit: int = 2) -> str:
    messages = list(dict.fromkeys(str(item["message"]).rstrip(".") for item in items))
    more = len(messages) - limit
    return "; ".join(messages[:limit]) + (" (and %d more)" % more if more > 0 else "") + "."


def _step_of(issue: Mapping[str, Any]) -> str:
    column = issue.get("column")
    if issue.get("code") in ("missing_fq_dir", "missing_fastq", "invalid_fq_source", "duplicate_sample_name",
                             "remote_fq_dir", "sra_placeholder", "empty_sheet"):
        return "source"
    if column in SOURCE_COLUMNS:
        return "source"
    if column in GROUP_COLUMNS or issue.get("code") == "varies_conflict":
        return "groups"
    return "details"


def _source_name(fq_source: str) -> str:
    """``local``, or the executor name of ``remote_hpc:<name>``."""
    try:
        return remote_alias(fq_source) or LOCAL
    except FastqSourceError:
        return str(fq_source)


def _column(column: str) -> str:
    from nerd.samples.check import sheet_column
    from nerd.specs.base import suggest

    name = sheet_column(str(column or ""))
    if name is None or name not in ALL_COLUMNS:
        raise NerdUserError("Unknown sheet column %r.%s" % (column, suggest(str(column), ALL_COLUMNS)),
                            hint="Sheet columns: %s." % ", ".join(ALL_COLUMNS))
    return name


def _points(points: Optional[Sequence[Any]], text: Optional[str]) -> List[float]:
    if points is not None:
        try:
            values = [float(item) for item in points]
        except (TypeError, ValueError):
            raise NerdUserError("A time ladder's points are seconds (numbers).") from None
    else:
        values = parse_ladder_text(text or "")
    if not values:
        raise NerdUserError("No times found.", hint="Separate them with commas, tabs or newlines; bare numbers "
                                                     "are seconds, or add a unit like 5min or 1h.")
    if any(value < 0 for value in values):
        raise NerdUserError("Reaction times cannot be negative.")
    return values


def _draft_issue(item: Mapping[str, Any]) -> Dict[str, Any]:
    """A sheet issue (sheetbuilder.validate) as an import error."""
    where = []
    if item.get("row_uid") is not None:
        where.append("row %s" % item["row_uid"])
    if item.get("column"):
        where.append(str(item["column"]))
    line = "%s: %s" % (", ".join(where), item["message"]) if where else str(item["message"])
    return {"source": "draft", "severity": item["severity"], "code": item["code"],
            "rows": [item["row_uid"]] if item.get("row_uid") is not None else [],
            "column": item.get("column"), "line": line, "hint": None}


def _import_issues(plan: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The create task's issues (its dry-run plan or its metrics), each with a line to show."""
    from nerd.inputs.issues import Issue

    found: List[Dict[str, Any]] = []
    for key in ("inputs", "derived_samples"):
        report = plan.get(key) or {}
        for item in report.get("issues") or []:
            try:
                line = Issue(**item).line()
            except TypeError:
                line = str(item.get("message"))
            found.append({"source": "import", "severity": item.get("severity"), "code": item.get("code"),
                          "rows": list(item.get("rows") or []), "column": item.get("field"),
                          "section": item.get("section"), "line": line, "hint": item.get("hint")})
    return found


def _imported(ok: bool, status: str, *, task_id: Optional[str] = None, counts: Optional[Dict[str, int]] = None,
              errors: Sequence[Mapping[str, Any]] = (), warnings: Sequence[Mapping[str, Any]] = ()
              ) -> Dict[str, Any]:
    return {"ok": ok, "status": status, "task_id": task_id, "counts": dict(counts or {}),
            "errors": [dict(item) for item in errors], "warnings": [dict(item) for item in warnings]}


# ---------------------------------------------------------------------------
# The file, its lock, and who may change it
# ---------------------------------------------------------------------------

def _candidates(root: Path) -> List[Path]:
    return [Path(root) / ".nerd" / DRAFT_FILENAME, Path(root) / LEGACY_DRAFT_FILENAME]


def _read_payload(root: Path) -> Optional[Dict[str, Any]]:
    path = next((item for item in _candidates(root) if item.is_file()), None)
    if path is None:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


def _file_revision(root: Path) -> int:
    payload = _read_payload(root)
    if payload is None or int(payload.get("version", 1)) not in (3, DRAFT_VERSION):
        return 0
    return int(payload.get("revision") or 0)


@contextmanager
def _locked(root: Path) -> Iterator[None]:
    """Hold the draft's lock (an exclusive flock where the system has one)."""
    folder = Path(root) / ".nerd"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows
        fcntl = None  # type: ignore[assignment]
    with open(folder / LOCK_FILENAME, "a+") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _write(draft: Draft, person: Optional[str]) -> int:
    """Write ``draft`` as the next revision (the caller holds the lock)."""
    from nerd.settings.tomlio import atomic_write_text
    from nerd.settings.user import utc_now

    draft.revision += 1
    draft.updated_at = utc_now()
    draft.updated_by = _person(person)
    atomic_write_text(draft.path, json.dumps(draft.payload(), indent=2, default=str))
    return draft.revision


def _stale(revision: Optional[int], current: int) -> ConflictError:
    return ConflictError("The sample draft changed since revision %s; it is at revision %d now." % (revision, current),
                         hint="Reload the draft to see the change, then make yours again.")


def _person(person: Optional[str]) -> str:
    if person:
        return str(person)
    from nerd.settings.services import current_person

    return current_person()


def who(project_config: Any, person: Optional[str] = None) -> Dict[str, Any]:
    """``{owner, person, is_owner}`` (NetIDs) for ``person`` (default: you) in the experiment."""
    from nerd.steps.stores import netid_of
    from nerd.tasks.session import open_session

    try:
        session = open_session(project_config=project_config, person=person)
    except NerdUserError:
        return {"owner": getattr(project_config, "owner", None), "person": _person(person), "is_owner": False}
    with session:
        return {"owner": netid_of(session.owner), "person": netid_of(session.person),
                "is_owner": session.is_owner}


def require_owner(project_config: Any, person: Optional[str] = None) -> None:
    """Raise NotOwnerError unless ``person`` (default: you) owns the experiment."""
    found = who(project_config, person)
    if not found["is_owner"]:
        raise NotOwnerError(
            "Only the experiment owner (%s) can change its sample draft; you are %s." % (
                found["owner"] or "unknown", found["person"]),
            hint="You can read the draft; ask %s to change or import it." % (found["owner"] or "the owner"))


# ---------------------------------------------------------------------------
# The draft as JSON
# ---------------------------------------------------------------------------

def view(draft: Draft, *, person: Optional[str] = None) -> Dict[str, Any]:
    """The draft as the API returns it (see the module docstring for each part)."""
    cfg = draft.project_config
    found = who(cfg, person)
    rows = draft.sheet.rows
    resolution: Dict[str, Dict[str, str]] = {}
    for column, entity_type in ENTITY_COLUMNS.items():
        values = draft.sheet.distinct(column)
        if values:
            resolution[column] = draft.catalog.resolve_many(entity_type, values)
    position = {pattern: index for index, pattern in reversed(list(enumerate(draft.patterns)))}
    return {
        "experiment": getattr(cfg, "project_uuid", None), "experiment_name": getattr(cfg, "name", None),
        "owner": found["owner"], "can_edit": found["is_owner"],
        "revision": draft.revision, "updated_at": draft.updated_at, "updated_by": draft.updated_by,
        "label": draft.label, "source": _source_name(draft.fq_source), "fq_source": draft.fq_source,
        "fq_dir": draft.fq_dir, "patterns": list(draft.patterns), "label_template": draft.groups.label_template,
        "columns": columns_for(rows),
        "rows": [dict(row.to_dict(), pattern=row.pattern, pattern_index=position.get(row.pattern))
                 for row in rows],
        "counts": {"rows": len(rows), "unmatched": sum(1 for row in rows if row.unmatched),
                   "read": sum(1 for row in rows if row.pattern)},
        "staged": {kind: [dict(record) for record in records] for kind, records in draft.catalog.staged.items()},
        "resolution": resolution,
        "groups": group_views(draft),
        "last_import": draft.last_import,
    }


def group_views(draft: Draft) -> List[Dict[str, Any]]:
    """The draft's reaction groups: label, what is fixed, the rows, the time points and the ladder."""
    if not draft.sheet.rows or not draft.groups.groups:
        return []
    by_uid = {row.uid: row for row in draft.sheet.rows}
    found = []
    for entry in draft.groups.summary(draft.sheet):
        varies = sorted({_text(by_uid[uid].get("varies")) for uid in entry["uids"]
                         if uid in by_uid and _text(by_uid[uid].get("varies"))})
        found.append({
            "key_id": entry["key_id"], "label": entry["label"], "varies": varies[0] if len(varies) == 1 else "time",
            "fixed": dict(entry["fields"]), "rows": list(entry["uids"]), "n_rows": entry["row_count"],
            "timepoints": list(entry["timepoints"]),
            "ladder": ({"name": entry["ladder_name"], "points_s": list(entry["ladder_points"])}
                       if entry["ladder_name"] is not None else None),
            "needs_ladder": entry["needs_ladder"], "ladder_too_short": entry["ladder_too_short"],
        })
    return found


# ---------------------------------------------------------------------------
# The module functions: load, check, change, save
# ---------------------------------------------------------------------------

def open_draft(project: ProjectLike = None) -> Draft:
    """The experiment's draft (an empty one when it has none yet); writes nothing."""
    draft = Draft()
    draft.open(find_project(project))
    return draft


@contextmanager
def editing(project: ProjectLike = None, *, revision: Optional[int] = None,
            person: Optional[str] = None) -> Iterator[Draft]:
    """Load the draft to change it, and save it as the next revision when the block succeeds.

    Only the owner may; ``revision`` (when given) must be the draft's
    current one. An error in the block saves nothing.
    """
    cfg = find_project(project)
    require_owner(cfg, person)
    draft = Draft()
    with _locked(Path(cfg.root)):
        draft.open(cfg)
        if revision is not None and int(revision) != draft.revision:
            raise _stale(revision, draft.revision)
        yield draft
        _write(draft, person)


def _changed(project: ProjectLike, revision: Optional[int], person: Optional[str], action,
             *, key: str = "result") -> Dict[str, Any]:
    with editing(project, revision=revision, person=person) as draft:
        result = action(draft)
    return {key: result, "draft": view(draft, person=person)}


def get(project: ProjectLike = None, *, person: Optional[str] = None) -> Dict[str, Any]:
    """The draft, with its ``revision`` (anyone may read it)."""
    return view(open_draft(project), person=person)


def update(project: ProjectLike = None, *, revision: Optional[int], person: Optional[str] = None,
           **changes: Any) -> Dict[str, Any]:
    """:meth:`Draft.update` (label, patterns, label_template, rows, staged, groups), then save."""
    return _changed(project, revision, person, lambda draft: draft.update(**changes))


def list_fastqs(project: ProjectLike = None, *, revision: Optional[int], person: Optional[str] = None,
                runner_factory: Any = None, **source: Any) -> Dict[str, Any]:
    """:meth:`Draft.list_fastqs` (source and dir, or listing, or names; replace), then save."""
    return _changed(project, revision, person,
                    lambda draft: draft.list_fastqs(runner_factory=runner_factory, **source))


def preview_patterns(project: ProjectLike = None, patterns: Optional[Sequence[str]] = None, *,
                     limit: Optional[int] = None) -> Dict[str, Any]:
    """:meth:`Draft.preview_patterns`; changes nothing (anyone may)."""
    draft = open_draft(project)
    return dict(draft.preview_patterns(patterns, limit=limit), revision=draft.revision)


def apply_patterns(project: ProjectLike = None, patterns: Sequence[str] = (), *, force: bool = False,
                   rows: Optional[Sequence[int]] = None, revision: Optional[int],
                   person: Optional[str] = None) -> Dict[str, Any]:
    """:meth:`Draft.apply_patterns`, then save."""
    return _changed(project, revision, person,
                    lambda draft: draft.apply_patterns(patterns, force=force, rows=rows))


def suggest_pattern(project: ProjectLike = None, *, name: Optional[str] = None,
                    patterns: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """:meth:`Draft.suggest_pattern`; changes nothing (anyone may)."""
    draft = open_draft(project)
    return dict(draft.suggest_pattern(name, patterns), revision=draft.revision)


def fill(project: ProjectLike = None, *, column: str, value: Any, rows: Optional[Sequence[int]] = None,
         revision: Optional[int], person: Optional[str] = None) -> Dict[str, Any]:
    """:meth:`Draft.fill`, then save."""
    return _changed(project, revision, person, lambda draft: draft.fill(column, value, rows))


def stage(project: ProjectLike = None, *, entity_type: str, record: Mapping[str, Any],
          nt_rows: Optional[Sequence[Mapping[str, Any]]] = None, revision: Optional[int],
          person: Optional[str] = None) -> Dict[str, Any]:
    """:meth:`Draft.stage` (a new construct, buffer or sequencing run), then save."""
    return _changed(project, revision, person, lambda draft: draft.stage(entity_type, record, nt_rows))


def stage_files(project: ProjectLike = None, *, paths: Sequence[Any], revision: Optional[int],
                person: Optional[str] = None) -> Dict[str, Any]:
    """:meth:`Draft.stage_files` (entry files or folders of them), then save."""
    return _changed(project, revision, person, lambda draft: draft.stage_files(paths))


def known_constructs(project: ProjectLike = None) -> Dict[str, Any]:
    """:meth:`Draft.known_constructs` (reads only)."""
    return {"constructs": open_draft(project).known_constructs()}


def known_entries(project: ProjectLike = None, *, entity_type: str) -> Dict[str, Any]:
    """:meth:`Draft.known_entries` (reads only)."""
    return {"entries": open_draft(project).known_entries(entity_type)}


def assign(project: ProjectLike = None, *, entity_type: str, value: str, key: str, revision: Optional[int],
           person: Optional[str] = None) -> Dict[str, Any]:
    """:meth:`Draft.assign`, then save."""
    return _changed(project, revision, person, lambda draft: draft.assign(entity_type, value, key))


def unstage(project: ProjectLike = None, *, entity_type: str, value: str, revision: Optional[int],
            person: Optional[str] = None) -> Dict[str, Any]:
    """:meth:`Draft.unstage`, then save."""
    return _changed(project, revision, person, lambda draft: draft.unstage(entity_type, value))


def nt_rows(project: ProjectLike = None, *, sequence: str, copy_from: Optional[str] = None) -> Dict[str, Any]:
    """:meth:`Draft.nt_rows` (reads only)."""
    return open_draft(project).nt_rows(sequence, copy_from)


def entity_fields() -> Dict[str, Any]:
    """The fields the New construct, buffer and sequencing run forms ask for, and which one samples name."""
    from nerd.sheetbuilder.catalog import LOOKUP_FIELDS

    return {"fields": copy.deepcopy(ENTITY_FIELDS),
            "lookup": {kind: fields[0] for kind, fields in LOOKUP_FIELDS.items()},
            "columns": {kind: column for column, kind in ENTITY_COLUMNS.items()}}


def find_groups(project: ProjectLike = None, *, label_template: Optional[str] = None, relabel: bool = False,
                revision: Optional[int], person: Optional[str] = None) -> Dict[str, Any]:
    """:meth:`Draft.find_groups`, then save."""
    return _changed(project, revision, person,
                    lambda draft: draft.find_groups(label_template=label_template, relabel=relabel))


def set_ladder(project: ProjectLike = None, label: str = "", *, revision: Optional[int],
               person: Optional[str] = None, **ladder: Any) -> Dict[str, Any]:
    """:meth:`Draft.set_ladder` (ladder, points, text, name), then save."""
    return _changed(project, revision, person, lambda draft: draft.set_ladder(label, **ladder))


def check(project: ProjectLike = None) -> Dict[str, Any]:
    """:meth:`Draft.check`; changes nothing (anyone may)."""
    return open_draft(project).check()


def import_samples(project: ProjectLike = None, *, revision: Optional[int], person: Optional[str] = None,
                   dry_run: bool = False) -> Dict[str, Any]:
    """:meth:`Draft.import_samples`; a successful import is noted in the draft (``last_import``)."""
    cfg = find_project(project)
    require_owner(cfg, person)
    draft = Draft()
    with _locked(Path(cfg.root)):
        draft.open(cfg)
        if revision is not None and int(revision) != draft.revision:
            raise _stale(revision, draft.revision)
        result = draft.import_samples(person=person, dry_run=dry_run)
        if result["ok"] and not dry_run:
            _write(draft, person)
    return dict(result, draft=view(draft, person=person))


def write_config(project: ProjectLike = None, *, csv: bool = False, ignore_errors: bool = False,
                 revision: Optional[int], person: Optional[str] = None) -> Dict[str, Any]:
    """:meth:`Draft.write_config` (the owner only); the draft itself is unchanged."""
    cfg = find_project(project)
    require_owner(cfg, person)
    draft = Draft()
    with _locked(Path(cfg.root)):
        draft.open(cfg)
        if revision is not None and int(revision) != draft.revision:
            raise _stale(revision, draft.revision)
        return dict(draft.write_config(csv=csv, ignore_errors=ignore_errors, person=person),
                    revision=draft.revision)


# ---------------------------------------------------------------------------
# Name tokens: nerd's built-in ones and yours (the user config's [tokens.NAME])
# ---------------------------------------------------------------------------

_TOKEN_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _builtin_tokens() -> Dict[str, TokenSpec]:
    return TokenRegistry.load().all()


def token_view(spec: TokenSpec, source: str) -> Dict[str, Any]:
    """One token as ``nerd samples tokens --json`` lists it, plus its ``match`` and ``source``."""
    return {"token": "[%s]" % spec.name, "name": spec.name, "column": spec.maps_to, "normalize": spec.normalize,
            "scale": spec.scale, "values": dict(spec.value_map), "match": spec.match,
            "description": " ".join((spec.description or "").split()), "source": source}


def list_tokens() -> Dict[str, Any]:
    """Every token a pattern may use; ``source`` is ``builtin``, ``user`` or ``user`` over a built-in."""
    from nerd.settings.user import load_user_config

    builtin = _builtin_tokens()
    mine = load_user_config().tokens
    tokens = [token_view(spec, "builtin") for name, spec in builtin.items() if name not in mine]
    tokens += [dict(token_view(spec_from_fields(name, fields), "user"), replaces_builtin=name in builtin)
               for name, fields in mine.items()]
    return {"tokens": tokens}


def save_token(name: str, *, column: Optional[str] = None, normalize: Optional[str] = None,
               values: Optional[Mapping[str, Any]] = None, scale: Optional[float] = None,
               match: Optional[str] = None, description: str = "") -> Dict[str, Any]:
    """Add (or replace) one of your tokens; one with a built-in token's name replaces it for you."""
    from nerd.settings.user import load_user_config, save_user_config

    name = str(name or "").strip()
    if not _TOKEN_NAME.match(name) or name in WILDCARD_ALIASES:
        raise NerdUserError("A token name is letters, digits and _, starting with a letter; got %r." % name)
    maps_to = _column(column) if column else None
    if normalize not in (None, "", "int", "float", "str"):
        raise NerdUserError("normalize is int, float or str, not %r." % normalize)
    if match:
        try:
            re.compile(match)
        except re.error as exc:
            raise NerdUserError("match %r is not a regular expression: %s." % (match, exc)) from None
    spec = TokenSpec(name=name, match=match or None, maps_to=maps_to, normalize=normalize or None,
                     value_map={str(k).lower(): str(v) for k, v in dict(values or {}).items()},
                     scale=float(scale) if scale is not None else None, description=str(description or ""))
    config = load_user_config()
    config.tokens[name] = spec_fields(spec)
    save_user_config(config)
    return dict(token_view(spec, "user"), replaces_builtin=name in _builtin_tokens())


def delete_token(name: str) -> Dict[str, Any]:
    """Delete one of your tokens. A built-in token cannot be deleted; yours over one gives it back."""
    from nerd.settings.user import load_user_config, save_user_config

    config = load_user_config()
    builtin = _builtin_tokens()
    if name not in config.tokens:
        if name in builtin:
            raise NerdUserError("[%s] is one of nerd's built-in tokens; it cannot be deleted." % name,
                                hint="Add your own token with this name to change what it reads.")
        raise NotFoundError("There is no token [%s]." % name, hint="`nerd samples tokens` lists them.")
    del config.tokens[name]
    save_user_config(config)
    return {"deleted": name, "builtin_restored": name in builtin}


# ---------------------------------------------------------------------------
# Saved time ladders: the lab registry when you have a lab, else your user config
# ---------------------------------------------------------------------------

LADDER_DIR = "ladders"


def _lab() -> Tuple[Optional[Any], Optional[str]]:
    """(the joined lab, or None; a warning when it is joined but cannot be read)."""
    from nerd.settings.errors import SettingsError
    from nerd.settings.lab import load_lab
    from nerd.settings.user import load_user_config

    path = load_user_config().lab_path
    if path is None:
        return None, None
    try:
        return load_lab(path), None
    except SettingsError as exc:
        return None, str(exc)


def _ladder_id(name: str) -> str:
    from nerd import ids

    try:
        return "lad_" + ids.slug(name)
    except ids.IdError:
        raise NerdUserError("A time ladder needs a name.") from None


def _lab_ladders(lab_root: Path) -> List[Dict[str, Any]]:
    import yaml

    folder = Path(lab_root) / "registry" / LADDER_DIR
    found = []
    for path in sorted(folder.glob("lad_*.yaml")) if folder.is_dir() else []:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            points = [float(item) for item in data.get("points_s") or []]
        except (OSError, ValueError, TypeError, yaml.YAMLError):
            continue
        if data.get("name") and points:
            found.append({"name": str(data["name"]), "points_s": points, "source": "lab", "path": str(path),
                          "added_by": data.get("added_by"), "added_at": data.get("added_at")})
    return found


def list_ladders() -> Dict[str, Any]:
    """The saved time ladders: the lab's (when you have one) and the ones in your user config.

    ``saves_to`` says where :func:`save_ladder` puts a new one (``lab`` or
    ``user``); ``warning`` is set when your lab cannot be read.
    """
    from nerd.settings.user import load_user_config

    lab, warning = _lab()
    ladders = _lab_ladders(lab.root) if lab is not None else []
    ladders += [{"name": item["name"], "points_s": list(item["points_s"]), "source": "user", "path": None,
                 "added_by": None, "added_at": item.get("saved_at")} for item in load_user_config().ladders]
    return {"ladders": ladders, "saves_to": "lab" if lab is not None else "user",
            "lab": lab.name if lab is not None else None, "warning": warning}


def save_ladder(name: str, *, points: Optional[Sequence[float]] = None, text: Optional[str] = None,
                person: Optional[str] = None) -> Dict[str, Any]:
    """Save a time ladder (seconds) for everyone in your lab, or for you when you have no lab.

    A lab ladder is a registry entry, ``<lab>/registry/ladders/lad_<name>.yaml``:
    saving the same times again changes nothing, and other times under the
    same name are refused (registry entries are never changed in place). A
    ladder in your user config is yours, so saving it again replaces it.
    Returns the ``ladder``, ``saved_to`` (``lab`` or ``user``) and
    ``status`` (added, unchanged or replaced).
    """
    import yaml

    from nerd.settings.errors import SettingsError
    from nerd.settings.tomlio import atomic_write_text
    from nerd.settings.user import load_user_config, save_user_config, utc_now

    title = str(name or "").strip()
    entry_id = _ladder_id(title)
    values = _points(points, text)
    lab, warning = _lab()
    if warning is not None:
        raise SettingsError("Your lab cannot be read, so the ladder was not saved: %s" % warning,
                            hint="Wait for the lab folder to sync, or check [lab].path in your user config.")
    if lab is not None:
        path = Path(lab.root) / "registry" / LADDER_DIR / ("%s.yaml" % entry_id)
        ladder = {"name": title, "points_s": values, "source": "lab", "path": str(path)}
        if path.is_file():
            stored = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if [float(item) for item in stored.get("points_s") or []] == values:
                return {"ladder": dict(ladder, added_by=stored.get("added_by"), added_at=stored.get("added_at")),
                        "saved_to": "lab", "status": "unchanged"}
            raise SettingsError("The lab already has a time ladder called %s, with other times (%s)." % (
                stored.get("name", title), ", ".join("%g" % float(item) for item in stored.get("points_s") or [])),
                hint="Registry entries are never changed in place: choose another name.")
        record = {"id": entry_id, "type": "ladder", "name": title, "points_s": values,
                  "added_by": _person(person), "added_at": utc_now()}
        atomic_write_text(path, yaml.safe_dump(record, sort_keys=False, allow_unicode=True))
        return {"ladder": dict(ladder, added_by=record["added_by"], added_at=record["added_at"]),
                "saved_to": "lab", "status": "added"}
    config = load_user_config()
    status = "added"
    kept = []
    for item in config.ladders:
        if _ladder_id(item["name"]) == entry_id:
            status = "unchanged" if list(item["points_s"]) == values else "replaced"
            continue
        kept.append(item)
    record = {"name": title, "points_s": values, "saved_at": utc_now()}
    config.ladders = kept + [record]
    save_user_config(config)
    return {"ladder": {"name": title, "points_s": values, "source": "user", "path": None, "added_by": None,
                       "added_at": record["saved_at"]}, "saved_to": "user", "status": status}


__all__ = [
    "Draft", "DRAFT_FILENAME", "DRAFT_VERSION", "STEPS", "open_draft", "editing", "view", "group_views",
    "who", "require_owner", "get", "update", "list_fastqs", "preview_patterns", "apply_patterns",
    "suggest_pattern", "fill", "find_groups", "set_ladder", "check", "import_samples", "write_config",
    "list_tokens", "save_token", "delete_token", "token_view", "list_ladders", "save_ladder",
]
