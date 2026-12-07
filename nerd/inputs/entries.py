"""Entry files: one construct, buffer or sequencing run per file, to export and import in bulk.

A file's extension says what it holds; its content is YAML with the keys an
import's ``constructs:``, ``buffers:`` and ``sequencing_runs:`` sections take
(see ``nerd describe create``)::

    hiv_wt.construct          name, disp_name, family, version, sequence,
                              sites and regions (or nt_info: a CSV path)
    hepes_pH7.5.buffer        name, disp_name, ph, composition (or components)
    240405_M05164.seqrun      run_name, date, sequencer, run_manager

A construct's numbering is ``sites`` (site numbers as ranges, in sequence
order, e.g. ``-18..-1,1..69``: gaps and a missing 0 are kept) and
``regions`` (one digit per base: 0 the 5' primer, 1 the target, 2 the 3'
primer/RT). Without them nerd numbers 1..N from the sequence's case
(lowercase primers, UPPERCASE target). ``nt_info:`` names a CSV of
``site,base,base_region`` instead, relative to the entry file.

* :func:`export_entries` writes entry files from a 0.2 database
  (``nerd.sqlite``: ``meta_constructs``, ``meta_nucleotides``,
  ``meta_buffers``, ``sequencing_runs``), a 0.3 experiment's inputs store, or
  the lab registry.
* :func:`read_entry_files` reads files and folders of them into import
  sections; ``nerd create entries``, ``nerd lab import`` and the web app's
  New samples › Import entries use it. Each row names its ``file``, so every
  problem names the file it is in.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

from nerd.errors import NerdUserError
from nerd.inputs import nucleotides as nt

#: Extension -> kind.
EXTENSIONS: Dict[str, str] = {".construct": "construct", ".buffer": "buffer", ".seqrun": "sequencing_run"}
#: Kind -> extension.
EXTENSION: Dict[str, str] = {kind: ext for ext, kind in EXTENSIONS.items()}
#: Kind -> the import section it goes in.
SECTION: Dict[str, str] = {"construct": "constructs", "buffer": "buffers", "sequencing_run": "sequencing_runs"}
#: What ``--kind`` takes.
KIND_NAMES: Dict[str, str] = {
    "construct": "construct", "constructs": "construct", "buffer": "buffer", "buffers": "buffer",
    "seqrun": "sequencing_run", "seqruns": "sequencing_run", "sequencing_run": "sequencing_run",
    "sequencing_runs": "sequencing_run",
}
#: The keys written, in order, per kind.
FIELDS: Dict[str, Tuple[str, ...]] = {
    "construct": ("name", "disp_name", "family", "version", "sequence", "sites", "regions"),
    "buffer": ("name", "disp_name", "ph", "composition", "components"),
    "sequencing_run": ("run_name", "date", "sequencer", "run_manager"),
}
_HEADER: Dict[str, str] = {
    "construct": (
        "# nerd construct. Import with `nerd create entries FILE` (into an experiment, and the lab),\n"
        "# `nerd lab import FILE`, or the web app's New samples > Fill details > Import entries.\n"
        "# sites: site numbers in sequence order (ranges; gaps kept). regions: one digit per base,\n"
        "# 0 5' primer, 1 target, 2 3' primer/RT. Leave both out to number 1..N from the case.\n"),
    "buffer": (
        "# nerd buffer. Import with `nerd create entries FILE`, `nerd lab import FILE`, or the web app.\n"
        "# composition: 'AMOUNT UNIT NAME' parts separated by commas, e.g. 50 mM HEPES, 100 mM NaCl.\n"),
    "sequencing_run": (
        "# nerd sequencing run. Import with `nerd create entries FILE`, `nerd lab import FILE`, or the web app.\n"
        "# Its ID is a slug of run_name, so the same run is one entry in the lab. date: YYMMDD.\n"),
}


def kind_of(path: Path) -> Optional[str]:
    return EXTENSIONS.get(Path(path).suffix.lower())


def normalize_kind(text: str) -> str:
    kind = KIND_NAMES.get(str(text).strip().lower())
    if kind is None:
        raise NerdUserError("Unknown entry kind %r." % text, hint="Use construct, buffer or seqrun.")
    return kind


# ------------------------------------------------------------------ reading files

def collect(paths: Iterable[Any]) -> List[Path]:
    """The entry files among ``paths``: files as given, and the entry files in each folder (not below)."""
    found: List[Path] = []
    for item in paths:
        path = Path(str(item)).expanduser()
        if path.is_dir():
            inside = sorted(child for child in path.iterdir() if child.is_file() and kind_of(child))
            if not inside:
                raise NerdUserError("%s has no .construct, .buffer or .seqrun files." % path)
            found.extend(inside)
        elif path.is_file():
            if not kind_of(path):
                raise NerdUserError("%s is not an entry file (.construct, .buffer or .seqrun)." % path.name,
                                    hint="Name it NAME.construct, NAME.buffer or NAME.seqrun.")
            found.append(path)
        else:
            raise NerdUserError("%s does not exist." % path)
    seen: Dict[Path, None] = {}
    for path in found:
        seen.setdefault(path.resolve(), None)
    return list(seen)


def read_entry_file(path: Path) -> Tuple[str, Dict[str, Any]]:
    """(kind, the import row) of one entry file; the row names its ``file``."""
    path = Path(path)
    kind = kind_of(path)
    if kind is None:
        raise NerdUserError("%s is not an entry file (.construct, .buffer or .seqrun)." % path.name)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise NerdUserError("Could not read %s: %s" % (path, exc)) from None
    if not isinstance(data, Mapping):
        raise NerdUserError("%s must hold YAML keys (name: ..., sequence: ...)." % path.name)
    row = {str(key): value for key, value in data.items()}
    stated = row.pop("kind", None)
    if stated is not None and KIND_NAMES.get(str(stated).strip().lower()) != kind:
        raise NerdUserError("%s says kind %s, but its extension makes it a %s." % (
            path.name, stated, kind.replace("_", " ")))
    if kind == "construct" and row.get("nt_info"):
        info = Path(str(row["nt_info"])).expanduser()
        row["nt_info"] = str(info if info.is_absolute() else (path.parent / info).resolve())
    for key in ("version", "date"):  # 1 and 240405 are text, not numbers
        if key in row and row[key] is not None and not isinstance(row[key], str):
            row[key] = str(row[key])
    if kind == "construct" and "sites" in row and not isinstance(row["sites"], str):
        row["sites"] = str(row["sites"])
    row["file"] = str(path)
    return kind, row


def read_entry_files(paths: Iterable[Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Files and folders of entry files as import sections (``constructs``, ``buffers``, ``sequencing_runs``)."""
    sections: Dict[str, List[Dict[str, Any]]] = {}
    for path in collect(paths):
        kind, row = read_entry_file(path)
        rows = sections.setdefault(SECTION[kind], [])
        rows.append(dict(row, row=len(rows) + 1))
    return sections


# ------------------------------------------------------------------ writing files

def entry_text(kind: str, record: Mapping[str, Any], *, source: Optional[str] = None) -> str:
    """One entry file's text: a comment header, then its keys in order."""
    data: Dict[str, Any] = {}
    for key in FIELDS[kind]:
        value = record.get(key)
        if value is None or value == "" or value == []:
            continue
        if key in ("version", "date", "sites", "regions"):
            value = str(value)
        data[key] = value
    if kind == "buffer" and data.get("composition"):
        data.pop("components", None)  # the composition text says the same, and is what people edit
    header = _HEADER[kind] + ("# Exported from %s.\n" % source if source else "")
    return header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=10_000)


def _safe_name(text: str) -> str:
    name = re.sub(r"[^\w.+-]+", "_", str(text).strip()).strip("._")
    return name or "entry"


@dataclass
class ExportReport:
    written: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"schema_version": "1.0", "written": self.written, "skipped": self.skipped,
                "counts": self.counts}


def export_entries(records: Sequence[Tuple[str, Mapping[str, Any]]], out_dir: Path, *,
                   source: Optional[str] = None, force: bool = False) -> ExportReport:
    """Write one file per ``(kind, record)`` into ``out_dir``, named from its disp_name (or run_name).

    Two records that would share a file name get a numbered suffix. An
    existing file is left alone unless ``force``.
    """
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    report = ExportReport()
    used: Dict[str, int] = {}
    for kind, record in records:
        label = record.get("run_name") if kind == "sequencing_run" else (record.get("disp_name") or record.get("name"))
        stem = _safe_name(str(label or "entry"))
        key = (stem + EXTENSION[kind]).lower()
        used[key] = used.get(key, 0) + 1
        if used[key] > 1:
            stem = "%s_%d" % (stem, used[key])
        path = out_dir / (stem + EXTENSION[kind])
        if path.exists() and not force:
            report.skipped.append("%s exists (pass --force to replace it)" % path)
            continue
        path.write_text(entry_text(kind, record, source=source), encoding="utf-8")
        report.written.append(str(path))
        report.counts[kind] = report.counts.get(kind, 0) + 1
    return report


# ------------------------------------------------------------------ sources

def _numbered(record: Dict[str, Any], rows: List[Tuple[int, str, str]], where: str,
              skipped: List[str]) -> Optional[Dict[str, Any]]:
    """``record`` with its numbering as sites and regions; None (noted) when it does not fit the sequence."""
    if rows:
        try:
            nt.check_against_sequence(rows, str(record.get("sequence") or ""))
        except ValueError as exc:
            skipped.append("%s: %s" % (where, exc))
            return None
        record["sites"], record["regions"] = nt.compact(rows)
    return record


def _tables(conn: sqlite3.Connection) -> set:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}


def from_database(path: Path, kinds: Sequence[str], skipped: List[str]) -> List[Tuple[str, Dict[str, Any]]]:
    """Entries in a 0.2 ``nerd.sqlite`` or a 0.3 inputs store (read only)."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise NerdUserError("%s does not exist." % path)
    conn = sqlite3.connect("file:%s?mode=ro" % path.resolve(), uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = _tables(conn)
        if "meta_constructs" in tables:  # 0.2
            construct_table, nt_table, buffer_table = "meta_constructs", "meta_nucleotides", "meta_buffers"
        elif "constructs" in tables:  # 0.3
            construct_table, nt_table, buffer_table = "constructs", "nucleotides", "buffers"
        else:
            raise NerdUserError("%s has no constructs table; is it a nerd database?" % path.name)
        found: List[Tuple[str, Dict[str, Any]]] = []
        if "construct" in kinds:
            for row in conn.execute("SELECT * FROM %s ORDER BY family, name, version" % construct_table):
                record = {key: row[key] for key in ("name", "disp_name", "family", "version", "sequence")
                          if key in row.keys()}
                # 0.2 kept the rows in sequence order (by rowid), not by site: an inserted
                # base could be numbered out of order (e.g. 99 between 25 and 26).
                order = "rowid" if nt_table == "meta_nucleotides" else "site"
                numbering = [(int(r["site"]), str(r["base"]), str(r["base_region"])) for r in conn.execute(
                    "SELECT site, base, base_region FROM %s WHERE construct_id = ? ORDER BY %s" % (nt_table, order),
                    (row["id"],))] if nt_table in tables else []
                done = _numbered(record, numbering, "construct %s" % record.get("disp_name"), skipped)
                if done is not None:
                    found.append(("construct", done))
        if "buffer" in kinds and buffer_table in tables:
            for row in conn.execute("SELECT * FROM %s ORDER BY name" % buffer_table):
                found.append(("buffer", {"name": row["name"], "disp_name": row["disp_name"], "ph": row["pH"],
                                         "composition": row["composition"]}))
        if "sequencing_run" in kinds and "sequencing_runs" in tables:
            for row in conn.execute("SELECT * FROM sequencing_runs ORDER BY date, run_name"):
                found.append(("sequencing_run", {key: row[key] for key in FIELDS["sequencing_run"]}))
        return found
    except sqlite3.DatabaseError as exc:
        raise NerdUserError("Could not read %s: %s" % (path, exc)) from None
    finally:
        conn.close()


def from_lab(lab_root: Path, kinds: Sequence[str], skipped: List[str]) -> List[Tuple[str, Dict[str, Any]]]:
    """The lab registry's constructs, buffers and sequencing runs."""
    from nerd.inputs.issues import Issues
    from nerd.inputs.registry import lab_entries, lab_runs, numbering

    issues = Issues()
    found: List[Tuple[str, Dict[str, Any]]] = []
    for entry in lab_entries(lab_root, issues):
        if entry.kind not in kinds or entry.kind not in ("construct", "buffer"):
            continue
        record = dict(entry.content)
        if entry.kind == "construct" and "sites" not in record:
            rows = numbering(record)
            if rows:
                record["sites"], record["regions"] = nt.compact(rows)
        found.append((entry.kind, record))
    if "sequencing_run" in kinds:
        found.extend(("sequencing_run", dict(entry.content)) for entry in lab_runs(lab_root, issues))
    skipped.extend(issue.message for issue in issues.items)
    return found


def select(records: Sequence[Tuple[str, Dict[str, Any]]], names: Sequence[str]) -> List[Tuple[str, Dict[str, Any]]]:
    """Only the records whose name, disp_name or run_name is in ``names`` (case ignored); all without names."""
    wanted = {str(name).strip().lower() for name in names if str(name).strip()}
    if not wanted:
        return list(records)
    return [(kind, record) for kind, record in records
            if {str(record.get(key) or "").lower() for key in ("name", "disp_name", "run_name")} & wanted]


__all__ = [
    "EXTENSIONS", "ExportReport", "collect", "entry_text", "export_entries", "from_database", "from_lab",
    "kind_of", "normalize_kind", "read_entry_file", "read_entry_files", "select",
]
