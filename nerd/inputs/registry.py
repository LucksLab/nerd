"""Resolve registry references and keep the project's copy of each entry.

Samples and NMR reactions name constructs, buffers, additives and probes by
ID, name or disp_name. They resolve against three sources:

* **definitions** in the import itself (a create YAML's ``constructs:``,
  ``buffers:``, ...), which are added to the lab registry;
* the **project's copy** in ``.nerd/inputs.sqlite`` (entries an earlier
  import used);
* the **lab registry** (``<lab>/registry/<type>s/<id>.yaml``);
* nerd's **built-in** entries (:data:`nerd.settings.registry.BUILTIN_PROBES`:
  dms and etoh), for IDs the lab does not have or when no lab is joined.

Every entry an import uses or defines is copied into the inputs store, so a
project is self-contained. Entries are compared in the lab's YAML form
(:data:`CONTENT_FIELDS`):

* a field both sides give with different values is a **conflict** (an
  error): registry entries are never changed in place, and the ID comes from
  the name (or a construct's sequence), so the same ID must mean the same thing;
* a construct's site numbering is always compared, using the default
  numbering from the sequence's case when an entry gives none, because two
  numberings of one construct cannot be compared later;
* a descriptive field the lab entry lacks (a construct's family, a buffer's
  disp_name) is kept in the project copy, with a warning that the lab entry
  does not have it.

A lab entry written by A2 may carry fields ``nerd lab add`` does not set:
``family``, ``version``, ``sites`` and ``regions`` for a construct;
``disp_name`` and ``composition`` for a buffer; ``default_unit`` for an
additive; ``disp_name`` and ``solvent`` for a probe.
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from nerd import ids
from nerd.inputs import nucleotides as nt
from nerd.inputs.conditions import (
    UNITS, canonical_unit, condition_key, format_number, is_blank, parse_amount, to_molar,
)
from nerd.inputs.issues import Issues, Where
from nerd.store import schema

KINDS: Tuple[str, ...] = ("construct", "buffer", "additive", "probe")
SECTIONS: Dict[str, str] = {
    "construct": "constructs", "buffer": "buffers", "additive": "additives", "probe": "probes",
}
#: Fields of an entry's content, in the lab YAML spelling, per kind.
CONTENT_FIELDS: Dict[str, Tuple[str, ...]] = {
    "construct": ("name", "disp_name", "sequence", "family", "version", "sites", "regions"),
    "buffer": ("name", "disp_name", "ph", "components", "composition"),
    "additive": ("name", "kind", "default_unit"),
    "probe": ("name", "disp_name", "solvent"),
}
#: Fields whose absence from a lab entry is a gap, not a difference.
DESCRIPTIVE_FIELDS: Dict[str, Tuple[str, ...]] = {
    "construct": ("family", "version"),
    "buffer": ("disp_name", "composition", "components"),
    "additive": ("default_unit",),
    "probe": ("disp_name", "solvent"),
}
LAB_ADD_HINT = {
    "construct": "Add it with `nerd lab add construct --name NAME --sequence SEQ`, or define it "
                 "under constructs: in the create YAML.",
    "buffer": "Add it with `nerd lab add buffer --name NAME --ph PH`, or define it under buffers: "
              "in the create YAML.",
    "additive": "Add it with `nerd lab add additive --name NAME --kind ligand|metal|other`, or "
                "define it under additives: in the create YAML.",
    "probe": "Add it with `nerd lab add probe --name NAME`, or define it under probes: in the "
             "create YAML.",
}

_COMPONENT = re.compile(r"^\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*([A-Za-zµμ]+)\s+(\S.*?)\s*$")


@dataclass
class Entry:
    """One registry entry in the lab's YAML form, and where it came from."""

    kind: str
    id: str
    content: Dict[str, Any]
    source: str  # "import", "store", "lab" or "builtin"
    added_by: Optional[str] = None
    where: Optional[Where] = None
    path: Optional[str] = None

    @property
    def name(self) -> str:
        return str(self.content.get("name") or self.content.get("run_name") or self.id)


# ------------------------------------------------------------------ content helpers

def _present(value: Any) -> bool:
    if isinstance(value, (list, tuple, dict)):
        return bool(value)
    return not is_blank(value)


def clean(kind: str, content: Mapping[str, Any]) -> Dict[str, Any]:
    """Only the content fields of ``kind`` that have a value, in field order."""
    return {key: content[key] for key in CONTENT_FIELDS[kind] if _present(content.get(key))}


def _component_key(components: Sequence[Mapping[str, Any]]) -> List[Tuple[str, Optional[float]]]:
    return sorted((str(c.get("name", "")).strip().lower(), condition_key(c.get("concentration_m")))
                  for c in components)


def _same(kind: str, key: str, left: Any, right: Any) -> bool:
    if key == "sequence":
        try:
            return ids.normalize_sequence(left) == ids.normalize_sequence(right)
        except ids.IdError:
            return left == right
    if key == "ph":
        try:
            return math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-9)
        except (TypeError, ValueError):
            return left == right
    if key == "components":
        return _component_key(left) == _component_key(right)
    return str(left).strip() == str(right).strip()


def numbering(content: Mapping[str, Any]) -> Optional[List[nt.Nucleotide]]:
    """A construct's effective nucleotides, or None when they cannot be worked out."""
    try:
        return nt.expand(str(content.get("sequence") or ""), content.get("sites"), content.get("regions"))
    except ValueError:
        return None


def _readable(key: str, value: Any) -> str:
    if key == "components" and isinstance(value, list):
        return "[%s]" % ", ".join("%s %s" % (format_molar(c.get("concentration_m")), c.get("name"))
                                  for c in value)
    return repr(value)


def differences(kind: str, base: Mapping[str, Any], other: Mapping[str, Any]) -> List[str]:
    """Fields both give with different values (and a construct's numbering)."""
    found = []
    for key in CONTENT_FIELDS[kind]:
        if key in ("sites", "regions"):
            continue
        left, right = base.get(key), other.get(key)
        if _present(left) and _present(right) and not _same(kind, key, left, right):
            found.append("%s: %s vs %s" % (key, _readable(key, left), _readable(key, right)))
    if kind == "construct" and _present(base.get("sequence")) and _present(other.get("sequence")):
        if numbering(base) != numbering(other):
            found.append("site numbering (sites/regions, or nt_info) differs")
    return found


def gaps(kind: str, base: Mapping[str, Any], other: Mapping[str, Any]) -> List[str]:
    """Descriptive fields ``other`` gives that ``base`` lacks."""
    return [key for key in DESCRIPTIVE_FIELDS[kind]
            if _present(other.get(key)) and not _present(base.get(key))]


def merged(kind: str, base: Mapping[str, Any], other: Mapping[str, Any]) -> Dict[str, Any]:
    """``base`` with the descriptive fields only ``other`` gives."""
    result = dict(base)
    for key in gaps(kind, base, other):
        result[key] = other[key]
    return clean(kind, result)


def format_molar(molar: Any) -> str:
    """``0.15`` -> ``'150 mM'``."""
    try:
        value = float(molar)
    except (TypeError, ValueError):
        return str(molar)
    for unit in ("M", "mM", "uM", "nM"):
        scale = float(UNITS[unit])
        if value >= scale or unit == "nM":
            return "%s %s" % (format_number(round(value / scale, 9)), unit)
    return "%s M" % value  # pragma: no cover


def parse_composition(text: str) -> List[Dict[str, Any]]:
    """``'150 mM bis-tris, 25 mM KCl'`` -> components; [] when any part does not parse.

    Free-text compositions are kept as written either way, so a part this
    cannot read is never lost.
    """
    components = []
    for part in re.split(r"[,;]", str(text or "")):
        if not part.strip():
            continue
        match = _COMPONENT.match(part)
        if not match:
            return []
        number, unit, name = match.groups()
        try:
            molar = to_molar(float(number), canonical_unit(unit))
        except ValueError:
            return []
        components.append({"name": name, "concentration_m": molar})
    return sorted(components, key=lambda item: item["name"].lower())


def composition_text(components: Sequence[Mapping[str, Any]]) -> str:
    return ", ".join("%s %s" % (format_molar(c["concentration_m"]), c["name"]) for c in components)


def entry_id(kind: str, content: Mapping[str, Any]) -> str:
    if kind == "construct":
        return ids.construct_id(str(content.get("sequence") or ""))
    return ids.named_id(kind, str(content.get("name") or ""))


# ------------------------------------------------------------------ definitions in an import

_DEFINITION_KEYS: Dict[str, Dict[str, str]] = {
    "construct": {
        "id": "id", "name": "name", "disp_name": "disp_name", "display_name": "disp_name",
        "sequence": "sequence", "family": "family", "version": "version", "nt_info": "nt_info",
        "nt_info_csv": "nt_info", "nt_info_path": "nt_info", "sites": "sites", "regions": "regions",
    },
    "buffer": {
        "id": "id", "name": "name", "buffer_name": "name", "disp_name": "disp_name",
        "display_name": "disp_name", "ph": "ph", "pH": "ph", "p_h": "ph",
        "composition": "composition", "components": "components",
    },
    "additive": {"id": "id", "name": "name", "kind": "kind", "default_unit": "default_unit"},
    "probe": {"id": "id", "name": "name", "disp_name": "disp_name", "display_name": "disp_name",
              "solvent": "solvent"},
}
_REQUIRED: Dict[str, Tuple[str, ...]] = {
    "construct": ("name", "sequence"), "buffer": ("name", "ph"),
    "additive": ("name", "kind"), "probe": ("name",),
}


def _definition_component(item: Any) -> Dict[str, Any]:
    if isinstance(item, str):
        name, sep, amount = item.partition("=")
        if not sep or not name.strip():
            raise ValueError("component %r must be NAME=CONC, e.g. MgCl2=10mM." % item)
        return {"name": name.strip(), "concentration_m": parse_amount(amount).molar}
    if isinstance(item, Mapping):
        name = str(item.get("name") or "").strip()
        if not name:
            raise ValueError("a buffer component needs a name.")
        if not is_blank(item.get("concentration_m")):
            return {"name": name, "concentration_m": float(item["concentration_m"])}
        if not is_blank(item.get("concentration")):
            amount = item["concentration"]
            if not is_blank(item.get("unit")):
                amount = "%s%s" % (amount, item["unit"])
            return {"name": name, "concentration_m": parse_amount(amount).molar}
        raise ValueError("buffer component %s needs a concentration." % name)
    raise ValueError("a buffer component must be NAME=CONC or a mapping; got %r." % (item,))


def read_definition(kind: str, raw: Mapping[str, Any], where: Where, issues: Issues,
                    resolve_path) -> Optional[Entry]:
    """One definition from an import, in the lab's YAML form; None (with issues) when wrong."""
    from nerd.specs.base import suggest

    keys = _DEFINITION_KEYS[kind]
    values: Dict[str, Any] = {}
    ok = True
    for key, value in raw.items():
        if key in ("row", "file"):
            continue
        canonical = keys.get(str(key)) or keys.get(str(key).lower())
        if canonical is None:
            issues.error("unknown_key", "%s has no key %r.%s" % (kind, key, suggest(str(key), set(keys.values()))),
                         where=where, field=str(key),
                         hint="Keys of a %s: %s." % (kind, ", ".join(sorted(set(keys.values())))))
            ok = False
            continue
        if not is_blank(value):
            values[canonical] = value
    for key in _REQUIRED[kind]:
        if key not in values:
            issues.error("missing_value", "%s %s has no %s." % (kind, values.get("name", "?"), key),
                         where=where, field=key, kind=kind, name=values.get("name"))
            ok = False
    if not ok:
        return None
    content: Dict[str, Any] = {"name": str(values["name"]).strip()}
    try:
        if kind == "construct":
            sequence = re.sub(r"\s+", "", str(values["sequence"]))
            ids.normalize_sequence(sequence)
            content.update(sequence=sequence,
                           disp_name=str(values.get("disp_name") or content["name"]).strip())
            for key in ("family", "version"):
                if key in values:
                    content[key] = str(values[key]).strip()
            if "nt_info" in values and ("sites" in values or "regions" in values):
                raise ValueError("give nt_info or sites and regions, not both.")
            if "nt_info" in values:
                path = resolve_path(values["nt_info"], where)
                rows = nt.read_nt_info(Path(path))
                nt.check_against_sequence(rows, sequence)
                sites, regions = nt.compact(rows)
                content.update(sites=sites, regions=regions)
            elif "sites" in values or "regions" in values:
                content.update(sites=str(values.get("sites") or ""), regions=str(values.get("regions") or ""))
                nt.expand(sequence, content["sites"], content["regions"])
            # Numbering equal to the default adds nothing, and leaving it out
            # keeps the entry equal to one added without nt_info.
            if "sites" in content:
                try:
                    default = nt.default_nucleotides(sequence)
                except ValueError:
                    default = None
                if default == nt.expand(sequence, content["sites"], content["regions"]):
                    content.pop("sites")
                    content.pop("regions")
            else:
                nt.default_nucleotides(sequence)
        elif kind == "buffer":
            try:
                ph = float(values["ph"])
            except (TypeError, ValueError):
                raise ValueError("pH %r is not a number." % (values["ph"],)) from None
            if not 0.0 <= ph <= 14.0:
                raise ValueError("pH %s is outside 0-14." % format_number(ph))
            content["ph"] = ph
            if "disp_name" in values:
                content["disp_name"] = str(values["disp_name"]).strip()
            components: List[Dict[str, Any]] = []
            if "components" in values:
                items = values["components"]
                if not isinstance(items, (list, tuple)):
                    items = [part for part in str(items).split(";") if part.strip()]
                components = [_definition_component(item) for item in items]
            if "composition" in values:
                content["composition"] = str(values["composition"]).strip()
                if not components:
                    components = parse_composition(content["composition"])
            names = [c["name"].lower() for c in components]
            duplicate = next((n for n in names if names.count(n) > 1), None)
            if duplicate:
                raise ValueError("component %r is listed twice." % duplicate)
            # Sorted, as `nerd lab add buffer` sorts them, so the order they
            # were typed in does not make a different entry.
            content["components"] = sorted(components, key=lambda c: c["name"].lower())
        elif kind == "additive":
            additive_kind = str(values["kind"]).strip().lower()
            if additive_kind not in schema.ADDITIVE_KINDS:
                raise ValueError("kind %r is not one of %s." % (values["kind"], ", ".join(schema.ADDITIVE_KINDS)))
            content["kind"] = additive_kind
            if "default_unit" in values:
                content["default_unit"] = canonical_unit(str(values["default_unit"]).strip())
        else:
            for key in ("disp_name", "solvent"):
                if key in values:
                    content[key] = str(values[key]).strip()
        new_id = entry_id(kind, content)
    except (ValueError, OSError, ids.IdError) as exc:
        issues.error("bad_value", "%s %s: %s" % (kind, content["name"], str(exc).rstrip(".") + "."),
                     where=where, kind=kind, name=content["name"])
        return None
    if "id" in values and str(values["id"]).strip() != new_id:
        issues.error("bad_value", "%s %s has id %s, but its %s gives %s." % (
            kind, content["name"], values["id"], "sequence" if kind == "construct" else "name", new_id),
            where=where, field="id", kind=kind, name=content["name"],
            hint="Leave id out; nerd derives it.")
        return None
    return Entry(kind, new_id, clean(kind, content), "import", where=where)


# ------------------------------------------------------------------ lab and store sources

def lab_entries(lab_root: Optional[Path], issues: Issues) -> List[Entry]:
    """Every readable lab registry entry of the four kinds samples refer to."""
    if lab_root is None:
        return []
    from nerd.settings import registry as lab_registry

    found = []
    for kind in KINDS:
        for raw in lab_registry.list_entries(Path(lab_root), kind):
            if raw.get("error"):
                issues.warning("registry_unreadable", "Lab registry entry %s could not be read, so "
                               "nothing can refer to it: %s" % (raw.get("path"), raw["error"]),
                               kind=kind, name=raw.get("id"),
                               hint="Fix or remove the file by hand.")
                continue
            content = {key: raw.get(key) for key in CONTENT_FIELDS[kind]}
            found.append(Entry(kind, str(raw["id"]), clean(kind, content), "lab",
                               added_by=raw.get("added_by"), path=raw.get("path")))
    return found


#: A sequencing run's fields; its ID is a slug of run_name (:func:`nerd.ids.run_id`).
RUN_FIELDS: Tuple[str, ...] = ("run_name", "date", "sequencer", "run_manager")


def lab_runs(lab_root: Optional[Path], issues: Issues) -> List[Entry]:
    """The lab registry's sequencing runs (content: run_name, date, sequencer, run_manager)."""
    if lab_root is None:
        return []
    from nerd.settings import registry as lab_registry

    found = []
    for raw in lab_registry.list_entries(Path(lab_root), "sequencing_run"):
        if raw.get("error"):
            issues.warning("registry_unreadable", "Lab registry entry %s could not be read, so "
                           "nothing can refer to it: %s" % (raw.get("path"), raw["error"]),
                           kind="sequencing_run", name=raw.get("id"), hint="Fix or remove the file by hand.")
            continue
        content = {key: str(raw.get(key) or "").strip() for key in RUN_FIELDS}
        found.append(Entry("sequencing_run", str(raw["id"]), content, "lab",
                           added_by=raw.get("added_by"), path=raw.get("path")))
    return found


def run_lab_entry(run_id: str, fields: Mapping[str, Any]) -> Dict[str, Any]:
    """The dict :func:`nerd.settings.registry.add_entry` writes for a sequencing run."""
    return dict({"id": run_id, "type": "sequencing_run"}, **{key: str(fields[key]) for key in RUN_FIELDS})


def with_builtins(lab: Sequence[Entry]) -> List[Entry]:
    """``lab`` plus nerd's built-in entries (dms, etoh) whose IDs the lab does not have.

    A lab's own entry always wins, so a lab that registered ``prb_dms``
    differently keeps its version; with no lab joined the built-ins alone
    resolve, so a new user can import without one.
    """
    from nerd.settings.registry import builtin_entries

    have = {(entry.kind, entry.id) for entry in lab}
    found = list(lab)
    for raw in builtin_entries():
        kind = str(raw["type"])
        if (kind, raw["id"]) in have:
            continue
        content = {key: raw.get(key) for key in CONTENT_FIELDS[kind]}
        found.append(Entry(kind, str(raw["id"]), clean(kind, content), "builtin"))
    return found


def lab_people(lab_root: Optional[Path], issues: Issues) -> List[Dict[str, Optional[str]]]:
    """The lab's person entries as ``{"id", "name"}`` (IDs are ``ppl_<netid>``)."""
    if lab_root is None:
        return []
    from nerd.settings import registry as lab_registry

    found = []
    for raw in lab_registry.list_entries(Path(lab_root), "person"):
        if raw.get("error") or not raw.get("netid"):
            issues.warning("registry_unreadable", "Lab registry entry %s could not be read, so nobody "
                           "can be resolved to it: %s" % (raw.get("path"), raw.get("error") or "it has no netid"),
                           kind="person", name=raw.get("id"), hint="Fix or remove the file by hand.")
            continue
        try:
            person = schema.person_id(str(raw["netid"]))
        except ids.IdError:
            continue
        found.append({"id": person, "name": str(raw["name"]).strip() if _present(raw.get("name")) else None})
    return found


def added_by_id(entry: Entry, owner_id: str) -> Optional[str]:
    """The people ID a project copy records as having added ``entry``."""
    if entry.added_by:
        try:
            return schema.person_id(entry.added_by)
        except ids.IdError:
            return None
    return owner_id if entry.source == "import" else None


def store_entries(conn: Optional[sqlite3.Connection]) -> List[Entry]:
    """The registry copies already in an inputs store, in the lab's YAML form."""
    if conn is None:
        return []
    found: List[Entry] = []
    for row in conn.execute("SELECT * FROM constructs"):
        content: Dict[str, Any] = {
            "name": row["name"], "disp_name": row["disp_name"], "sequence": row["sequence"],
            "family": row["family"], "version": row["version"],
        }
        rows = [(r["site"], r["base"], r["base_region"]) for r in conn.execute(
            "SELECT site, base, base_region FROM nucleotides WHERE construct_id = ? ORDER BY site",
            (row["id"],))]
        try:
            default = nt.default_nucleotides(row["sequence"])
        except ValueError:
            default = None
        if rows and rows != default:
            content["sites"], content["regions"] = nt.compact(rows)
        found.append(Entry("construct", row["id"], clean("construct", content), "store", added_by=row["added_by"]))
    for row in conn.execute("SELECT * FROM buffers"):
        components = []
        for comp in conn.execute("SELECT name, concentration, unit FROM buffer_components "
                                 "WHERE buffer_id = ? ORDER BY position", (row["id"],)):
            if comp["concentration"] is None or comp["unit"] not in UNITS:
                continue
            components.append({"name": comp["name"], "concentration_m": to_molar(comp["concentration"], comp["unit"])})
        content = {"name": row["name"], "disp_name": row["disp_name"], "ph": row["pH"],
                   "composition": row["composition"],
                   "components": sorted(components, key=lambda c: c["name"].lower())}
        found.append(Entry("buffer", row["id"], clean("buffer", content), "store", added_by=row["added_by"]))
    for row in conn.execute("SELECT * FROM additives"):
        content = {"name": row["name"], "kind": row["kind"], "default_unit": row["default_unit"]}
        found.append(Entry("additive", row["id"], clean("additive", content), "store", added_by=row["added_by"]))
    for row in conn.execute("SELECT * FROM probes"):
        content = {"name": row["name"], "disp_name": row["disp_name"], "solvent": row["solvent"]}
        found.append(Entry("probe", row["id"], clean("probe", content), "store", added_by=row["added_by"]))
    return found


# ------------------------------------------------------------------ the merged view

@dataclass
class Resolved:
    """The entry a project copy will hold, and how it got there."""

    entry: Entry
    #: copied, added_to_lab, experiment_only or unchanged
    status: str
    in_store: bool
    in_lab: bool


class RegistryView:
    """Definitions, store copies and lab entries merged by ID, with conflicts as issues."""

    def __init__(self, *, definitions: Sequence[Entry], store: Sequence[Entry], lab: Sequence[Entry],
                 lab_joined: bool, issues: Issues) -> None:
        self.issues = issues
        self.lab_joined = lab_joined
        self.store = {(e.kind, e.id): e for e in store}
        self.lab = {(e.kind, e.id): e for e in lab}
        self.definitions: Dict[Tuple[str, str], Entry] = {}
        self.conflicted: Set[Tuple[str, str]] = set()
        for entry in definitions:
            key = (entry.kind, entry.id)
            first = self.definitions.get(key)
            if first is None:
                self.definitions[key] = entry
                continue
            diffs = differences(entry.kind, first.content, entry.content)
            if diffs:
                self._conflict(entry, "%s %s is defined twice with different content: %s." % (
                    entry.kind, entry.id, "; ".join(diffs)), "Keep one definition.")
            else:
                first.content = merged(entry.kind, first.content, entry.content)
        self._index: Dict[str, Dict[str, Set[str]]] = {kind: {} for kind in KINDS}
        self._ids: Dict[str, Set[str]] = {kind: set() for kind in KINDS}
        for source in (self.definitions, self.store, self.lab):
            for (kind, entry_id), entry in source.items():
                self._ids[kind].add(entry_id)
                for key in ("name", "disp_name"):
                    value = entry.content.get(key)
                    if _present(value):
                        self._index[kind].setdefault(str(value).strip().lower(), set()).add(entry_id)

    def _conflict(self, entry: Entry, message: str, hint: str) -> None:
        self.conflicted.add((entry.kind, entry.id))
        self.issues.error("registry_conflict", message, hint=hint, where=entry.where, kind=entry.kind,
                          name=entry.name, merge_key=(entry.kind, entry.id, message))

    def resolve(self, kind: str, ref: str, where: Where, field_name: str) -> Optional[str]:
        """The ID ``ref`` names, or None with an issue (merged across rows)."""
        text = str(ref).strip()
        if ids.is_id(text, kind) and text in self._ids[kind]:
            return text
        matches = set(self._index[kind].get(text.lower(), set()))
        if not matches and kind != "construct":
            try:
                slug_id = ids.named_id(kind, text)
            except ids.IdError:
                slug_id = None
            if slug_id in self._ids[kind]:
                matches = {slug_id}
        if len(matches) == 1:
            return next(iter(matches))
        if matches:
            self.issues.error(
                "ambiguous_reference", "%s %r matches %d registry entries: %s." % (
                    kind, text, len(matches), ", ".join(sorted(matches))),
                hint="Refer to it by ID, or by a disp_name only one entry has.", where=where,
                field=field_name, kind=kind, name=text, merge_key=(kind, text.lower()))
            return None
        where_looked = "the lab registry or this experiment" if self.lab_joined else \
            "this experiment (no lab is joined)"
        self.issues.error(
            "not_in_registry", "%s %r is not in %s." % (kind, text, where_looked),
            hint=LAB_ADD_HINT[kind], where=where, field=field_name, kind=kind, name=text,
            fix={"action": "add_to_registry", "kind": kind, "name": text},
            merge_key=(kind, text.lower()))
        return None

    def get(self, kind: str, entry_id: str) -> Optional[Entry]:
        key = (kind, entry_id)
        return self.definitions.get(key) or self.store.get(key) or self.lab.get(key)

    def settle(self, used: Iterable[Tuple[str, str]]) -> Dict[Tuple[str, str], Resolved]:
        """Decide the project copy of every definition and every used entry."""
        keys = list(dict.fromkeys(list(self.definitions) + list(used)))
        result: Dict[Tuple[str, str], Resolved] = {}
        for key in keys:
            kind, entry_id = key
            definition, stored, labbed = self.definitions.get(key), self.store.get(key), self.lab.get(key)
            if key in self.conflicted:
                continue
            # Where it is defined here and in the lab, the lab entry is the reference.
            if definition is not None and labbed is not None:
                diffs = differences(kind, labbed.content, definition.content)
                if diffs:
                    self._conflict(definition, "%s %s is in %s with different content: %s "
                                   "(%s vs here)." % (kind, entry_id, _source_name(labbed), "; ".join(diffs),
                                                      "lab" if labbed.source == "lab" else "built-in"),
                                   _conflict_hint(kind, labbed))
                    continue
                extra = gaps(kind, labbed.content, definition.content)
                if extra:
                    self.issues.warning(
                        "registry_incomplete", "%s %s in the lab registry has no %s; this experiment "
                        "keeps the value given here, other experiments will not see it." % (
                            kind, labbed.name, ", ".join(extra)),
                        hint="Registry entries are never changed in place; the lab maintainer can "
                             "replace %s by hand." % (labbed.path or "the entry"),
                        where=definition.where, kind=kind, name=definition.name)
                base = Entry(kind, entry_id, merged(kind, labbed.content, definition.content), "lab",
                             added_by=labbed.added_by, path=labbed.path)
            elif definition is not None:
                base = definition
            elif labbed is not None:
                base = labbed
            else:
                base = stored
            if base is None:  # pragma: no cover - only used IDs that resolved get here
                continue
            if stored is not None:
                if base is not stored:
                    diffs = differences(kind, stored.content, base.content)
                    if diffs:
                        source = "this import" if base.source == "import" else _source_name(base)
                        self._conflict(base if base.where else stored,
                                       "%s %s in this experiment differs from %s: %s (experiment vs %s)." % (
                                           kind, entry_id, source, "; ".join(diffs),
                                           "here" if base.source == "import" else "lab"),
                                       "The experiment keeps its copy; give the entry another name, "
                                       "or fix the registry entry by hand.")
                        continue
                if definition is not None and labbed is None and self.lab_joined:
                    # Defined while no lab was joined; this import adds it to the lab now joined.
                    result[key] = Resolved(definition, "added_to_lab", True, False)
                else:
                    result[key] = Resolved(stored, "unchanged", True, labbed is not None)
                continue
            if kind == "construct" and numbering(base.content) is None:
                # A lab entry may hold IUPAC codes or one case throughout, which
                # give no default site numbering; the copy needs one.
                self._conflict(base, "construct %s (%s) has no site numbering: its sequence is not "
                               "lowercase-UPPERCASE-lowercase A/C/G/T/U and it gives no sites and "
                               "regions." % (base.name, entry_id),
                               "Define the construct with nt_info in the create YAML.")
                continue
            if base.source == "import":
                status = "added_to_lab" if self.lab_joined else "experiment_only"
            else:
                status = "copied"
            result[key] = Resolved(base, status, False, labbed is not None)
        return result


def _source_name(entry: Entry) -> str:
    return "nerd's built-in registry" if entry.source == "builtin" else "the lab registry"


def _conflict_hint(kind: str, existing: Entry) -> str:
    where = " (%s)" % existing.path if existing.path else ""
    if kind == "construct":
        return ("The ID comes from the sequence, so this sequence is registered as %r%s; refer to "
                "that entry, or make the definition match it." % (existing.name, where))
    return ("The ID comes from the name, so pick another name, or use the existing entry%s." % where)


# ------------------------------------------------------------------ writing the project copy

def lab_entry(entry: Entry) -> Dict[str, Any]:
    """The dict :func:`nerd.settings.registry.add_entry` writes for a definition."""
    return dict({"id": entry.id, "type": entry.kind}, **clean(entry.kind, entry.content))


def write_copy(conn: sqlite3.Connection, entry: Entry, owner_id: str) -> None:
    """Insert one registry entry (and its nucleotides or components) into a store."""
    content = entry.content
    added_by = added_by_id(entry, owner_id)
    if entry.kind == "construct":
        conn.execute(
            "INSERT INTO constructs (id, family, name, version, sequence, disp_name, added_by) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (entry.id, content.get("family"), content["name"], content.get("version"),
             content["sequence"], content.get("disp_name") or content["name"], added_by))
        rows = nt.expand(content["sequence"], content.get("sites"), content.get("regions"))
        conn.executemany("INSERT INTO nucleotides (construct_id, site, base, base_region) VALUES (?, ?, ?, ?)",
                         [(entry.id, site, base, region) for site, base, region in rows])
    elif entry.kind == "buffer":
        components = content.get("components") or []
        conn.execute(
            "INSERT INTO buffers (id, name, disp_name, pH, composition, added_by) VALUES (?, ?, ?, ?, ?, ?)",
            (entry.id, content["name"], content.get("disp_name") or content["name"], float(content["ph"]),
             content.get("composition") or composition_text(components), added_by))
        conn.executemany(
            "INSERT INTO buffer_components (buffer_id, name, position, concentration, unit) "
            "VALUES (?, ?, ?, ?, 'M')",
            [(entry.id, comp["name"], index, float(comp["concentration_m"]))
             for index, comp in enumerate(components, start=1)])
    elif entry.kind == "additive":
        conn.execute("INSERT INTO additives (id, name, kind, default_unit, added_by) VALUES (?, ?, ?, ?, ?)",
                     (entry.id, content["name"], content["kind"], content.get("default_unit"), added_by))
    else:
        conn.execute("INSERT INTO probes (id, name, disp_name, solvent, added_by) VALUES (?, ?, ?, ?, ?)",
                     (entry.id, content["name"], content.get("disp_name"), content.get("solvent"), added_by))


__all__ = [
    "KINDS", "SECTIONS", "CONTENT_FIELDS", "Entry", "Resolved", "RegistryView", "read_definition",
    "lab_entries", "with_builtins", "store_entries", "write_copy", "lab_entry", "differences", "gaps", "merged",
    "parse_composition", "composition_text", "format_molar", "numbering",
]
