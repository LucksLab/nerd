"""The lab registry: constructs, buffers, additives, probes, people and sequencing runs.

Each entry is one YAML file, ``<lab>/registry/<type>s/<id>.yaml``, named by
its global ID (:mod:`nerd.ids`). The ID comes from the content, so two
people who add the same thing get the same file:

* a construct's ID hashes its sequence (case, whitespace and U/T ignored);
* a buffer, additive, probe or person's ID is a slug of its name (a
  person's of their NetID);
* a sequencing run's ID is a slug of its run_name.

Adding an entry that is already there with the same content does nothing
(a construct's sequence compares as its ID does, ignoring case, whitespace
and U/T, and the stored spelling is kept).
The same ID with different content is an error that shows the difference,
since a registry entry other people use is never silently changed.

Example, ``registry/buffers/buf_schwalbe-bistris.yaml``::

    id: buf_schwalbe-bistris
    type: buffer
    name: Schwalbe_bistris
    ph: 6.5
    components:
    - name: MgCl2
      concentration_m: 0.01
    added_by: abc123
    added_at: '2026-12-05T15:04:05Z'
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

from nerd import ids
from nerd.settings.errors import SettingsError
from nerd.settings.lab import REGISTRY_DIR, REGISTRY_TYPES
from nerd.settings.tomlio import atomic_write_text
from nerd.specs.base import suggest

#: Fields that record who added an entry; they are not part of its content.
META_FIELDS = ("added_by", "added_at")
ADDITIVE_KINDS = ("ligand", "metal", "other")
#: Concentration unit -> its size in mol/L, as a decimal string.
UNITS = {"M": "1", "mM": "1e-3", "uM": "1e-6", "µM": "1e-6", "μM": "1e-6"}

_CONCENTRATION = re.compile(r"^\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*([A-Za-zµμ]+)\s*$")

#: Probes every install knows, so a new user can import samples before
#: joining (or making) a lab. Imports use them when no lab is joined and
#: when the joined lab has no entry with that ID; a lab's own entry always
#: wins. `nerd lab init` writes them into a new lab's registry.
BUILTIN_PROBES: Tuple[Dict[str, Any], ...] = (
    {"id": "prb_dms", "type": "probe", "name": "dms", "disp_name": "DMS", "solvent": "etoh"},
    # The solvent-only (no-probe) control: a sample with probe etoh is untreated.
    {"id": "prb_etoh", "type": "probe", "name": "etoh", "disp_name": "EtOH"},
)
#: added_by of the built-in entries `nerd lab init` writes.
BUILTIN_ADDED_BY = "nerd"


def builtin_entries() -> List[Dict[str, Any]]:
    """Copies of the built-in registry entries (today: :data:`BUILTIN_PROBES`)."""
    return [dict(entry) for entry in BUILTIN_PROBES]


@dataclass
class RegistryResult:
    status: str  # "added" or "unchanged"
    kind: str
    id: str
    path: Path
    entry: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {"schema_version": "1.0", "status": self.status, "type": self.kind,
                "id": self.id, "path": str(self.path), "entry": self.entry}


def normalize_kind(text: str) -> str:
    """``construct`` or ``constructs`` -> ``construct`` (people -> person)."""
    value = str(text or "").strip().lower()
    value = {"seqrun": "sequencing_run", "seqruns": "sequencing_runs", "run": "sequencing_run",
             "runs": "sequencing_runs"}.get(value, value)
    for kind, folder in REGISTRY_TYPES.items():
        if value in (kind, folder):
            return kind
    raise SettingsError("Unknown registry type %r.%s Types: %s." % (
        text, suggest(value, list(REGISTRY_TYPES) + list(REGISTRY_TYPES.values())),
        ", ".join(REGISTRY_TYPES)))


def entry_path(lab_root: Path, kind: str, entry_id: str) -> Path:
    return Path(lab_root) / REGISTRY_DIR / REGISTRY_TYPES[kind] / ("%s.yaml" % entry_id)


# ------------------------------------------------------------------ parsing

def parse_concentration(text: str, where: str = "concentration") -> float:
    """``'10mM'`` -> ``0.01`` (mol/L). Units: M, mM, uM."""
    match = _CONCENTRATION.match(str(text or ""))
    hint = "Write a number and a unit (M, mM or uM), e.g. 10mM."
    if not match:
        raise SettingsError("%s %r is not a concentration." % (where, text), hint=hint)
    number, unit = match.groups()
    if unit not in UNITS:
        # Case is what usually goes wrong (10mm, 10MM), so match ignoring it.
        same = [known for known in ("M", "mM", "uM") if known.lower() == unit.lower()]
        guess = " Did you mean %r?" % same[0] if same else suggest(unit, ("M", "mM", "uM"))
        raise SettingsError("%s %r has unit %r; use M, mM or uM.%s" % (
            where, text, unit, guess), hint=hint)
    try:
        # Decimal keeps 50uM as 5e-05 rather than 4.9999999999999996e-05.
        return float(Decimal(number) * Decimal(UNITS[unit]))
    except InvalidOperation as exc:  # pragma: no cover - the regex admits only numbers
        raise SettingsError("%s %r is not a concentration." % (where, text), hint=hint) from exc


def format_concentration(molar: float) -> str:
    for unit, scale in (("M", 1.0), ("mM", 1e-3), ("uM", 1e-6)):
        if molar >= scale or unit == "uM":
            return "%s %s" % (("%.6g" % (molar / scale)), unit)
    return "%s M" % molar  # pragma: no cover


def parse_component(text: str) -> Dict[str, Any]:
    """``'MgCl2=10mM'`` -> ``{'name': 'MgCl2', 'concentration_m': 0.01}``."""
    name, sep, amount = str(text or "").partition("=")
    if not sep or not name.strip():
        raise SettingsError("--component %r must be NAME=CONC, e.g. MgCl2=10mM." % text)
    return {"name": name.strip(),
            "concentration_m": parse_concentration(amount, "--component %s" % name.strip())}


def read_fasta(path: Path) -> Tuple[str, str]:
    """The header and sequence of a one-record FASTA file."""
    path = Path(path).expanduser()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise SettingsError("Could not read FASTA %s: %s" % (path, exc)) from exc
    headers = [line for line in lines if line.startswith(">")]
    if len(headers) > 1:
        raise SettingsError("%s has %d records; give a FASTA file with one sequence." % (
            path, len(headers)))
    sequence = "".join(re.sub(r"\s+", "", line) for line in lines
                       if line.strip() and not line.startswith((">", ";")))
    if not sequence:
        raise SettingsError("%s has no sequence." % path)
    return (headers[0][1:].strip() if headers else ""), sequence


# ------------------------------------------------------------------ entries

def _id_or_error(func, *args) -> str:
    try:
        return func(*args)
    except ids.IdError as exc:
        raise SettingsError(str(exc)) from exc


def construct_entry(*, name: str, sequence: str, disp_name: Optional[str] = None) -> Dict[str, Any]:
    if not str(name or "").strip():
        raise SettingsError("A construct needs --name.")
    written = re.sub(r"\s+", "", str(sequence or ""))
    entry_id = _id_or_error(ids.construct_id, written)
    return {"id": entry_id, "type": "construct", "name": name.strip(),
            "disp_name": (disp_name or name).strip(), "sequence": written}


def buffer_entry(*, name: str, ph: float, components: Iterable[str] = ()) -> Dict[str, Any]:
    try:
        ph_value = float(ph)
    except (TypeError, ValueError):
        raise SettingsError("--ph %r is not a number." % (ph,)) from None
    if not 0.0 <= ph_value <= 14.0:
        raise SettingsError("--ph %s is outside 0-14." % ph_value)
    parsed = [parse_component(item) for item in components]
    names = [item["name"].lower() for item in parsed]
    duplicate = next((n for n in names if names.count(n) > 1), None)
    if duplicate:
        raise SettingsError("--component %r is given twice." % duplicate)
    # Sorted, so the same buffer typed in another order is the same entry.
    parsed.sort(key=lambda item: item["name"].lower())
    return {"id": _id_or_error(ids.named_id, "buffer", name), "type": "buffer",
            "name": str(name).strip(), "ph": ph_value, "components": parsed}


def additive_entry(*, name: str, kind: str) -> Dict[str, Any]:
    if kind not in ADDITIVE_KINDS:
        raise SettingsError("--kind %r is not one of %s.%s" % (
            kind, ", ".join(ADDITIVE_KINDS), suggest(str(kind), ADDITIVE_KINDS)))
    return {"id": _id_or_error(ids.named_id, "additive", name), "type": "additive",
            "name": str(name).strip(), "kind": kind}


def probe_entry(*, name: str) -> Dict[str, Any]:
    return {"id": _id_or_error(ids.named_id, "probe", name), "type": "probe",
            "name": str(name).strip()}


def person_entry(*, name: str, netid: str) -> Dict[str, Any]:
    return {"id": _id_or_error(ids.named_id, "person", netid), "type": "person",
            "name": str(name).strip(), "netid": netid}


def sequencing_run_entry(*, run_name: str, date: str, sequencer: str, run_manager: str) -> Dict[str, Any]:
    """A sequencing run: its run_name (the ID is a slug of it), date (YYMMDD), sequencer and run manager."""
    values = {"run_name": run_name, "date": date, "sequencer": sequencer, "run_manager": run_manager}
    for key, value in values.items():
        if not str(value or "").strip():
            raise SettingsError("A sequencing run needs --%s." % key.replace("_", "-"))
    values = {key: str(value).strip() for key, value in values.items()}
    return dict({"id": _id_or_error(ids.run_id, values["run_name"]), "type": "sequencing_run"}, **values)


def content(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in entry.items() if key not in META_FIELDS}


def _readable(key: str, value: Any) -> str:
    if key == "components" and isinstance(value, list):
        return "[%s]" % ", ".join("%s %s" % (format_concentration(c["concentration_m"]), c["name"])
                                  for c in value if isinstance(c, dict))
    return repr(value)


def _same(kind: str, key: str, stored: Any, new: Any) -> bool:
    if kind == "construct" and key == "sequence":
        # The ID already ignores case, whitespace and U/T, so a sequence that
        # differs only in those is the same construct, not a conflict; the
        # stored spelling is kept.
        try:
            return ids.normalize_sequence(stored) == ids.normalize_sequence(new)
        except ids.IdError:
            return stored == new
    return stored == new


def _differences(existing: Dict[str, Any], new: Dict[str, Any]) -> List[str]:
    kind = str(new.get("type") or existing.get("type") or "")
    keys = list(dict.fromkeys(list(content(existing)) + list(content(new))))
    return ["%s: %s in the registry, %s here" % (
        key, _readable(key, existing.get(key)), _readable(key, new.get(key)))
        for key in keys if not _same(kind, key, existing.get(key), new.get(key))]


def read_entry(path: Path) -> Dict[str, Any]:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SettingsError("Could not read registry entry %s: %s" % (path, exc)) from exc
    if not isinstance(data, dict) or data.get("id") != Path(path).stem:
        raise SettingsError("Registry entry %s is malformed (its id must match the file name)."
                            % path, hint="Fix or remove the file by hand.")
    return data


def add_entry(lab_root: Path, entry: Dict[str, Any], *, added_by: str,
              now: Optional[str] = None) -> RegistryResult:
    """Write ``entry`` unless an identical one exists; refuse a different one."""
    from nerd.settings.user import utc_now

    kind = entry["type"]
    path = entry_path(lab_root, kind, entry["id"])
    if path.exists():
        existing = read_entry(path)
        differences = _differences(existing, entry)
        if not differences:
            return RegistryResult("unchanged", kind, entry["id"], path, existing)
        how = ("the ID comes from the sequence, so this sequence is already registered "
               "as %r" % existing.get("name")) if kind == "construct" else \
            ("the ID comes from the run name, so correct the date, sequencer or run manager to match, "
             "or use the existing entry") if kind == "sequencing_run" else \
            "the ID comes from the name, so pick another name or use the existing entry"
        raise SettingsError(
            "%s %s is already in the registry with different content: %s." % (
                kind, entry["id"], "; ".join(differences)),
            hint="Registry entries are never changed in place: %s (%s)." % (how, path))
    stored = dict(entry, added_by=added_by, added_at=now or utc_now())
    atomic_write_text(path, yaml.safe_dump(stored, sort_keys=False, allow_unicode=True))
    return RegistryResult("added", kind, entry["id"], path, stored)


def list_entries(lab_root: Path, kind: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every entry (of one type), sorted by type then name.

    A file that cannot be read is listed with an ``error`` instead of
    stopping the listing.
    """
    kinds = [normalize_kind(kind)] if kind else list(REGISTRY_TYPES)
    entries: List[Dict[str, Any]] = []
    for each in kinds:
        folder = Path(lab_root) / REGISTRY_DIR / REGISTRY_TYPES[each]
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.yaml")):
            if path.name.startswith((".", "~")):
                continue
            try:
                entry = read_entry(path)
            except SettingsError as exc:
                entry = {"id": path.stem, "type": each, "error": str(exc)}
            entry["path"] = str(path)
            entries.append(entry)
    order = list(REGISTRY_TYPES)
    entries.sort(key=lambda item: (order.index(item.get("type", "construct"))
                                   if item.get("type") in order else len(order),
                                   str(item.get("name") or item.get("run_name") or "").lower(), item["id"]))
    return entries


def describe(entry: Dict[str, Any]) -> str:
    """One line of the fields that tell entries of a type apart."""
    if entry.get("error"):
        return "ERROR: %s" % entry["error"]
    kind = entry.get("type")
    if kind == "construct":
        sequence = str(entry.get("sequence", ""))
        short = sequence if len(sequence) <= 24 else sequence[:21] + "..."
        return "%s, %d nt, %s" % (entry.get("disp_name"), len(sequence), short)
    if kind == "buffer":
        parts = ["pH %s" % entry.get("ph")]
        parts += ["%s %s" % (format_concentration(c["concentration_m"]), c["name"])
                  for c in entry.get("components") or []]
        return ", ".join(parts)
    if kind == "additive":
        return str(entry.get("kind"))
    if kind == "person":
        return str(entry.get("netid"))
    if kind == "sequencing_run":
        return "%s, %s, %s" % (entry.get("date"), entry.get("sequencer"), entry.get("run_manager"))
    return ""
