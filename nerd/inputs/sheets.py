"""Turn sample sheets and create configs into what :func:`create_inputs` takes.

* :func:`inputs_from_sheet`: a :class:`~nerd.sheetbuilder.model.Sheet`
  (as ``nerd samples check`` loads it, or as the web UI holds it) to
  ``{"samples": [...]}``;
* :func:`load_sheet_inputs`: the same from a CSV or TSV file;
* :func:`read_create_config`: a create YAML (today's ``create:`` block,
  and an ``nmr_create:`` block) to the full mapping, with every sheet it
  names loaded.

Nothing here validates: :func:`create_inputs` checks every row, and its
issues point back at the sheet's line numbers (``row``) and file (``file``).
Each row carries its file, so a relative path in it resolves against the
sheet or YAML it is written in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import yaml

from nerd.errors import NerdUserError

#: Sheet column -> the sample key create_inputs takes.
SHEET_TO_SAMPLE: Dict[str, str] = {
    "sequencing_run_name": "sequencing_run",
    "sample_name": "sample_name",
    "fq_source": "fq_source",
    "fq_dir": "fq_dir",
    "r1_file": "r1_file",
    "r2_file": "r2_file",
    "reaction_group": "reaction_group",
    "temperature": "temperature_c",
    "replicate": "replicate",
    "reaction_time": "reaction_time_s",
    "probe": "probe",
    "probe_concentration": "probe_concentration_m",
    "RT": "rt_protocol",
    "treated": "treated",
    "buffer": "buffer",
    "construct": "construct",
    "done_by": "done_by",
    "additives": "additives",
    "varies": "varies",
}
#: A create block's keys -> input sections (create's own aliases included).
_CREATE_SECTIONS: Dict[str, str] = {
    "construct": "constructs", "constructs": "constructs",
    "buffer": "buffers", "buffers": "buffers",
    "additive": "additives", "additives": "additives",
    "probe": "probes", "probes": "probes",
    "sequencing_run": "sequencing_runs", "sequencing_runs": "sequencing_runs",
    "sample": "samples", "samples": "samples",
    "reaction_group": "reaction_groups", "reaction_groups": "reaction_groups",
    "derived_samples": "derived_samples",
}


class InputsConfigError(NerdUserError):
    """A create config or sheet that cannot be read at all."""

    hint = "Check the file; `nerd config validate FILE` reports what is wrong."


def inputs_from_sheet(sheet: Any, sheet_path: Optional[Union[str, Path]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Sample rows for :func:`create_inputs` from a sheet.

    ``sheet_path`` is the file the sheet is (or will be) written in: a
    relative ``fq_dir`` resolves against it. Each row's ``row`` is its uid,
    which :func:`nerd.samples.load_sheet` sets to the line number.
    """
    samples = []
    file = str(Path(sheet_path).expanduser().resolve()) if sheet_path is not None else None
    for row in sheet.rows:
        sample: Dict[str, Any] = {}
        for column, key in SHEET_TO_SAMPLE.items():
            value = row.get(column)
            text = "" if value is None else str(value).strip()
            if text and text != "NaN":
                sample[key] = text
        if not sample:
            continue
        sample["row"] = row.uid
        if file is not None:
            sample["file"] = file
        samples.append(sample)
    return {"samples": samples}


def load_sheet_inputs(path: Union[str, Path]) -> Dict[str, List[Dict[str, Any]]]:
    """:func:`inputs_from_sheet` for a samples CSV or TSV (as ``nerd samples check`` reads it)."""
    from nerd.samples.check import load_sheet

    sheet_path = Path(path).expanduser().resolve()
    if not sheet_path.is_file():
        raise InputsConfigError("Sample sheet %s does not exist." % sheet_path)
    sheet, _ = load_sheet(sheet_path)
    return inputs_from_sheet(sheet, sheet_path)


def _table_rows(path: Path) -> List[Dict[str, Any]]:
    """Rows of a constructs, buffers or sequencing runs sheet, keyed by header."""
    from nerd.samples.table import read_table

    _, raw_rows = read_table(path)
    rows = []
    for line, raw in raw_rows:
        row = {str(key).strip(): (value or "").strip() for key, value in raw.items()
               if key is not None and str(key).strip()}
        row = {key: value for key, value in row.items() if value not in ("", "NaN")}
        if row:
            row.update(row=line, file=str(path))
            rows.append(row)
    return rows


def _rows(value: Any, section: str, origin: Path) -> List[Any]:
    """A section's rows: a list or mapping written in the YAML, or a sheet it names."""
    from nerd.utils.config import ConfigPathError, resolve_relative

    if isinstance(value, str):
        try:
            sheet = Path(resolve_relative(value, origin))
        except ConfigPathError as exc:
            raise InputsConfigError(str(exc)) from None
        if not sheet.is_file():
            raise InputsConfigError("%s: the %s sheet %r resolves to %s, which does not exist." % (
                origin, section, value, sheet),
                hint="A relative path resolves against the YAML it is written in.")
        if section == "samples":
            return load_sheet_inputs(sheet)["samples"]
        return _table_rows(sheet)
    items = [value] if isinstance(value, Mapping) else list(value or [])
    rows = []
    for item in items:
        if isinstance(item, Mapping) and "file" not in item:
            item = dict(item, file=str(origin))
        rows.append(item)
    return rows


def read_create_config(path: Union[str, Path]) -> Dict[str, Any]:
    """The inputs a create YAML describes, for :func:`create_inputs`.

    Reads the ``create:`` block (constructs, buffers, additives, probes,
    sequencing_runs, samples, reaction_groups; each a list, a mapping or a
    sheet path) and the ``nmr_create:`` block's ``reactions``. A key the
    block does not know is passed on, so create_inputs reports it with the
    sections it does know.
    """
    origin = Path(path).expanduser().resolve()
    try:
        data = yaml.safe_load(origin.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise InputsConfigError("Could not read %s: %s" % (origin, exc)) from None
    if not isinstance(data, Mapping):
        raise InputsConfigError("%s is not a mapping of blocks (create:, nmr_create:)." % origin)
    create = data.get("create")
    nmr = data.get("nmr_create")
    if create is None and nmr is None:
        raise InputsConfigError("%s has no create: or nmr_create: block." % origin)
    inputs: Dict[str, Any] = {}
    if create is not None:
        if not isinstance(create, Mapping):
            raise InputsConfigError("%s: create: must be a mapping." % origin)
        for key, value in create.items():
            section = _CREATE_SECTIONS.get(str(key), str(key))
            if section in inputs:
                raise InputsConfigError("%s: create: gives %s twice (as %s)." % (origin, section, key))
            inputs[section] = _rows(value, section, origin) if section in _CREATE_SECTIONS.values() else value
    if nmr is not None:
        if not isinstance(nmr, Mapping) or "reactions" not in nmr:
            raise InputsConfigError("%s: nmr_create: needs a reactions list." % origin)
        inputs["nmr_reactions"] = _rows(nmr["reactions"], "nmr_reactions", origin)
    return inputs


__all__ = ["inputs_from_sheet", "load_sheet_inputs", "read_create_config", "InputsConfigError", "SHEET_TO_SAMPLE"]
