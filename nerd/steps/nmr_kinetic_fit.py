"""The nmr_kinetic_fit step: one result per NMR reaction.

* :func:`select_nmr_kinetic_fit` picks reactions (by ID, or every reaction
  of the fit type's reaction_type) and the plugin settings.
* :func:`run_nmr_fit` copies the reaction's trace files into a work folder
  and runs the plugin, as 0.2's ``_nmr_common`` did.
* :func:`record_nmr_kinetic_fit` writes one ``nmr_fits`` row (fit_index 1)
  with its ``nmr_params`` and QC, or a failed result.

Degradation reactions (reaction_type ``deg``) are fitted with
``lmfit_deg`` from a ``decay_trace``; adduction reactions (``add``) with
``ode_lsq_ntp_add`` from a ``peak_trace`` and a ``dms_trace``, given the
substrate and probe concentrations.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from nerd import ids
from nerd.errors import ConfigError, SelectionError
from nerd.inputs.paths import resolve_input_path
from nerd.pipeline.plugins.nmr_fit_kinetics import FitRequest, FitResult, load_nmr_fit_plugin
from nerd.pipeline.plugins.nmr_fit_kinetics import qc as nmr_qc
from nerd.pipeline.plugins.nmr_fit_kinetics.base import available_plugins
from nerd.specs import model_errors
from nerd.specs.base import NoOptions, suggest
from nerd.steps.common import Recorded, Unit, insert_params, mark_existing, record
from nerd.steps.stores import Workspace
from nerd.store import results as R
from nerd.store import schema
from nerd.utils.config import require_file, resolve_relative

STEP = "nmr_kinetic_fit"
QC_WORKFLOW = "nmr_kinetic_fit"

#: fit_type -> (reaction_type, default plugin, default trace roles {plugin role: stored role}).
FIT_TYPES: Dict[str, tuple] = {
    "degradation": ("deg", "lmfit_deg", {"decay_trace": "decay_trace"}),
    "adduction": ("add", "ode_lsq_ntp_add", {"peak_trace": "peak_trace", "dms_trace": "dms_trace"}),
}


@dataclass
class NmrFitInput:
    """What the plugin needs for one reaction."""

    reaction_id: str
    label: str
    temperature_c: float
    traces: Dict[str, Path]          # plugin role -> trace file
    trace_species: Dict[str, Any]    # plugin role -> species recorded with the trace
    metadata: Dict[str, Any]
    species: str


def _plugin_options(plugin: str, options: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    plugins = available_plugins()
    cls = plugins.get(plugin)
    if cls is None:
        raise ConfigError("Unknown NMR fit plugin %r.%s" % (plugin, suggest(plugin, plugins)),
                          hint="Available: %s." % ", ".join(sorted(plugins)))
    options = {key: value for key, value in dict(options or {}).items() if value is not None}
    problems = model_errors(getattr(cls, "OPTIONS", NoOptions), options, "nmr_kinetic_fit.plugin_options")
    if problems:
        raise ConfigError(problems[0], hint="See 'nerd describe --engine %s'." % plugin)
    return options


def _reaction_rows(inputs, reaction_type: str, refs: Sequence[str]) -> List[Any]:
    if not refs:
        rows = inputs.execute("SELECT * FROM nmr_reactions WHERE reaction_type = ? "
                              "ORDER BY temperature_c, replicate, id", (reaction_type,)).fetchall()
        if not rows:
            raise SelectionError("No %s NMR reactions in the inputs." % reaction_type,
                                 hint="Import them with nerd create nmr (a config with an nmr_create: block) first.")
        return rows
    rows = []
    for ref in refs:
        text = str(ref).strip()
        if ids.is_id(text, "nmr_reaction"):
            row = inputs.execute("SELECT * FROM nmr_reactions WHERE id = ?", (text,)).fetchone()
        else:
            # kinetic_data_dir is the one unique, human-written field of a reaction.
            row = inputs.execute("SELECT * FROM nmr_reactions WHERE kinetic_data_dir = ? "
                                 "OR kinetic_data_dir LIKE ?", (text, "%/" + text)).fetchone()
        if row is None:
            raise SelectionError("No NMR reaction %r in the inputs." % text,
                                 hint="Use an nmr_ ID or the reaction's kinetic data folder name.")
        if row["reaction_type"] != reaction_type:
            raise SelectionError("NMR reaction %s is a %s reaction, not %s." % (text, row["reaction_type"],
                                                                               reaction_type),
                                 hint="Choose the fit_type that matches it.")
        rows.append(row)
    return list({str(r["id"]): r for r in rows}.values())


def select_nmr_kinetic_fit(
    ws: Workspace,
    *,
    fit_type: str,
    reactions: Iterable[str] = (),
    plugin: Optional[str] = None,
    plugin_options: Optional[Mapping[str, Any]] = None,
    species: Optional[Iterable[str]] = None,
    substrates: Optional[Iterable[str]] = None,
    model: Optional[str] = None,
    trace_roles: Optional[Mapping[str, str]] = None,
) -> List[Unit]:
    """One unit per reaction of ``fit_type`` (``degradation`` or ``adduction``).

    Without ``reactions``, every reaction of the matching reaction_type.
    ``species`` and ``substrates`` filter adduction reactions by the peak
    trace's species and the substrate, as in 0.2; for degradation,
    ``species`` names the species fitted (default: the probe's name).
    """
    key = str(fit_type or "").strip().lower()
    if key not in FIT_TYPES:
        raise ConfigError("fit_type must be degradation or adduction, not %r.%s" % (fit_type, suggest(key, FIT_TYPES)),
                          hint="Use degradation for deg reactions and adduction for add reactions.")
    reaction_type, default_plugin, default_roles = FIT_TYPES[key]
    plugin_name = str(plugin or default_plugin).strip().lower()
    options = _plugin_options(plugin_name, plugin_options)
    roles = dict(default_roles)
    roles.update({str(k): str(v) for k, v in (trace_roles or {}).items() if k})
    species_list = [str(s).strip() for s in (species or []) if str(s).strip()]
    substrate_list = [str(s).strip() for s in (substrates or []) if str(s).strip()]
    model_name = str(model or plugin_name)

    units = []
    for row in _reaction_rows(ws.inputs, reaction_type, list(reactions)):
        reaction_id = str(row["id"])
        traces = {str(t["role"]): t for t in ws.inputs.execute(
            "SELECT role, path, species FROM nmr_trace_files WHERE nmr_reaction_id = ?", (reaction_id,))}
        probe = ws.inputs.execute("SELECT name FROM probes WHERE id = ?", (row["probe_id"],)).fetchone()
        probe_name = str(probe[0]) if probe is not None else str(row["probe_id"])
        substrate = str(row["substrate"] or "").strip()
        if key == "adduction":
            if substrate_list and substrate not in substrate_list:
                continue
            peak = traces.get(roles.get("peak_trace", ""))
            peak_species = (peak["species"] or None) if peak is not None else None
            if species_list and peak_species not in species_list:
                continue
            species_value = peak_species or substrate or "ntp_probe"
        else:
            species_value = species_list[0] if species_list else (probe_name or "dms")
        metadata = {key_: row[key_] for key_ in row.keys()}
        metadata["probe"] = probe_name
        metadata["species"] = species_value
        if key == "adduction":
            metadata["ntp_conc"] = row["substrate_concentration_m"]
            metadata["dms_conc"] = row["probe_concentration_m"]
        files: Dict[str, Path] = {}
        trace_species: Dict[str, Any] = {}
        for plugin_role, stored_role in roles.items():
            trace = traces.get(stored_role)
            if trace is None:
                raise SelectionError("NMR reaction %s has no %s trace." % (row["kinetic_data_dir"], stored_role),
                                     hint="Import it in an nmr_create: block, or map trace_roles to a role it has.")
            # Stored relative to the project root; resolved where this computer sees it.
            files[plugin_role] = resolve_input_path(ws.project, str(trace["path"]))
            trace_species[plugin_role] = trace["species"]
        settings = {"fit_type": key, "plugin": plugin_name, "plugin_options": options,
                    "species": species_value, "model": model_name, "trace_roles": roles}
        data = NmrFitInput(reaction_id, str(row["kinetic_data_dir"]), float(row["temperature_c"]),
                           files, trace_species, metadata, species_value)
        units.append(mark_existing(ws, Unit(STEP, "nmr_reaction", reaction_id, data.label, settings,
                                            (R.Use("nmr_reaction", reaction_id, ""),), data)))
    if not units:
        raise SelectionError("No %s NMR reactions matched the species and substrate filters." % reaction_type,
                             hint="Check the species of the peak traces and the substrates.")
    return units


def run_nmr_fit(unit: Unit, work_dir: Path) -> FitResult:
    """Copy the traces into ``work_dir/inputs/reaction_<id>/`` and run the plugin."""
    data: NmrFitInput = unit.data
    settings = unit.settings
    staged: Dict[str, Path] = {}
    folder = Path(work_dir) / "inputs" / ("reaction_%s" % data.reaction_id)
    folder.mkdir(parents=True, exist_ok=True)
    for role, path in data.traces.items():
        if not path.expanduser().is_absolute():
            raise SelectionError("Trace %s of NMR reaction %s is the relative path %s." % (role, data.label, path),
                                 hint="Select the reaction again, so its stored path is resolved.")
        source = require_file(resolve_relative(str(path), None), "Trace %s of NMR reaction %s" % (role, data.label))
        staged[role] = folder / ("%s%s" % (role, Path(source).suffix or ".csv"))
        shutil.copy2(source, staged[role])
    plugin = load_nmr_fit_plugin(settings["plugin"], **dict(settings.get("plugin_options") or {}))
    metadata = dict(data.metadata)
    metadata["trace_species"] = dict(data.trace_species)
    return plugin.fit(FitRequest(reaction_id=data.reaction_id, files=staged, metadata=metadata, params={}))


def record_nmr_kinetic_fit(
    ws: Workspace,
    unit: Unit,
    result: Optional[FitResult],
    *,
    error: Optional[str] = None,
    thresholds: Optional[Mapping[str, Mapping[str, float]]] = None,
    task_id: Optional[str] = None,
    force: bool = False,
) -> Recorded:
    """Record one reaction's fit (or ``error``, a failed result)."""
    data: NmrFitInput = unit.data
    settings = unit.settings
    if error is not None or result is None:
        return record(ws, unit, workflow=QC_WORKFLOW, failure=error or "The plugin returned no fit.",
                      task_id=task_id, force=force)
    item = "reaction %s (%s)" % (data.reaction_id, data.label)
    observations = nmr_qc.fit_observations(result, item=item, entity=("nmr_reaction", data.reaction_id))
    entries = nmr_qc.fit_param_entries(result, species=settings["species"], model=settings["model"])
    finished = schema.utc_now()

    def payload(conn, result_id: str) -> None:
        conn.execute(
            "INSERT INTO nmr_fits (result_id, fit_index, plugin, model, species, params_json, status, "
            "finished_at) VALUES (?, 1, ?, ?, ?, ?, 'completed', ?)",
            (result_id, settings["plugin"], settings["model"], settings["species"],
             R.canonical_json(settings.get("plugin_options") or {}), finished),
        )
        insert_params(conn, "nmr_params", result_id, 1, entries, "nmr.%s" % settings["plugin"])

    return record(ws, unit, workflow=QC_WORKFLOW, payload=payload, observations=observations,
                  thresholds=thresholds, task_id=task_id, force=force)


__all__ = [
    "STEP", "QC_WORKFLOW", "FIT_TYPES", "NmrFitInput", "select_nmr_kinetic_fit", "run_nmr_fit",
    "record_nmr_kinetic_fit",
]
