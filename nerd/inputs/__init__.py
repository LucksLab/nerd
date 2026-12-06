"""A project's inputs: the service that writes ``.nerd/inputs.sqlite``.

The project owner's inputs are registry copies (constructs, buffers,
additives, probes), sequencing runs, samples (one probing reaction and its
FASTQ pair each), reaction groups and NMR reactions. The CLI, the terminal
wizard and the web UI all import them through :func:`create_inputs`, which
returns a structured report instead of printing.

* :func:`create_inputs`: validate everything, then write it in one
  transaction (or nothing); ``dry_run=True`` returns the plan and issues.
* :func:`inputs_from_sheet`, :func:`load_sheet_inputs`: a sample sheet to
  the mapping ``create_inputs`` takes; :func:`read_create_config`: a create
  YAML (with the sheets it names) to the same.
* :func:`import_derived_samples`: derived-sample definitions (subsampled or
  filtered children of a sample, see :mod:`nerd.inputs.derived`), checked
  and written like the other inputs; ``create_inputs`` leaves them to it.
* :func:`resolve_input_path`: a usable path for a local path the store
  holds; local paths are stored relative to the experiment root
  (``experiment:../data``, see :mod:`nerd.inputs.paths`).
* :mod:`nerd.inputs.conditions`: parsing of additives (``ZTP:1mM;MgCl2:10mM``),
  ``varies``, replicates (``a`` is 1) and concentrations.

The mapping ``create_inputs`` takes has these sections, each a list of
mappings (keys are strict; old create spellings are accepted):

``constructs``
    name, sequence, disp_name, family, version, nt_info (a CSV path)
``buffers``
    name, pH, disp_name, composition (text), components (``MgCl2=10mM``)
``additives``
    name, kind (ligand, metal, other), default_unit
``probes``
    name, disp_name, solvent
``sequencing_runs``
    run_name, date, sequencer, run_manager
``samples``
    sample_name, sequencing_run, fq_source, fq_dir, r1_file, r2_file,
    construct, buffer, probe, additives, temperature_c,
    probe_concentration_m, reaction_time_s, treated, replicate,
    rt_protocol, done_by, reaction_group (``;`` between several), varies
``reaction_groups``
    label, varies, samples (optional: members named by sample_name or
    ``smp_`` ID, either rows of the same import or samples already in the
    project, ``;`` between several; a sample stays in its other groups)
``nmr_reactions``
    reaction_type, temperature_c, replicate, num_scans, time_per_read_min,
    total_kinetic_reads, total_kinetic_time_s, probe, probe_concentration_m,
    probe_solvent, substrate, substrate_concentration_m, buffer,
    nmr_machine, kinetic_data_dir, mnova_analysis_dir, raw_fid_dir,
    additives, trace_files (role -> path or {path, species})

Every row may also carry ``row`` (its line or position, for issues) and
``file`` (the file it is written in, for relative paths).
"""

from nerd.inputs.create import INPUTS_STORE, SECTIONS, create_inputs, inputs_store_path
from nerd.inputs.derived import DerivedReport, import_derived_samples
from nerd.inputs.issues import ERROR, WARNING, InputsReport, Issue
from nerd.inputs.paths import PROJECT_PREFIX, resolve_input_path
from nerd.inputs.sheets import (
    InputsConfigError, inputs_from_sheet, load_sheet_inputs, read_create_config,
)

__all__ = [
    "create_inputs", "inputs_store_path", "INPUTS_STORE", "SECTIONS", "InputsReport", "Issue",
    "ERROR", "WARNING", "inputs_from_sheet", "load_sheet_inputs", "read_create_config",
    "InputsConfigError", "resolve_input_path", "PROJECT_PREFIX", "import_derived_samples", "DerivedReport",
]
