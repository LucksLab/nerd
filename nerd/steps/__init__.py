"""The 0.3 steps: select inputs, run an engine, record results.

Each step has two halves, run around the engine:

* **select** (``select_<step>``) reads the inputs store and every results
  file, all read-only, and returns one :class:`~nerd.steps.common.Unit` per
  result the step would make: its subject, its settings, the inputs and
  results it uses, and the engine-ready data;
* **record** (``record_<step>``) writes one result per unit into the
  person's own results file (``.nerd/results/<netid>.sqlite``): header,
  uses, payload, QC rows, then status, in one transaction, holding the
  writer lease only for that transaction.

Between them, ``run_<step>`` (or, for mut_count, the command from
:func:`~nerd.steps.mut_count.mut_count_command`) runs the existing engine.

=================  ==============  ======================================
step               subject         one result per
=================  ==============  ======================================
mut_count          sample          sample
timecourse         reaction_group  time-axis reaction group
tempgrad           series          temperature series (key: see tempgrad)
nmr_kinetic_fit    nmr_reaction    NMR reaction
=================  ==============  ======================================

A step's inputs are opened through :class:`~nerd.steps.stores.Workspace`.
Excluding a sample from a result replaces 0.2's ``drop``: the result lists
it as a use with role ``excluded``.
"""

from nerd.steps.common import Recorded, Unit, claim, record
from nerd.steps.stores import Found, ResultsFiles, ResultsWriter, Workspace, results_path
from nerd.steps.mut_count import mut_count_command, record_mut_count, select_mut_count
from nerd.steps.timecourse import record_timecourse, run_timecourse, select_timecourse
from nerd.steps.tempgrad import record_tempgrad, run_tempgrad, select_tempgrad, series_key
from nerd.steps.nmr_kinetic_fit import record_nmr_kinetic_fit, run_nmr_fit, select_nmr_kinetic_fit

__all__ = [
    "Unit", "Recorded", "claim", "record", "Found", "ResultsFiles", "ResultsWriter", "Workspace", "results_path",
    "select_mut_count", "mut_count_command", "record_mut_count",
    "select_timecourse", "run_timecourse", "record_timecourse",
    "select_tempgrad", "run_tempgrad", "record_tempgrad", "series_key",
    "select_nmr_kinetic_fit", "run_nmr_fit", "record_nmr_kinetic_fit",
]
