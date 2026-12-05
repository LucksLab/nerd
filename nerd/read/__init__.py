"""Reading a nerd 0.3 project: every person's results, joined to the inputs, read-only.

A project is one inputs store and a results file per person
(``docs/design/store-schema.md``). This package reads them together and
never writes them:

* :func:`open_project_reader` returns one SQLite connection over every
  store, with TEMP views that join the files (:mod:`nerd.read.views`):
  ``v_results``, ``v_result_uses``, ``v_samples``, ``v_reaction_groups``,
  ``v_mut_count``, ``v_timecourse_rates``, ``v_tempgrad_fits``,
  ``v_tempgrad_points``, ``v_nmr_rates`` (each with an ``_all`` form), and
  the 0.2 names ``v_probe_modrates`` and ``v_probe_site_rates``.
* Reads use, for each (step, subject), the most recent usable result across
  everyone; :class:`Selection` filters by owner, version, task or result,
  or keeps every version (:mod:`nerd.read.select`).
* :func:`status_matrix` (:mod:`nerd.read.status`), the exports
  (:mod:`nerd.read.export`), :func:`check_references`
  (:mod:`nerd.read.check`) and :func:`describe_schema` / :func:`summarize`
  (:mod:`nerd.read.catalog`) are the data behind ``nerd status``,
  ``nerd export``, ``nerd db check`` and ``nerd db schema|summary``.

This is a package of its own, beside ``nerd.store`` (one file at a time)
and ``nerd.steps`` (writing results), because it is the only code that
reads many files at once, and the CLI, the web UI and ``nerd query`` all
reach the stores through it.
"""

from nerd.read.catalog import describe_schema, summarize
from nerd.read.check import CheckReport, ReferenceIssue, check_files, check_references
from nerd.read.export import (
    EXPORTS,
    MUT_COUNT_COLUMNS,
    NMR_COLUMNS,
    TEMPGRAD_COLUMNS,
    TIMECOURSE_COLUMNS,
    export_csv,
    mut_count_rows,
    nmr_rows,
    tempgrad_rows,
    timecourse_rows,
    write_csv,
)
from nerd.read.files import ProjectFiles, SkippedFile, StoreFile, project_files, store_file
from nerd.read.reader import ProjectReader, describe_files, open_project_reader, open_reader
from nerd.read.select import (
    DEFAULT_SELECTION,
    ReadError,
    Selection,
    latest_result,
    select_rows,
    selected_results,
)
from nerd.read.status import StatusMatrix, render_status, status_matrix, status_tables
from nerd.read.values import complete_rates
from nerd.read.views import PUBLIC_VIEWS, VIEW_DICTIONARY, VIEW_SUMMARIES

__all__ = [
    "open_project_reader", "open_reader", "ProjectReader", "describe_files",
    "project_files", "store_file", "StoreFile", "SkippedFile", "ProjectFiles",
    "Selection", "DEFAULT_SELECTION", "ReadError", "select_rows", "selected_results", "latest_result",
    "status_matrix", "status_tables", "render_status", "StatusMatrix",
    "EXPORTS", "MUT_COUNT_COLUMNS", "TIMECOURSE_COLUMNS", "TEMPGRAD_COLUMNS", "NMR_COLUMNS",
    "mut_count_rows", "timecourse_rows", "tempgrad_rows", "nmr_rows", "write_csv", "export_csv",
    "check_references", "check_files", "CheckReport", "ReferenceIssue",
    "describe_schema", "summarize", "complete_rates",
    "PUBLIC_VIEWS", "VIEW_DICTIONARY", "VIEW_SUMMARIES",
]
