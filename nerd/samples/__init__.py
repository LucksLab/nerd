"""Sample sheets from the terminal: a thin layer over ``nerd.sheetbuilder``.

``nerd samples infer`` builds a create-ready sample sheet from a FASTQ
directory and naming patterns; ``nerd samples check`` reads a sheet and
reports every problem ``nerd create samples`` would hit. Nothing here keeps
state between calls: the web UI's ``Session`` is not used.
"""
from .check import (  # noqa: F401
    build_catalog, check_sheet, load_sheet, project_catalog, report_exit_code,
)
from .infer import InferError, infer_sheet, list_tokens, parse_sets  # noqa: F401
from .runconfig import SHEET_SUFFIXES, SheetConfig, is_sheet_path, sheet_run_config  # noqa: F401
