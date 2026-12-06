"""``nerd create samples SHEET.csv``: a create config built in memory from a sheet."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from nerd.utils.config import LoadedConfig, resolve_relative

SHEET_SUFFIXES = (".csv", ".tsv")


def is_sheet_path(path: Union[str, Path, None]) -> bool:
    return path is not None and Path(path).suffix.lower() in SHEET_SUFFIXES


class SheetConfig(LoadedConfig):
    """``{run: {label}, create: {samples: SHEET}}`` whose source is the sheet.

    It is also path-like (``os.fspath`` gives the sheet), so code that takes
    a config path -- project discovery, database resolution -- sees the
    sheet, exactly as it would see a YAML file next to it.
    """

    def __fspath__(self) -> str:
        return str(self.source_path)


def sheet_run_config(sheet: Union[str, Path], label: Optional[str] = None) -> SheetConfig:
    """Build the minimal create config for one sample sheet.

    ``run.label`` defaults to the sheet's file stem. The samples path is
    stored as written (the file name) in the authored view and resolved
    against the sheet itself, so the path rule is the same as for a YAML
    config sitting beside the sheet.
    """
    source = Path(sheet).expanduser().resolve()
    run_label = label if label else source.stem
    authored = {"run": {"label": run_label}, "create": {"samples": source.name}}
    config = SheetConfig(authored, source)
    config["create"] = {"samples": resolve_relative(source.name, source)}
    return config

