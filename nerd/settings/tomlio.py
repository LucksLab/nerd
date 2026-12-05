"""Reading and atomically writing the small TOML files nerd owns.

nerd writes three TOML files: the user config, a lab's ``lab.toml`` and a
project's ``.nerd/project.toml``. They hold only strings, numbers, booleans,
lists of those, nested tables and arrays of tables, so a short writer is
enough and no dependency is needed. Every write is checked by parsing the
text back with :mod:`tomllib` before the file is replaced.

Writes are atomic: the text goes to a temporary file in the same folder,
which then replaces the target with :func:`os.replace`. A reader (another
nerd process, or Dropbox syncing the lab folder) sees the old file or the
new one, never half of one. The temporary name starts with ``.~``, a prefix
Dropbox treats as a temporary file and does not sync.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import tomllib
from typing import Any, Dict, List, Mapping, Optional

from nerd.settings.errors import SettingsError, SettingsFileUnavailable

_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def read_toml(path: Path, what: str) -> Dict[str, Any]:
    """Parse ``path``; a missing, unreadable or malformed file is a SettingsError."""
    try:
        with Path(path).open("rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        raise SettingsFileUnavailable("%s not found: %s" % (what, path)) from None
    except tomllib.TOMLDecodeError as exc:
        raise SettingsError("Malformed TOML in %s %s: %s" % (what, path, exc),
                            hint="Fix the file by hand; nerd will not overwrite it.") from exc
    except OSError as exc:
        raise SettingsFileUnavailable("Could not read %s %s: %s" % (what, path, exc)) from exc


def _key(key: Any) -> str:
    text = str(key)
    return text if _BARE_KEY.match(text) else json.dumps(text, ensure_ascii=False)


def _scalar(value: Any, where: str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        text = repr(value)
        # TOML needs a '.' or an exponent to read a float back as a float.
        return text if any(c in text for c in ".eE") else text + ".0"
    if isinstance(value, (str, os.PathLike)):
        return json.dumps(str(value), ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[%s]" % ", ".join(_scalar(item, where) for item in value)
    if isinstance(value, Mapping):
        # Only reached for a table inside a list of scalars' siblings; keep it
        # inline so the list stays one value.
        return "{%s}" % ", ".join("%s = %s" % (_key(k), _scalar(v, where)) for k, v in value.items())
    raise SettingsError("Cannot write %r at %s to TOML." % (value, where))


def _is_table_array(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and bool(value) and all(
        isinstance(item, Mapping) for item in value)


def _emit(lines: List[str], table: Mapping[str, Any], path: List[str]) -> None:
    scalars = [(k, v) for k, v in table.items()
               if v is not None and not isinstance(v, Mapping) and not _is_table_array(v)]
    tables = [(k, v) for k, v in table.items() if isinstance(v, Mapping)]
    arrays = [(k, v) for k, v in table.items() if _is_table_array(v)]
    where = ".".join(path) or "<root>"
    for key, value in scalars:
        lines.append("%s = %s" % (_key(key), _scalar(value, "%s.%s" % (where, key))))
    for key, value in tables:
        child = path + [_key(key)]
        has_scalars = any(v is not None and not isinstance(v, Mapping) and not _is_table_array(v)
                          for v in value.values())
        if has_scalars or not value:
            if lines:
                lines.append("")
            lines.append("[%s]" % ".".join(child))
        _emit(lines, value, child)
    for key, items in arrays:
        child = path + [_key(key)]
        for item in items:
            if lines:
                lines.append("")
            lines.append("[[%s]]" % ".".join(child))
            _emit(lines, item, child)


def dumps(data: Mapping[str, Any]) -> str:
    """Deterministic TOML for ``data``: scalars, then tables, then arrays of tables.

    ``None`` values are left out (TOML has no null).
    """
    lines: List[str] = []
    _emit(lines, data, [])
    return "\n".join(lines) + "\n"


def atomic_write_text(path: Path, text: str) -> Path:
    """Replace ``path`` with ``text`` in one step, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(".~%s.%d.tmp" % (path.name, os.getpid()))
    try:
        with temp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    return path


def write_toml(path: Path, data: Mapping[str, Any], *, header: Optional[str] = None,
               footer: Optional[str] = None) -> Path:
    """Write ``data`` as TOML atomically, after checking it parses back to ``data``.

    ``header`` and ``footer`` are comment blocks (each line is prefixed with
    ``# `` unless it already starts with ``#``).
    """
    body = dumps(data)
    try:
        parsed = tomllib.loads(body)
    except tomllib.TOMLDecodeError as exc:  # a writer bug, never user input
        raise SettingsError("nerd produced invalid TOML for %s: %s" % (path, exc)) from exc
    if parsed != _without_none(data):
        raise SettingsError("nerd could not write %s faithfully as TOML." % path)
    text = body
    if header:
        text = _comment(header) + "\n" + text
    if footer:
        text = text + "\n" + _comment(footer)
    return atomic_write_text(path, text)


def _comment(block: str) -> str:
    lines = []
    for line in block.strip("\n").splitlines():
        lines.append(line if line.startswith("#") or not line.strip() else "# " + line)
    return "\n".join(lines) + "\n"


def _without_none(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _without_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_without_none(item) for item in value]
    if isinstance(value, os.PathLike):
        return str(value)
    return value
