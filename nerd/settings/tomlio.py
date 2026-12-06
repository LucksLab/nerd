"""Reading and atomically writing the small TOML files nerd owns.

nerd writes three TOML files: the user config, a lab's ``lab.toml`` and an
experiment's ``.nerd/experiment.toml``. They hold only strings, numbers, booleans,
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
               footer: Optional[str] = None, comments: Optional[Mapping[str, str]] = None) -> Path:
    """Write ``data`` as TOML atomically, after checking it parses back to ``data``.

    ``header`` and ``footer`` are comment blocks (each line is prefixed with
    ``# `` unless it already starts with ``#``). ``comments`` maps a table's
    dotted name (``qc.timecourse.residual_outlier_sd``) to a comment block
    written just above its ``[...]`` line.
    """
    body = dumps(data)
    for table, block in (comments or {}).items():
        marker = "[%s]\n" % table
        if marker not in body:
            raise SettingsError("nerd has a comment for table [%s], which %s does not have." % (table, path))
        body = body.replace(marker, _comment(block) + marker, 1)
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


def replace_table(path: Path, keys: List[str], value: Optional[Mapping[str, Any]], *,
                  header: Optional[str] = None, footer: Optional[str] = None) -> bool:
    """Replace the table at ``keys`` in a TOML file, keeping the rest of its text.

    ``value`` None (or empty) removes the table. Everything outside the
    table, comments included, is kept: the table's ``[a.b]`` section and its
    sub-sections are cut out and the new text goes where the first one was
    (else after its sibling tables, else before the comment block that ends
    the file). Comments inside the replaced sections go with them.

    The result is checked by parsing it back; when the line edit cannot be
    trusted (the table is written inline or with dotted keys, say) the whole
    file is rewritten from its data with ``header`` and ``footer``, losing
    its comments. Returns True when the file's comments were kept. Writes
    are atomic. A missing file is created.
    """
    from copy import deepcopy

    path = Path(path)
    keys = [str(key) for key in keys]
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    try:
        data = tomllib.loads(original) if original.strip() else {}
    except tomllib.TOMLDecodeError as exc:
        raise SettingsError("Malformed TOML in %s: %s" % (path, exc),
                            hint="Fix the file by hand; nerd will not overwrite it.") from exc
    expected = deepcopy(data)
    _set_table(expected, keys, dict(value) if value else None)
    expected = _without_none(expected)
    if not value:
        # Removing [a.b] leaves no empty [a] behind (a bare `[a]` header line may stay).
        _prune_empty(expected, keys[:-1])
    block = dumps(_nest(keys, _without_none(dict(value)))) if value else ""
    spliced = _splice(original, keys, block)
    if spliced is not None:
        try:
            parsed = tomllib.loads(spliced)
        except tomllib.TOMLDecodeError:
            parsed = None
        if parsed is not None and not value:
            _prune_empty(parsed, keys[:-1])
        if parsed == expected:
            atomic_write_text(path, spliced)
            return True
    write_toml(path, expected, header=header, footer=footer)
    return not _has_comments(original)


def _nest(keys: List[str], value: Any) -> Dict[str, Any]:
    nested: Any = value
    for key in reversed(keys):
        nested = {key: nested}
    return nested


def _set_table(data: Dict[str, Any], keys: List[str], value: Optional[Dict[str, Any]]) -> None:
    here = data
    for key in keys[:-1]:
        child = here.get(key)
        if not isinstance(child, dict):
            if value is None:
                return
            child = here[key] = {}
        here = child
    if value is None:
        here.pop(keys[-1], None)
    else:
        here[keys[-1]] = value


def _prune_empty(data: Dict[str, Any], keys: List[str]) -> None:
    """Drop the tables along ``keys`` that are empty, innermost first."""
    for depth in range(len(keys), 0, -1):
        here: Any = data
        for key in keys[:depth - 1]:
            here = here.get(key) if isinstance(here, dict) else None
        if isinstance(here, dict) and here.get(keys[depth - 1]) == {}:
            here.pop(keys[depth - 1])


_HEADER_LINE = re.compile(r"^\s*(\[\[?)\s*([^\[\]]+?)\s*(\]\]?)\s*(#.*)?$")


def _key_path(text: str) -> Optional[List[str]]:
    """``a."b c".d`` -> ['a', 'b c', 'd'] (None when it is not a TOML key)."""
    try:
        parsed = tomllib.loads("%s = 0" % text)
    except tomllib.TOMLDecodeError:
        return None
    found: List[str] = []
    here: Any = parsed
    while isinstance(here, dict) and len(here) == 1:
        key = next(iter(here))
        found.append(key)
        here = here[key]
    return found if here == 0 else None


def _is_trivia(line: str) -> bool:
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def _has_comments(text: str) -> bool:
    return any(line.strip().startswith("#") for line in text.splitlines())


def _headers(lines: List[str]) -> List[tuple]:
    """``(line index, key path)`` of each table header, skipping multi-line strings."""
    found = []
    quote: Optional[str] = None
    for index, line in enumerate(lines):
        if quote is not None:
            if line.count(quote) % 2 == 1:
                quote = None
            continue
        opened = next((q for q in ('"""', "'''") if line.count(q) % 2 == 1), None)
        if opened is not None:
            quote = opened
            continue
        match = _HEADER_LINE.match(line)
        if match and (match.group(1) == "[[") == (match.group(3) == "]]"):
            key = _key_path(match.group(2))
            if key is not None:
                found.append((index, key))
    return found


def _sections(lines: List[str]) -> List[tuple]:
    """``(start, end, key path)`` per header; ``end`` stops before trailing comments and blanks.

    Trailing comments usually introduce the next section (or are the file's
    footer), so they are not part of the section above them.
    """
    headers = _headers(lines)
    sections = []
    for number, (start, key) in enumerate(headers):
        end = headers[number + 1][0] if number + 1 < len(headers) else len(lines)
        while end > start + 1 and _is_trivia(lines[end - 1]):
            end -= 1
        sections.append((start, end, key))
    return sections


def _splice(text: str, keys: List[str], block: str) -> Optional[str]:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    sections = _sections(lines)
    owned = [(start, end) for start, end, key in sections if key[:len(keys)] == keys]
    removed = {index for start, end in owned for index in range(start, end)}
    kept: List[str] = []
    insert_at: Optional[int] = None
    for index, line in enumerate(lines):
        if index in removed:
            if insert_at is None:
                insert_at = len(kept)
            continue
        kept.append(line)
    if not block:
        return _tidy("".join(kept))
    if insert_at is None:
        remaining = _sections(kept)
        siblings = [end for start, end, key in remaining if key[:len(keys) - 1] == keys[:-1]
                    and len(keys) > 1]
        if siblings:
            insert_at = max(siblings)
        elif remaining:
            insert_at = len(kept)
            while insert_at > 0 and _is_trivia(kept[insert_at - 1]):
                insert_at -= 1
        else:
            insert_at = len(kept)
    before = kept[:insert_at]
    after = kept[insert_at:]
    new = block.splitlines(keepends=True)
    if before and before[-1].strip():
        new.insert(0, "\n")
    if after and after[0].strip():
        new.append("\n")
    return _tidy("".join(before + new + after))


def _tidy(text: str) -> str:
    """At most one blank line in a row, and one newline at the end."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n") + "\n" if text.strip() else ""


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
