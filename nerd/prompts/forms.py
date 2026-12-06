"""A terminal form over a list of typed fields.

:func:`edit_form` shows a menu with one line per field (its value and where
the value came from), lets the person pick fields to change, and returns
only what changed. :func:`ask_field` asks for one field by its kind.

A field is any object with these attributes (duck typed, so front ends and
services need not import this module; :class:`nerd.settings.forms.FormField`
is the one nerd builds from a spec):

=============  ==========================================================
``key``        dotted name, e.g. ``params.dms_mode``
``kind``       ``bool``, ``choice``, ``int``, ``float``, ``str``, ``list``
               (a list of strings) or ``value`` (any TOML value)
``value``      the current value (None when nothing sets it)
``default``    the spec default (shown, and used when value is None)
``meaning``    one line saying what it does
``choices``    the allowed values for ``choice``
``units``      units, or None
``optional``   True when the field may be left unset
``source``     where ``value`` came from (``spec``, ``lab``, ``experiment``...)
=============  ==========================================================
"""

from __future__ import annotations

import json
import tomllib
from typing import Any, Callable, Dict, Iterable, List, Optional

from nerd.prompts.core import Choice, confirm, integer, number, say, select, text


class _Unset:
    """Marks a key the form removes, so the lower layer's value applies again."""

    def __repr__(self) -> str:
        return "UNSET"


#: The value :func:`edit_form` returns for a key the person cleared.
UNSET: Any = _Unset()
_SAVE = object()
_CANCEL = object()
_NONE_CHOICE = object()


def show(value: Any) -> str:
    """A value as the TOML files spell it (true, not True; strings unquoted)."""
    if value is None:
        return "-"
    if value is UNSET:
        return "(unset)"
    if isinstance(value, (bool, list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def parse_value(raw: str) -> Any:
    """A typed value from text: TOML syntax (true, 3, 1e-3, [1, 2], "x"), else the text itself."""
    text_value = raw.strip()
    try:
        return tomllib.loads("v = %s" % text_value)["v"]
    except tomllib.TOMLDecodeError:
        return text_value


def _current(field: Any) -> Any:
    value = getattr(field, "value", None)
    return value if value is not None else getattr(field, "default", None)


def _question(field: Any) -> str:
    units = getattr(field, "units", None)
    return "%s%s" % (field.key, " (%s)" % units if units else "")


def _instruction(field: Any) -> Optional[str]:
    meaning = getattr(field, "meaning", "") or ""
    return meaning or None


def ask_field(field: Any, current: Any = None) -> Any:
    """Ask for one field's new value, starting from ``current``.

    Returns the new value, or :data:`UNSET` when an optional field is
    cleared (an empty answer, or "(none)" in a list of choices).
    """
    kind = getattr(field, "kind", "str")
    optional = bool(getattr(field, "optional", True))
    start = current if current is not None and current is not UNSET else _current(field)
    question = _question(field)
    meaning = _instruction(field)
    if meaning:
        say("  %s" % meaning)
    if kind == "bool":
        return confirm(question, default=bool(start))
    if kind == "choice":
        options = [Choice(show(item), item) for item in (getattr(field, "choices", None) or [])]
        if optional:
            options.append(Choice("(none)", _NONE_CHOICE, description="Leave it unset."))
        picked = select(question, options, default=start)
        return UNSET if picked is _NONE_CHOICE else picked
    hint = "Empty to leave it unset." if optional else None
    if kind == "int":
        found = integer(question, default=start, instruction=hint, allow_empty=optional)
        return UNSET if found is None else found
    if kind == "float":
        found = number(question, default=start, instruction=hint, allow_empty=optional)
        return UNSET if found is None else found
    if kind == "list":
        shown = ", ".join(str(item) for item in start) if isinstance(start, list) else (
            "" if start is None else str(start))
        raw = text(question, default=shown, allow_empty=optional,
                   instruction="Comma-separated. %s" % (hint or ""))
        items = [item.strip() for item in raw.split(",") if item.strip()]
        return items if items else UNSET
    if kind == "value":
        shown = "" if start is None else (json.dumps(start) if not isinstance(start, str) else start)
        raw = text(question, default=shown, allow_empty=optional,
                   instruction="A TOML value: true, 3, 0.5, [1, 2] or text. %s" % (hint or ""))
        return parse_value(raw) if raw else UNSET
    raw = text(question, default=start, allow_empty=optional, instruction=hint)
    return raw if raw else UNSET


def _title(field: Any, changes: Dict[str, Any]) -> str:
    if field.key in changes:
        return "%s = %s   (changed)" % (field.key, show(changes[field.key]))
    value = getattr(field, "value", None)
    source = getattr(field, "source", None) or "spec"
    if value is None:
        return "%s = %s   [default]" % (field.key, show(getattr(field, "default", None)))
    return "%s = %s   [%s]" % (field.key, show(value), source)


def _description(field: Any) -> str:
    parts = [getattr(field, "meaning", "") or ""]
    units = getattr(field, "units", None)
    if units:
        parts.append("Units: %s." % units)
    parts.append("Default: %s." % show(getattr(field, "default", None)))
    return " ".join(part for part in parts if part)


def edit_form(fields: Iterable[Any], *, message: str = "Choose a setting to change",
              validate: Optional[Callable[[Dict[str, Any]], Any]] = None,
              save_title: str = "Save and exit", cancel_title: str = "Cancel") -> Optional[Dict[str, Any]]:
    """Let the person change any of ``fields``; return ``{key: new value or UNSET}``.

    Only changed keys are returned ({} when nothing changed); None means
    cancelled. ``validate(changes)`` runs on save; a ValueError keeps the
    form open and shows its message.
    """
    items: List[Any] = list(fields)
    by_key = {field.key: field for field in items}
    changes: Dict[str, Any] = {}
    last: Any = None
    while True:
        choices = [Choice(_title(field, changes), field.key, description=_description(field))
                   for field in items]
        count = len(changes)
        choices.append(Choice(save_title, _SAVE, description=(
            "Save %d change%s." % (count, "" if count == 1 else "s") if count else "Nothing changed yet.")))
        choices.append(Choice(cancel_title, _CANCEL, description="Leave without saving."))
        picked = select(message, choices, default=last if last is not None else None)
        if picked is _CANCEL:
            return None
        if picked is _SAVE:
            if changes and validate is not None:
                try:
                    validate(dict(changes))
                except ValueError as exc:
                    say("  Not saved: %s" % exc)
                    continue
            return changes
        last = picked
        field = by_key[picked]
        new = ask_field(field, changes.get(picked, getattr(field, "value", None)))
        original = getattr(field, "value", None)
        if (new is UNSET and original is None) or (new is not UNSET and new == original):
            changes.pop(picked, None)
        else:
            changes[picked] = new
