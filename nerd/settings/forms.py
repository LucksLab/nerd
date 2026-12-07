"""Form fields built from a spec model: what a settings form shows for each key.

A :class:`FormField` describes one settable key of a workflow or engine
spec (its kind of input, meaning, units, choices and default) and, once
filled in, its current value and where that value came from. The terminal
form (:func:`nerd.prompts.edit_form`) and the web UI render the same list,
so neither holds its own copy of the spec.
"""

from __future__ import annotations

from dataclasses import dataclass
import enum
import typing
from typing import Any, Dict, Iterable, List, Optional, Type

from nerd.specs.base import choices_of, field_docs

#: Field kinds, from the simplest input to the most general.
KINDS = ("bool", "choice", "int", "float", "str", "list", "value")


@dataclass
class FormField:
    """One key of a form: how to ask for it, and its current value."""

    key: str
    kind: str
    type: str
    meaning: str = ""
    default: Any = None
    choices: Optional[List[Any]] = None
    units: Optional[str] = None
    optional: bool = True
    #: The value set by a layer (None when only the default applies).
    value: Any = None
    #: spec (nothing sets it), lab or experiment.
    source: str = "spec"
    #: The file the value came from ("" for the spec).
    origin: str = ""

    @property
    def effective(self) -> Any:
        return self.value if self.value is not None else self.default

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key, "kind": self.kind, "type": self.type, "meaning": self.meaning,
            "default": _plain(self.default), "choices": _plain(self.choices), "units": self.units,
            "optional": self.optional, "value": _plain(self.value), "effective": _plain(self.effective),
            "source": self.source, "origin": self.origin,
        }


def _plain(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _non_none(annotation: Any) -> List[Any]:
    origin = typing.get_origin(annotation)
    if origin is typing.Union or str(origin) == "<class 'types.UnionType'>":
        return [arg for arg in typing.get_args(annotation) if arg is not type(None)]
    return [annotation]


def _is_str_list(annotation: Any) -> bool:
    if typing.get_origin(annotation) in (list, List):
        args = typing.get_args(annotation)
        return bool(args) and args[0] is str
    return False


def kind_of(annotation: Any) -> Optional[str]:
    """The input kind for a spec annotation; None for free-form mappings (not in forms)."""
    if choices_of(annotation):
        return "choice"
    options = _non_none(annotation)
    if len(options) == 1:
        only = options[0]
        if typing.get_origin(only) in (dict, typing.Dict) or only in (dict, Any) \
                or typing.get_origin(only) is typing.Mapping:
            return None
        if isinstance(only, type) and issubclass(only, enum.Enum):
            return "choice"
        if only is bool:
            return "bool"
        if only is int:
            return "int"
        if only is float:
            return "float"
        if only is str:
            return "str"
        if _is_str_list(only):
            return "list"
        if typing.get_origin(only) in (list, List):
            return "value"
        return None
    if all(item is str or _is_str_list(item) for item in options):
        return "list"
    if any(typing.get_origin(item) in (dict, typing.Dict) for item in options):
        return None
    return "value"


def model_fields(model: Type[Any], *, prefix: str = "", skip: Iterable[str] = ()) -> List[FormField]:
    """One field per settable key of ``model``; nested models become dotted keys.

    Free-form mappings and lists of tables are left out (``nerd defaults
    set`` still sets them).
    """
    skipped = set(skip)
    fields: List[FormField] = []
    for doc in field_docs(model):
        if doc.name in skipped:
            continue
        key = "%s%s" % (prefix, doc.name)
        if doc.model is not None:
            if not doc.is_list:
                fields.extend(model_fields(doc.model, prefix=key + "."))
            continue
        kind = kind_of(doc.annotation)
        if kind is None:
            continue
        fields.append(FormField(
            key=key, kind=kind, type=doc.type, meaning=doc.meaning, default=_plain(doc.default),
            choices=_plain(doc.choices) if kind == "choice" else None, units=doc.units,
            optional=not doc.required,
        ))
    return fields
