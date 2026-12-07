"""Building blocks for workflow and engine specs.

Every YAML block nerd reads is described by a :class:`StrictModel`. A model
rejects keys it does not declare (with a did-you-mean suggestion), and keys
listed in ``RENAMED`` or ``REMOVED`` fail with a message naming the
replacement. Specs validate; tasks still read the raw mapping, so a spec
never changes the values a task sees.

Field metadata used by ``describe``, ``config init`` and the generated docs:

* ``description``: one line of meaning;
* ``json_schema_extra={"units": ..., "example": ..., "template": True}``:
  ``template`` fields are written uncommented (with ``example``) by
  ``nerd config init``.
"""

from __future__ import annotations

from difflib import get_close_matches
import enum
import typing
import warnings
from typing import Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Tuple, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError, PydanticUndefined


# Filters name a ``construct``; that shadows BaseModel.construct (deprecated in v2).
warnings.filterwarnings("ignore", message='Field name "construct"', category=UserWarning)


def suggest(value: str, choices: Iterable[str]) -> str:
    """`` Did you mean 'x'?`` for the closest choice, or an empty string."""
    match = get_close_matches(str(value), sorted(str(c) for c in choices), n=1, cutoff=0.6)
    return " Did you mean %r?" % match[0] if match else ""


def opt(default: Any = PydanticUndefined, meaning: str = "", *, units: Optional[str] = None,
        example: Any = None, template: bool = False, **kwargs: Any) -> Any:
    """A documented spec field."""
    extra: Dict[str, Any] = {}
    if units:
        extra["units"] = units
    if example is not None:
        extra["example"] = example
    if template:
        extra["template"] = True
    if "default_factory" in kwargs:
        return Field(description=meaning, json_schema_extra=extra or None, **kwargs)
    return Field(default, description=meaning, json_schema_extra=extra or None, **kwargs)


class StrictModel(BaseModel):
    """A config block: unknown, renamed and removed keys are errors."""

    model_config = ConfigDict(
        extra="forbid", coerce_numbers_to_str=True, arbitrary_types_allowed=True,
        protected_namespaces=(),
    )

    #: Old spelling -> canonical spelling (relative to this block).
    RENAMED: ClassVar[Dict[str, str]] = {}
    #: Removed key -> what to do instead.
    REMOVED: ClassVar[Dict[str, str]] = {}
    #: When ``model_config["extra"] == "allow"``: what the extra keys mean.
    PASS_THROUGH: ClassVar[Optional[str]] = None

    @model_validator(mode="before")
    @classmethod
    def _check_keys(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        problems = key_problems(cls, data)
        if problems:
            raise PydanticCustomError("config_keys", "{detail}", {"detail": "\n".join(problems)})
        return data


def key_problems(model: Type[StrictModel], data: Mapping[str, Any]) -> List[str]:
    """Messages for every unknown, renamed or removed key in ``data``."""
    known = set(model.model_fields)
    allow_extra = model.model_config.get("extra") == "allow"
    problems: List[str] = []
    for raw_key in data:
        key = str(raw_key)
        if key in known:
            continue
        if key in model.RENAMED:
            problems.append("`%s` was renamed `%s`." % (key, model.RENAMED[key]))
        elif key in model.REMOVED:
            problems.append("`%s` was removed: %s" % (key, model.REMOVED[key]))
        elif not allow_extra:
            hint = suggest(key, known)
            if not hint:
                hint = (" Known keys: %s." % ", ".join(sorted(known))) if known else \
                    " This block takes no keys."
            problems.append("unknown key %r.%s" % (key, hint))
    return problems


class NoOptions(StrictModel):
    """This engine takes no options."""


# ---------------------------------------------------------------------------
# Error formatting
# ---------------------------------------------------------------------------

_TYPE_WORDS = {
    "string_type": "a string", "int_type": "an integer", "int_parsing": "an integer",
    "int_from_float": "an integer", "float_type": "a number", "float_parsing": "a number",
    "bool_type": "true/false", "bool_parsing": "true/false", "list_type": "a list",
    "dict_type": "a mapping", "model_type": "a mapping", "model_attributes_type": "a mapping",
    "literal_error": None, "missing": None,
}


def _clean_loc(loc: Tuple[Any, ...]) -> Tuple[Any, ...]:
    """Drop pydantic's union-branch tags (``str``, ``list[...]``) from a location."""
    cleaned = []
    for part in loc:
        if isinstance(part, int):
            cleaned.append(part)
            continue
        text = str(part)
        if "[" in text or "-" in text or text in {"str", "int", "float", "bool", "list", "dict", "none"}:
            continue
        if text[:1].isupper() and "_" not in text and any(c.islower() for c in text):
            continue  # a model class name used as a union tag
        cleaned.append(text)
    return tuple(cleaned)


def format_loc(prefix: str, loc: Tuple[Any, ...]) -> str:
    text = prefix
    for part in loc:
        if isinstance(part, int):
            text += "[%d]" % part
        else:
            text += ".%s" % part if text else str(part)
    return text


def format_errors(exc: ValidationError, prefix: str) -> List[str]:
    """One readable line per problem, with union alternatives merged."""
    grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for error in exc.errors(include_url=False):
        grouped.setdefault(_clean_loc(tuple(error["loc"])), []).append(error)
    lines: List[str] = []
    for loc, errors in grouped.items():
        where = format_loc(prefix, loc)
        plain = [e for e in errors if e["type"] == "plain"]
        if plain:
            lines.extend(str(e["msg"]) for e in plain)
            continue
        custom = [e for e in errors if e["type"] == "config_keys"]
        if custom:
            for error in custom:
                for line in str(error["msg"]).split("\n"):
                    lines.append("%s: %s" % (where, line))
            continue
        if any(e["type"] == "missing" for e in errors):
            lines.append("%s is required." % where)
            continue
        if len(errors) == 1 or not all(e["type"] in _TYPE_WORDS for e in errors):
            error = errors[0]
            message = str(error["msg"])
            if message.startswith("Value error, "):
                message = message[len("Value error, "):]
            if error["type"] in {"value_error", "assertion_error"} or error["type"] not in _TYPE_WORDS \
                    or error["type"] == "literal_error":
                lines.append("%s: %s" % (where, message) if where else message)
            else:
                lines.append("%s must be %s (got %r)." % (
                    where, _TYPE_WORDS[error["type"]], error.get("input")))
            continue
        words = []
        for error in errors:
            word = _TYPE_WORDS.get(error["type"])
            if word and word not in words:
                words.append(word)
        lines.append("%s must be %s (got %r)." % (
            where, " or ".join(words), errors[0].get("input")))
    return lines


# ---------------------------------------------------------------------------
# Introspection for describe, templates and generated docs
# ---------------------------------------------------------------------------

def _is_model(tp: Any) -> bool:
    return isinstance(tp, type) and issubclass(tp, BaseModel)


def type_label(annotation: Any) -> str:
    """A short human type, e.g. ``list[str | int] | str``."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if annotation is type(None):
        return "null"
    if annotation is Any:
        return "any"
    if origin is typing.Literal:
        return " | ".join(repr(a) if not isinstance(a, str) else a for a in args)
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        parts = [type_label(a) for a in args if a is not type(None)]
        return " | ".join(dict.fromkeys(parts))
    if origin in (list, List, tuple, Tuple):
        inner = type_label(args[0]) if args else "any"
        return "list[%s]" % inner
    if origin in (dict, Dict, Mapping):
        return "mapping"
    if _is_model(annotation):
        return "mapping"
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return " | ".join(str(m.value) for m in annotation)
    if isinstance(annotation, type):
        return {"str": "str", "int": "int", "float": "number", "bool": "bool"}.get(
            annotation.__name__, annotation.__name__)
    return str(annotation)


def choices_of(annotation: Any) -> Optional[List[Any]]:
    origin = typing.get_origin(annotation)
    if origin is typing.Literal:
        return list(typing.get_args(annotation))
    if origin is typing.Union or str(origin) == "<class 'types.UnionType'>":
        for arg in typing.get_args(annotation):
            found = choices_of(arg)
            if found:
                return found
    return None


def nested_model(annotation: Any) -> Optional[Type[StrictModel]]:
    """The StrictModel inside ``annotation`` (directly, in a list, or optional)."""
    if _is_model(annotation):
        return annotation
    if typing.get_origin(annotation) in (dict, Dict, Mapping):
        return None
    for arg in typing.get_args(annotation):
        found = nested_model(arg)
        if found is not None:
            return found
    return None


def is_list_of_models(annotation: Any) -> bool:
    origin = typing.get_origin(annotation)
    if origin in (list, List):
        return nested_model(typing.get_args(annotation)[0]) is not None
    return any(is_list_of_models(arg) for arg in typing.get_args(annotation)
               if typing.get_origin(arg) in (list, List))


class FieldDoc:
    """Everything the docs say about one key."""

    def __init__(self, name: str, info: Any) -> None:
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
        self.name = name
        self.annotation = info.annotation
        self.type = type_label(info.annotation)
        self.required = info.is_required()
        if info.default_factory is not None:
            self.default = info.default_factory()
        else:
            self.default = None if info.default is PydanticUndefined else info.default
        self.meaning = info.description or ""
        self.units = extra.get("units")
        self.example = extra.get("example")
        self.template = bool(extra.get("template"))
        self.choices = choices_of(info.annotation)
        self.model = nested_model(info.annotation)
        self.is_list = is_list_of_models(info.annotation)


def field_docs(model: Type[BaseModel]) -> List[FieldDoc]:
    return [FieldDoc(name, info) for name, info in model.model_fields.items()]


def all_field_names(model: Type[BaseModel], seen: Optional[set] = None) -> set:
    """Every key declared in ``model`` and its nested models."""
    seen = set() if seen is None else seen
    names = set(model.model_fields)
    for doc in field_docs(model):
        if doc.model is not None and doc.model not in seen:
            seen.add(doc.model)
            names |= all_field_names(doc.model, seen)
    return names


def model_errors(model: Type[StrictModel], data: Any, prefix: str) -> List[str]:
    """Readable problems with ``data`` against ``model`` (empty when valid)."""
    try:
        model.model_validate(data if data is not None else {})
    except ValidationError as exc:
        return format_errors(exc, prefix)
    return []
