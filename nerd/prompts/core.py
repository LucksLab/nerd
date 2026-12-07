"""When nerd may prompt, and thin wrappers over questionary.

nerd asks questions only in an interactive terminal: stdin and stdout are
both TTYs, and neither ``NERD_NO_INPUT`` nor the command's ``--no-input`` is
set (:func:`interactive`). Otherwise a command uses its flags, or stops with
:class:`NoInputError` naming the flag that would have answered the question
(:func:`missing`). Scripts, CI and agents therefore never hang on a prompt.

Each wrapper asks one question and returns a plain Python value:

* :func:`text`, :func:`integer`, :func:`number` and :func:`path` take a
  default and a validator;
* :func:`confirm` answers yes or no;
* :func:`select` and :func:`checkbox` take :class:`Choice` objects, plain
  strings or ``(title, value)`` pairs and return the chosen values (any
  Python object, not only strings).

A validator is a callable that raises :class:`ValueError` (every
:class:`~nerd.errors.NerdUserError` is one) with the message to show, or
returns False; anything else accepts the answer. Service-layer validators
such as :func:`nerd.settings.user.validate_netid` work unchanged.

Ctrl-C, or input that ends before a question is answered, raises
:class:`PromptCancelled`, which the CLI reports as one line.

Tests drive the wrappers with prompt_toolkit's pipe input and a dummy
output, the way questionary's own tests do::

    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    with create_pipe_input() as pipe:
        pipe.send_text("abc123\\r" "y")
        pipe.close()
        with prompt_io(input=pipe, output=DummyOutput()):
            netid = text("NetID")
            ok = confirm("Save?")

Keystrokes sent ahead are kept between questions (prompt_toolkit calls this
typeahead), so one pipe can answer a whole wizard. While :func:`prompt_io`
is active, :func:`interactive` treats the session as a terminal.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import (
    Any, Callable, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union,
)

from nerd.errors import NerdUserError

#: Set to any value but 0/false/no/off to turn every prompt off.
NO_INPUT_ENV = "NERD_NO_INPUT"
_FALSE = ("", "0", "false", "no", "off")

Validator = Callable[[Any], Any]


class NoInputError(NerdUserError):
    """A value is needed and nerd may not prompt for it.

    The message names the value; the hint names the flag that gives it.
    The CLI exits 2 (a usage error), as it does for a missing option.
    """

    exit_code = 2


class PromptCancelled(NerdUserError):
    """The person pressed Ctrl-C, or the input ended mid-question."""

    hint = "Nothing after the last answered question was saved; run the command again."


@dataclass
class Choice:
    """One option of :func:`select` or :func:`checkbox`.

    ``value`` defaults to ``title``; ``description`` is shown below the list
    while the option is highlighted; a ``disabled`` option shows that text
    and cannot be chosen.
    """

    title: str
    value: Any = None
    description: Optional[str] = None
    disabled: Optional[str] = None
    checked: bool = False

    def __post_init__(self) -> None:
        if self.value is None:
            self.value = self.title


ChoiceLike = Union[Choice, str, Tuple[str, Any]]

_IO: ContextVar[Optional[Tuple[Any, Any]]] = ContextVar("nerd_prompt_io", default=None)


# ------------------------------------------------------------------ when to ask

def no_input_env(environ: Optional[Mapping[str, str]] = None) -> bool:
    """True when ``NERD_NO_INPUT`` turns prompts off."""
    env = os.environ if environ is None else environ
    return str(env.get(NO_INPUT_ENV, "")).strip().lower() not in _FALSE


def _isatty(stream: Any) -> bool:
    try:
        return bool(stream is not None and stream.isatty())
    except (AttributeError, ValueError, OSError):  # closed or replaced streams
        return False


def interactive(no_input: bool = False, *, environ: Optional[Mapping[str, str]] = None,
                stdin: Any = None, stdout: Any = None) -> bool:
    """May nerd prompt now?

    False when ``no_input`` (the command's ``--no-input``) or
    ``NERD_NO_INPUT`` is set; True inside :func:`prompt_io`; otherwise True
    only when stdin and stdout are both TTYs.
    """
    if no_input or no_input_env(environ):
        return False
    if _IO.get() is not None:
        return True
    return _isatty(sys.stdin if stdin is None else stdin) and _isatty(
        sys.stdout if stdout is None else stdout)


def missing(what: str, flag: str, *, more: str = "") -> NoInputError:
    """The error for a value nerd would have asked for: ``raise missing("Your NetID", "--netid")``."""
    return NoInputError("%s is needed. nerd asks only in an interactive terminal (and not with "
                        "--no-input or %s), so give it as a flag.%s" % (what, NO_INPUT_ENV, more),
                        hint="Pass %s." % flag)


def approve(message: str, *, yes: bool = False, no_input: bool = False, default: bool = False,
            flag: str = "--yes", what: str = "This change") -> bool:
    """Ask before a change that needs a yes (for example to the shared lab file).

    True at once when ``yes`` (the command's ``--yes``) was passed. In a
    terminal it asks and returns the answer. Without one it raises
    :class:`NoInputError` naming ``flag``.
    """
    if yes:
        return True
    if not interactive(no_input):
        raise NoInputError("%s needs a yes. nerd asks only in an interactive terminal (and not "
                           "with --no-input or %s)." % (what, NO_INPUT_ENV),
                           hint="Pass %s to confirm it." % flag)
    return confirm(message, default=default)


@contextmanager
def prompt_io(input: Any = None, output: Any = None) -> Iterator[None]:
    """Send every question in this block to ``input``/``output``.

    For tests (a prompt_toolkit pipe input and ``DummyOutput``) and for
    front ends that host prompts themselves. Inside the block
    :func:`interactive` is True unless input is turned off.
    """
    token = _IO.set((input, output))
    try:
        yield
    finally:
        _IO.reset(token)


def _io_kwargs() -> dict:
    io = _IO.get()
    if not io:
        return {}
    kwargs = {}
    if io[0] is not None:
        kwargs["input"] = io[0]
    if io[1] is not None:
        kwargs["output"] = io[1]
    return kwargs


# ------------------------------------------------------------------ output

def say(message: str = "", *, err: bool = False) -> None:
    """Print one block of text for the person at the terminal (stdout by default)."""
    import typer

    typer.echo(message, err=err)


#: Widest a wrapped note gets, even in a wide terminal.
MAX_WIDTH = 92


def _wrapped(message: str, indent: str) -> str:
    import shutil
    import textwrap

    width = min(shutil.get_terminal_size((80, 24)).columns, MAX_WIDTH) - len(indent)
    lines = []
    for paragraph in str(message).split("\n"):
        lines.extend(textwrap.wrap(paragraph, width=max(width, 30), break_long_words=False,
                                   break_on_hyphens=False) or [""])
    return "\n".join(indent + line if line else "" for line in lines)


def section(title: str) -> None:
    """Start a group of questions: a blank line, then ``title`` in bold."""
    import typer

    typer.echo("")
    typer.echo(typer.style(title, bold=True))


def note(message: str) -> None:
    """An explanation before a question: indented, wrapped to the terminal, dimmed."""
    import typer

    typer.echo(typer.style(_wrapped(message, "  "), dim=True))


def info(message: str) -> None:
    """What just happened (a connection made, folders created): indented, not wrapped,
    so paths and commands in it copy whole."""
    import typer

    typer.echo("\n".join("  " + line if line else "" for line in str(message).split("\n")))


def tilde(path: Any) -> str:
    """``path`` with the home folder written as ``~``, to keep questions on one line."""
    text_path = str(path)
    home = str(Path.home())
    if text_path == home or text_path.startswith(home + os.sep):
        return "~" + text_path[len(home):]
    return text_path


# ------------------------------------------------------------------ asking

def _ask(question: Any) -> Any:
    try:
        return question.unsafe_ask()
    except KeyboardInterrupt:
        raise PromptCancelled("Cancelled.") from None
    except EOFError:
        raise PromptCancelled("The input ended before the question was answered.") from None


def _check(validate: Optional[Validator], value: Any) -> Union[bool, str]:
    """questionary's validator protocol: True, or the message to show."""
    if validate is None:
        return True
    try:
        result = validate(value)
    except ValueError as exc:
        return str(exc) or "Not a valid answer."
    if result is False:
        return "Not a valid answer."
    return True


def _text_validator(validate: Optional[Validator], allow_empty: bool,
                    convert: Optional[Callable[[str], Any]] = None) -> Callable[[str], Union[bool, str]]:
    def check(raw: str) -> Union[bool, str]:
        value = raw.strip()
        if not value:
            return True if allow_empty else "Enter a value."
        if convert is not None:
            try:
                converted = convert(value)
            except ValueError as exc:
                return str(exc) or "Not a valid answer."
            return _check(validate, converted)
        return _check(validate, value)

    return check


def _default_text(default: Any) -> str:
    return "" if default is None else str(default)


def text(message: str, *, default: Any = None, validate: Optional[Validator] = None,
         instruction: Optional[str] = None, allow_empty: bool = False) -> str:
    """Ask for a line of text; returns it stripped ("" only with ``allow_empty``)."""
    import questionary

    answer = _ask(questionary.text(
        message, default=_default_text(default), instruction=instruction,
        validate=_text_validator(validate, allow_empty), **_io_kwargs()))
    return str(answer or "").strip()


def _parse_int(value: str) -> int:
    try:
        return int(value.replace("_", ""))
    except ValueError:
        raise ValueError("Enter a whole number.") from None


def _parse_float(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        raise ValueError("Enter a number (for example 0.5 or 1e-3).") from None


def _bounded(validate: Optional[Validator], minimum: Optional[float],
             maximum: Optional[float]) -> Validator:
    def check(value: float) -> Any:
        if minimum is not None and value < minimum:
            raise ValueError("Enter %s or more." % minimum)
        if maximum is not None and value > maximum:
            raise ValueError("Enter %s or less." % maximum)
        return validate(value) if validate is not None else True

    return check


def integer(message: str, *, default: Optional[int] = None, minimum: Optional[int] = None,
            maximum: Optional[int] = None, validate: Optional[Validator] = None,
            instruction: Optional[str] = None, allow_empty: bool = False) -> Optional[int]:
    """Ask for a whole number (None for an empty answer with ``allow_empty``)."""
    import questionary

    answer = _ask(questionary.text(
        message, default=_default_text(default), instruction=instruction,
        validate=_text_validator(_bounded(validate, minimum, maximum), allow_empty, _parse_int),
        **_io_kwargs()))
    answer = str(answer or "").strip()
    return _parse_int(answer) if answer else None


def number(message: str, *, default: Optional[float] = None, minimum: Optional[float] = None,
           maximum: Optional[float] = None, validate: Optional[Validator] = None,
           instruction: Optional[str] = None, allow_empty: bool = False) -> Optional[float]:
    """Ask for a number (None for an empty answer with ``allow_empty``)."""
    import questionary

    answer = _ask(questionary.text(
        message, default=_default_text(default), instruction=instruction,
        validate=_text_validator(_bounded(validate, minimum, maximum), allow_empty, _parse_float),
        **_io_kwargs()))
    answer = str(answer or "").strip()
    return _parse_float(answer) if answer else None


def confirm(message: str, *, default: bool = True, instruction: Optional[str] = None) -> bool:
    """Ask yes or no; ``y``/``n`` answer at once, Enter takes the default."""
    import questionary

    return bool(_ask(questionary.confirm(message, default=default, instruction=instruction,
                                         **_io_kwargs())))


def _choices(choices: Iterable[ChoiceLike]) -> List[Choice]:
    found: List[Choice] = []
    for item in choices:
        if isinstance(item, Choice):
            found.append(item)
        elif isinstance(item, tuple):
            found.append(Choice(str(item[0]), item[1]))
        else:
            found.append(Choice(str(item)))
    if not found:
        raise ValueError("A question needs at least one choice.")
    return found


def _questionary_choices(choices: Sequence[Choice], checked: Optional[Iterable[Any]] = None) -> list:
    """questionary Choices whose values are list indexes.

    questionary replaces a ``None`` value with the title, and compares
    defaults by value; indexes keep any Python value (None, a tuple, a dict)
    round-tripping exactly.
    """
    import questionary

    marked = list(checked) if checked is not None else None
    built = []
    for index, choice in enumerate(choices):
        is_checked = choice.checked if marked is None else any(
            choice.value == value for value in marked)
        built.append(questionary.Choice(choice.title, value=index, disabled=choice.disabled,
                                        checked=is_checked, description=choice.description))
    return built


def select(message: str, choices: Iterable[ChoiceLike], *, default: Any = None,
           instruction: Optional[str] = None) -> Any:
    """Pick one choice with the arrow keys; returns its value.

    ``default`` is the value highlighted first (the first choice otherwise).
    """
    import questionary

    options = _choices(choices)
    built = _questionary_choices(options)
    start = next((built[i] for i, choice in enumerate(options)
                  if default is not None and choice.value == default and not choice.disabled), None)
    answer = _ask(questionary.select(message, built, default=start, instruction=instruction,
                                     **_io_kwargs()))
    return options[answer].value


def checkbox(message: str, choices: Iterable[ChoiceLike], *, default: Optional[Iterable[Any]] = None,
             validate: Optional[Validator] = None, instruction: Optional[str] = None) -> List[Any]:
    """Pick any number of choices (space toggles, Enter accepts); returns their values in order.

    ``default`` lists the values checked at the start (else each Choice's
    ``checked``). ``validate`` receives the list of chosen values.
    """
    import questionary

    options = _choices(choices)
    built = _questionary_choices(options, default)

    def check(indexes: List[int]) -> Union[bool, str]:
        return _check(validate, [options[i].value for i in indexes])

    answer = _ask(questionary.checkbox(message, built, validate=check, instruction=instruction,
                                       **_io_kwargs()))
    return [options[i].value for i in answer or []]


def path(message: str, *, default: Any = None, only_directories: bool = False,
         must_exist: bool = False, validate: Optional[Validator] = None,
         allow_empty: bool = False) -> Optional[Path]:
    """Ask for a file or folder path (Tab completes); ``~`` is expanded.

    Returns None for an empty answer with ``allow_empty``.
    """
    import questionary

    def convert(value: str) -> Path:
        found = Path(value).expanduser()
        if must_exist and not found.exists():
            raise ValueError("%s does not exist." % found)
        if must_exist and only_directories and not found.is_dir():
            raise ValueError("%s is not a folder." % found)
        return found

    answer = _ask(questionary.path(
        message, default=_default_text(default), only_directories=only_directories,
        validate=_text_validator(validate, allow_empty, convert), **_io_kwargs()))
    answer = str(answer or "").strip()
    return Path(answer).expanduser() if answer else None
