"""Interactive prompts shared by nerd's wizards.

nerd prompts only in an interactive terminal (:func:`interactive`); without
one, every answer comes from a flag, and a missing one is a
:class:`NoInputError` naming the flag (:func:`missing`). The wrappers are
thin layers over questionary that return plain values; wizards keep their
logic in service functions and use these only to ask.

* :mod:`nerd.prompts.core`: :func:`interactive`, :func:`missing`,
  :func:`approve`, :func:`prompt_io`, the output helpers :func:`say`,
  :func:`section`, :func:`note`, :func:`info` and :func:`tilde`, and the question wrappers
  :func:`text`, :func:`integer`, :func:`number`, :func:`confirm`,
  :func:`select`, :func:`checkbox`, :func:`path`;
* :mod:`nerd.prompts.forms`: :func:`edit_form`, a menu over typed fields
  (used by ``nerd defaults edit``), and :func:`ask_field`.
"""

from nerd.prompts.core import (
    NO_INPUT_ENV, Choice, NoInputError, PromptCancelled, approve, checkbox, confirm, info,
    integer, interactive, missing, no_input_env, note, number, path, prompt_io, say, section,
    select, text, tilde,
)
from nerd.prompts.forms import UNSET, ask_field, edit_form, parse_value, show

__all__ = [
    "NO_INPUT_ENV", "UNSET", "Choice", "NoInputError", "PromptCancelled", "approve", "ask_field",
    "checkbox", "confirm", "edit_form", "info", "integer", "interactive", "missing",
    "no_input_env", "note", "number", "parse_value", "path", "prompt_io", "say", "section",
    "select", "show", "text", "tilde",
]
