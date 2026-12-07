"""nerd.prompts: when nerd may ask, and the question wrappers (scripted sessions)."""

from __future__ import annotations

import pytest

from nerd import prompts
from nerd.prompts import (
    UNSET, Choice, NoInputError, PromptCancelled, approve, checkbox, confirm, edit_form, integer,
    interactive, missing, number, path, select, text,
)
from nerd.settings.forms import FormField
from tests.prompt_helpers import CLEAR, CTRL_C, DOWN, ENTER, SPACE, scripted


class Stream:
    def __init__(self, tty: bool) -> None:
        self.tty = tty

    def isatty(self) -> bool:
        return self.tty


# ------------------------------------------------------------------ interactive()

def test_interactive_needs_both_ttys_and_no_opt_out():
    tty, pipe = Stream(True), Stream(False)
    assert interactive(stdin=tty, stdout=tty, environ={})
    assert not interactive(stdin=pipe, stdout=tty, environ={})
    assert not interactive(stdin=tty, stdout=pipe, environ={})
    assert not interactive(no_input=True, stdin=tty, stdout=tty, environ={})
    assert not interactive(stdin=tty, stdout=tty, environ={"NERD_NO_INPUT": "1"})
    for off in ("", "0", "false", "No", "off"):
        assert interactive(stdin=tty, stdout=tty, environ={"NERD_NO_INPUT": off})


def test_prompt_io_counts_as_a_terminal_unless_input_is_off(monkeypatch):
    monkeypatch.delenv("NERD_NO_INPUT", raising=False)
    assert not interactive()  # pytest's stdin is not a TTY
    with scripted():
        assert interactive()
        assert not interactive(no_input=True)
        monkeypatch.setenv("NERD_NO_INPUT", "yes")
        assert not interactive()


def test_missing_names_the_flag_and_is_a_usage_error():
    error = missing("Your NetID", "--netid NETID")
    assert isinstance(error, NoInputError) and error.exit_code == 2
    assert "Your NetID is needed" in str(error) and "NERD_NO_INPUT" in str(error)
    assert error.hint == "Pass --netid NETID."


def test_approve_takes_yes_asks_in_a_terminal_and_refuses_without_one(monkeypatch):
    monkeypatch.delenv("NERD_NO_INPUT", raising=False)
    assert approve("Change it?", yes=True)
    with pytest.raises(NoInputError) as excinfo:
        approve("Change it?", what="Changing the lab file")
    assert "Changing the lab file needs a yes" in str(excinfo.value)
    assert excinfo.value.hint == "Pass --yes to confirm it."
    with scripted("y"):
        assert approve("Change it?")
    with scripted(ENTER):
        assert not approve("Change it?")  # the default is no


# ------------------------------------------------------------------ wrappers

def test_text_validates_with_service_validators_and_strips():
    from nerd.settings.user import validate_netid

    with scripted("Not A NetID" + ENTER + CLEAR + "  abc123 " + ENTER):
        assert text("NetID", validate=validate_netid) == "abc123"


def test_text_keeps_a_default_on_enter_and_refuses_empty():
    with scripted(ENTER, ENTER + "x" + ENTER):
        assert text("Name", default="Ada") == "Ada"
        assert text("Name") == "x"  # the first Enter is refused: a value is needed
    with scripted(ENTER):
        assert text("Optional", allow_empty=True) == ""


def test_integer_and_number_parse_and_bound():
    with scripted("0" + ENTER + CLEAR + "12" + ENTER, "abc" + ENTER + CLEAR + "1e-3" + ENTER,
                  ENTER):
        assert integer("CPUs", minimum=1) == 12
        assert number("kdeg") == pytest.approx(1e-3)
        assert integer("Optional", allow_empty=True) is None


def test_confirm_answers_at_once_and_defaults_on_enter():
    with scripted("n", ENTER, "y"):
        assert confirm("Go?") is False
        assert confirm("Go?", default=True) is True
        assert confirm("Go?", default=False) is True


def test_select_returns_any_value_and_starts_at_the_default():
    choices = [Choice("none", None), ("pair", (1, 2)), Choice("off", disabled="not now"), "plain"]
    with scripted(DOWN + ENTER, ENTER, ENTER):
        assert select("Pick", choices) == (1, 2)
        assert select("Pick", choices, default="plain") == "plain"
        assert select("Pick", [Choice("a", "A"), Choice("b", "B")], default="B") == "B"
    assert Choice("x").value == "x"


def test_checkbox_returns_checked_values_in_order():
    with scripted(SPACE + DOWN + DOWN + SPACE + ENTER, ENTER):
        assert checkbox("Which", ["a", "b", ("c", 3)]) == ["a", 3]
        assert checkbox("Which", ["a", "b"], default=["b"]) == ["b"]


def test_path_expands_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "lab").mkdir()
    with scripted("~/lab" + ENTER, "~/nope" + ENTER + CLEAR + "~/lab" + ENTER, ENTER):
        assert path("Lab") == tmp_path / "lab"
        assert path("Lab", must_exist=True) == tmp_path / "lab"
        assert path("Lab", allow_empty=True) is None


def test_ctrl_c_and_running_out_of_input_cancel():
    with scripted(CTRL_C):
        with pytest.raises(PromptCancelled) as excinfo:
            text("Name")
    assert str(excinfo.value) == "Cancelled."
    with scripted():
        with pytest.raises(PromptCancelled):
            confirm("Go?")


# ------------------------------------------------------------------ edit_form

def _fields():
    return [
        FormField(key="params.dms_mode", kind="bool", type="bool", default=False, value=True,
                  source="lab", meaning="Pass --dms."),
        FormField(key="params.unpaired_mode", kind="choice", type="R1 | R2", default=None,
                  choices=["R1", "R2"]),
        FormField(key="params.n_proc", kind="int", type="int", default=None),
        FormField(key="rounds", kind="list", type="list[str]", default=None),
    ]


def test_edit_form_returns_only_what_changed():
    fields = _fields()
    keys = (ENTER + "n"                       # dms_mode: true -> false
            + DOWN + ENTER + DOWN + ENTER     # unpaired_mode: R2
            + DOWN + ENTER + "4" + ENTER      # n_proc: 4
            + DOWN + ENTER + "a, b" + ENTER   # rounds: [a, b]
            + DOWN + ENTER)                   # Save
    with scripted(keys):
        changes = edit_form(fields)
    assert changes == {"params.dms_mode": False, "params.unpaired_mode": "R2",
                       "params.n_proc": 4, "rounds": ["a", "b"]}


def test_edit_form_clears_optional_values_and_drops_no_op_edits():
    fields = _fields()
    fields[2].value, fields[2].source = 8, "experiment"
    keys = (ENTER + "y"                       # dms_mode stays true: no change
            + DOWN + DOWN + ENTER + CLEAR + ENTER  # n_proc cleared
            + DOWN + DOWN + ENTER)            # Save
    with scripted(keys):
        assert edit_form(fields) == {"params.n_proc": UNSET}


def test_edit_form_keeps_going_when_save_does_not_validate_and_can_cancel(capsys):
    def refuse(changes):
        raise ValueError("params.n_proc must be 1 or more")

    keys = (DOWN + DOWN + ENTER + "0" + ENTER     # n_proc: 0
            + DOWN + DOWN + ENTER                 # Save: refused
            + DOWN * 3 + ENTER)                   # back on n_proc; down to Cancel
    with scripted(keys):
        assert edit_form(_fields(), validate=refuse) is None
    assert "Not saved: params.n_proc must be 1 or more" in capsys.readouterr().out


def test_parse_value_reads_toml_and_falls_back_to_text():
    assert prompts.parse_value("true") is True
    assert prompts.parse_value("1e-3") == pytest.approx(1e-3)
    assert prompts.parse_value("[1, 2]") == [1, 2]
    assert prompts.parse_value('"x y"') == "x y"
    assert prompts.parse_value("buyin") == "buyin"
    assert prompts.show(True) == "true" and prompts.show(None) == "-"
