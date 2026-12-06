"""Reaction groups: the one condition that varies, and the ones that do not.

A reaction group is the samples one fit uses: a time course at one
temperature, an endpoint series across temperatures, a probe titration, or
an additive titration. Each group declares the condition its treated samples
vary (``varies``):

* ``time``, ``temperature``, ``probe_concentration``, or
  ``additive:<additive id>``.

When a group does not declare it, it is **inferred** as the one condition
that differs among the treated samples; zero or several differing
conditions is an issue asking for ``varies``. Either way the rules are:

* among treated samples only the declared condition differs; construct,
  buffer, probe and RT protocol never vary within a group;
* an untreated control matches the treated samples except in treatment
  (probe and probe concentration) and in the varying condition itself (a
  time course's controls sit at one of its times);
* the group stores the conditions its members share; the varying one is NULL.

Additive concentrations are compared in mol/L, and an additive a sample
does not list counts as 0, so ``ZTP:0mM`` and no ZTP are the same.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nerd.inputs.conditions import condition_key, format_number
from nerd.inputs.issues import Issues, Where
from nerd.store.schema import VARIES_ADDITIVE_PREFIX

#: Conditions that never vary within a group, and how a message names them.
FIXED = (("construct_id", "construct"), ("buffer_id", "buffer"), ("probe_id", "probe"),
         ("rt_protocol", "RT protocol"))
#: Conditions that may vary: varies value -> attribute.
VARIABLE = (("time", "reaction_time_s"), ("temperature", "temperature_c"),
            ("probe_concentration", "probe_concentration_m"))
#: What an untreated control may differ in besides the varying condition.
TREATMENT = ("probe_id", "probe_concentration_m")
VARIES_HINT = ("Add a varies column (or varies: on the group) with time, temperature, "
               "probe_concentration or additive:<name>.")


@dataclass
class Member:
    """One sample's conditions, resolved to registry IDs."""

    name: str
    where: Optional[Where]
    construct_id: str
    buffer_id: str
    probe_id: str
    rt_protocol: str
    temperature_c: float
    probe_concentration_m: float
    reaction_time_s: float
    treated: int
    #: additive ID -> concentration in mol/L (zero amounts left out)
    additives: Dict[str, float] = field(default_factory=dict)

    def value(self, condition: str) -> Any:
        if condition.startswith(VARIES_ADDITIVE_PREFIX):
            return condition_key(self.additives.get(condition[len(VARIES_ADDITIVE_PREFIX):], 0.0))
        attribute = dict(VARIABLE).get(condition, condition)
        value = getattr(self, attribute)
        return condition_key(value) if isinstance(value, float) else value


@dataclass
class GroupPlan:
    label: str
    varies: str
    #: declared, inferred or stored
    varies_from: str
    fixed: Dict[str, Any]


def _names(condition: str, display: Dict[str, str]) -> str:
    if condition.startswith(VARIES_ADDITIVE_PREFIX):
        additive = condition[len(VARIES_ADDITIVE_PREFIX):]
        return "additive %s" % display.get(additive, additive)
    return {"time": "reaction time", "probe_concentration": "probe concentration"}.get(condition, condition)


def _show(value: Any) -> str:
    return format_number(value) if isinstance(value, float) else str(value)


def _rows(members: Sequence[Member]) -> Tuple[Optional[Where], List[int]]:
    wheres = [m.where for m in members if m.where is not None]
    if not wheres:
        return None, []
    return wheres[0], [w.row for w in wheres[1:] if w.row is not None]


def settle(label: str, members: Sequence[Member], *, declared: Optional[str], stored_varies: Optional[str],
           issues: Issues, display: Optional[Dict[str, str]] = None) -> Optional[GroupPlan]:
    """Check a group's members against its ``varies``; the plan, or None with issues.

    ``declared`` is the resolved ``varies`` the import gives (None when it
    gives none); ``stored_varies`` is the project's, for a group that exists.
    ``display`` maps IDs to names for messages.
    """
    display = display or {}
    treated = [m for m in members if m.treated]
    untreated = [m for m in members if not m.treated]
    where, rows = _rows(treated or members)

    def error(code: str, message: str, hint: Optional[str] = None, at: Sequence[Member] = ()) -> None:
        here, more = _rows(at) if at else (where, rows)
        issues.error(code, "reaction group %s: %s" % (label, message), hint=hint, where=here, rows=more,
                     field="reaction_group", kind="reaction_group", name=label)

    if not treated:
        error("group_no_treated", "it has no treated samples, so nothing varies.",
              "Add the group's treated samples, or remove the label from its controls.")
        return None
    failed = False
    for attribute, noun in FIXED:
        values = sorted({str(getattr(m, attribute)) for m in treated})
        if len(values) > 1:
            shown = ", ".join(display.get(v, v) for v in values)
            error("group_mixed", "its treated samples use more than one %s (%s); a group varies "
                  "one condition." % (noun, shown), "Split the group, one %s per group." % noun)
            failed = True
    conditions = [name for name, _ in VARIABLE]
    additive_ids = sorted({a for m in members for a in m.additives})
    conditions += [VARIES_ADDITIVE_PREFIX + a for a in additive_ids]
    differing = [c for c in conditions if len({m.value(c) for m in treated}) > 1]

    if declared is not None and stored_varies is not None and declared != stored_varies:
        error("varies_conflict", "the experiment has it varying %s, but this import says %s." % (
            _names(stored_varies, display), _names(declared, display)),
            "nerd never changes an existing group; give the group a new label.")
        return None
    varies = declared or stored_varies
    source = "declared" if declared else "stored"
    if varies is None:
        if len(differing) == 1:
            varies, source = differing[0], "inferred"
        else:
            what = ("no condition differs among its treated samples" if not differing else
                    "%s all differ among its treated samples" % " and ".join(_names(c, display) for c in differing))
            error("varies_needed", "nerd cannot tell which condition it varies: %s." % what, VARIES_HINT)
            return None
    others = [c for c in differing if c != varies]
    if others:
        error("group_condition_differs", "it varies %s, but %s also differ%s among its treated samples." % (
            _names(varies, display), " and ".join(_names(c, display) for c in others),
            "" if len(others) > 1 else "s"),
            "Split the group so only %s differs, or correct the rows." % _names(varies, display))
        failed = True
    elif varies not in differing:
        issues.warning("varies_constant", "reaction group %s: it varies %s, but every treated sample has "
                       "the same %s." % (label, _names(varies, display), _names(varies, display)),
                       where=where, rows=rows, field="varies", kind="reaction_group", name=label)
    if failed:
        return None

    reference = treated[0]
    checked = [attribute for attribute, _ in FIXED if attribute not in TREATMENT]
    checked += [c for c in conditions if c != varies and c != "probe_concentration"]
    for control in untreated:
        diffs = []
        for condition in checked:
            mine, theirs = control.value(condition), reference.value(condition)
            if mine != theirs:
                noun = dict(FIXED).get(condition) or _names(condition, display)
                diffs.append("%s %s vs %s" % (noun, display.get(str(mine), _show(mine)),
                                              display.get(str(theirs), _show(theirs))))
        if diffs:
            error("control_differs", "untreated control %s differs from the treated samples in %s; a "
                  "control may differ only in probe, probe concentration and %s." % (
                      control.name, "; ".join(diffs), _names(varies, display)),
                  "Correct the control's row, or put it in its own group.", at=[control])
            failed = True
    if failed:
        return None
    fixed = {
        "construct_id": reference.construct_id, "buffer_id": reference.buffer_id,
        "probe_id": reference.probe_id, "rt_protocol": reference.rt_protocol,
        "temperature_c": None if varies == "temperature" else reference.temperature_c,
        "probe_concentration_m": None if varies == "probe_concentration" else reference.probe_concentration_m,
        "reaction_time_s": None if varies == "time" else reference.reaction_time_s,
    }
    return GroupPlan(label, varies, source, fixed)


__all__ = ["Member", "GroupPlan", "settle", "FIXED", "VARIABLE", "TREATMENT"]
