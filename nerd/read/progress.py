"""Review progress (S7): how far each subject has come, per step.

A subject (a sample for mut_count, a reaction group for timecourse, a series
for tempgrad, an NMR reaction for nmr_kinetic_fit) is in one state:

* ``running``: a result for it is pending or running (anyone's);
* ``excluded``: the sample is left out of its group's chosen timecourse fit
  (only in that group's context);
* ``accepted``: the *current* version is accepted. The current version is
  the highest version in the chosen result's lineage (its owner, step and
  subject) that is usable and not rejected, so a newer version needs a new
  verdict and rejecting it falls back to the version before. It is accepted
  when its owner picked it, or (S2) when it is a mut_count result with
  status ``completed``: passing QC counts as accepted, but a warning needs
  a real pick. Acceptance is computed, never stored;
* ``ran``: the selection has a usable result, not accepted yet;
* ``none``: no usable result (``n_failed`` counts failed attempts);
* ``na``: the step does not apply.

A group of subjects (a reaction group's samples, its tempgrad series) gets
counts and an aggregate state: ``running`` when any subject is running,
``accepted`` when every subject that is not excluded is accepted, ``ran``
when every one has at least run, ``none`` when none has, ``excluded`` when
every subject is excluded, and ``partial`` otherwise.

``fresh`` marks a current version that waits for a verdict: usable, not
picked or rejected, and not already accepted by QC.

The functions here are pure: they take the result rows a reader gathered
(:mod:`nerd.read.status` does the gathering), so ``nerd status`` and the web
API's tree use the same rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

NONE, RAN, ACCEPTED, RUNNING, EXCLUDED, NA, PARTIAL = (
    "none", "ran", "accepted", "running", "excluded", "na", "partial")
SUBJECT_STATES = (NONE, RAN, ACCEPTED, RUNNING, EXCLUDED, NA)
AGGREGATE_STATES = SUBJECT_STATES + (PARTIAL,)

USABLE = ("completed", "completed_with_warnings")
ACTIVE = ("pending", "running")
FAILED = ("failed", "failed_qc")

#: How the terminal shows each state.
SYMBOLS = {ACCEPTED: "✓", RAN: "●", PARTIAL: "◐", RUNNING: "…", NONE: "·", EXCLUDED: "⊘", NA: "–"}
FAILED_SYMBOL = "✗"
WARNED_SYMBOL = "⚠"


@dataclass
class Progress:
    """The progress of one subject, or the aggregate of several."""

    state: str
    result_id: Optional[str] = None
    owner: Optional[str] = None
    version: Optional[int] = None
    status: Optional[str] = None
    accepted_via: Optional[str] = None
    fresh: bool = False
    n_failed: int = 0
    warned: bool = False
    counts: Optional[Dict[str, int]] = None

    @property
    def symbol(self) -> str:
        if self.state == NONE and self.n_failed:
            return FAILED_SYMBOL
        if self.state == RAN and self.warned:
            return WARNED_SYMBOL
        return SYMBOLS[self.state]

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"state": self.state}
        if self.counts is not None:
            data["counts"] = dict(self.counts)
        else:
            data.update({"result_id": self.result_id, "owner": self.owner, "version": self.version,
                         "status": self.status, "accepted_via": self.accepted_via, "fresh": self.fresh})
        data["n_failed"] = self.n_failed
        return data


def _warned(row: Mapping[str, Any]) -> bool:
    return row.get("status") == "completed_with_warnings" or bool(row.get("qc_warn")) or bool(row.get("qc_fail"))


def current_version(rows: Iterable[Mapping[str, Any]], owner: str) -> Optional[Mapping[str, Any]]:
    """The owner's current version among ``rows``: the highest usable version that is not rejected."""
    usable = [r for r in rows if r["owner"] == owner and r["status"] in USABLE and r.get("pick") != "rejected"]
    return max(usable, key=lambda r: int(r["version"])) if usable else None


def accepted_via(step: str, row: Mapping[str, Any]) -> Optional[str]:
    """``pick`` when the owner picked the result, ``qc`` for a mut_count result that passed QC, else None (S2)."""
    if row.get("pick") == "picked":
        return "pick"
    if row.get("pick") is None and step == "mut_count" and row.get("status") == "completed" and not _warned(row):
        return "qc"
    return None


def is_fresh(step: str, row: Mapping[str, Any], rows: Iterable[Mapping[str, Any]]) -> bool:
    """True for a result that waits for a verdict: its lineage's current version, unpicked, not accepted by QC."""
    current = current_version(rows, row["owner"])
    return (current is not None and current["result_id"] == row["result_id"] and row.get("pick") is None
            and accepted_via(step, row) is None)


def subject_progress(step: str, every: Sequence[Mapping[str, Any]], chosen: Optional[Mapping[str, Any]]) -> Progress:
    """One subject's progress from all its results (``every``) and the selection's ``chosen`` one."""
    n_failed = sum(1 for r in every if r["status"] in FAILED)
    if any(r["status"] in ACTIVE for r in every):
        active = max((r for r in every if r["status"] in ACTIVE), key=lambda r: (r["created_at"], r["result_id"]))
        return Progress(RUNNING, active["result_id"], active["owner"], int(active["version"]), active["status"],
                        n_failed=n_failed)
    if chosen is None:
        return Progress(NONE, n_failed=n_failed)
    lineage = [r for r in every if r["owner"] == chosen["owner"]]
    current = current_version(lineage, chosen["owner"]) or chosen
    via = accepted_via(step, current) if current.get("pick") != "rejected" else None
    return Progress(ACCEPTED if via else RAN, current["result_id"], current["owner"], int(current["version"]),
                    current["status"], accepted_via=via,
                    fresh=via is None and current.get("pick") is None,
                    n_failed=n_failed, warned=_warned(current))


def excluded(kept: Optional[Progress] = None) -> Progress:
    """Left out of the group's chosen fit; ``kept``'s result (the sample's mut count) is still named."""
    if kept is None or not kept.result_id:
        return Progress(EXCLUDED)
    return Progress(EXCLUDED, kept.result_id, kept.owner, kept.version, kept.status, warned=kept.warned)


def not_applicable() -> Progress:
    return Progress(NA)


def aggregate(items: Sequence[Progress]) -> Progress:
    """The counts and state of several subjects' progress (see the module docstring)."""
    counts = {state: 0 for state in SUBJECT_STATES if state != NA}
    for item in items:
        if item.state in counts:
            counts[item.state] += 1
    counts["total"] = sum(counts[s] for s in (NONE, RAN, ACCEPTED, RUNNING, EXCLUDED))
    counts["fresh"] = sum(1 for item in items if item.fresh)
    n_failed = sum(item.n_failed for item in items)
    considered = counts["total"] - counts[EXCLUDED]
    if not items or counts["total"] == 0:
        state = NONE
    elif counts[RUNNING]:
        state = RUNNING
    elif considered == 0:
        state = EXCLUDED
    elif counts[ACCEPTED] == considered:
        state = ACCEPTED
    elif counts[ACCEPTED] + counts[RAN] == considered:
        state = RAN
    elif counts[ACCEPTED] + counts[RAN] == 0:
        state = NONE
    else:
        state = PARTIAL
    warned = any(item.warned for item in items if item.state == RAN)
    return Progress(state, n_failed=n_failed, warned=warned, counts=counts)


#: What each terminal symbol means.
LEGEND = {
    "✓": "accepted: the current version is accepted (a mut_count that passed QC counts)",
    "●": "ran: a usable result waits for a verdict",
    "⚠": "ran, with warnings: needs a real accept",
    "◐": "partial: some subjects accepted or ran",
    "…": "running: a result is pending or running",
    "✗": "failed, nothing usable",
    "·": "not run",
    "⊘": "excluded from the group's fit",
    "–": "does not apply to this row",
}


__all__ = [
    "NONE", "RAN", "ACCEPTED", "RUNNING", "EXCLUDED", "NA", "PARTIAL", "SUBJECT_STATES", "AGGREGATE_STATES",
    "SYMBOLS", "Progress", "current_version", "accepted_via", "is_fresh", "subject_progress", "excluded",
    "not_applicable", "aggregate", "LEGEND",
]
