"""Global identifiers shared by every nerd store (wave 4.5).

nerd keeps an experiment's inputs, each person's results and the lab's saved
results in separate SQLite files, so no ID may depend on one file's
autoincrement counter. Every ID is a string ``<prefix>_<value>``:

* **Registry entries** get IDs derived from what they are, so two people who
  add the same thing get the same ID:

  - construct: ``con_`` + the first 16 hex digits of SHA-256 over the
    normalized sequence (whitespace removed, upper case, U written as T).
    Case is ignored, so lower-case flank annotation does not change identity.
  - buffer, additive, probe, person: ``buf_``/``add_``/``prb_``/``ppl_`` +
    a slug of the name (``Schwalbe_bistris`` -> ``buf_schwalbe-bistris``).

  - sequencing run: ``seq_`` + a slug of its run_name
    (``260904_VH01990`` -> ``seq_260904-vh01990``). Runs a 0.3.6 or older
    import wrote keep their UUIDv7 IDs, which stay valid.

* **Everything else** (samples, reaction groups, NMR
  reactions, results, tasks, experiments, staged exclusions, history
  events) gets a UUIDv7: 48 bits of Unix milliseconds,
  then random bits, written as 32 hex digits. IDs therefore sort by creation
  time.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from typing import Dict, Optional, Tuple

PREFIXES: Dict[str, str] = {
    "construct": "con",
    "buffer": "buf",
    "additive": "add",
    "probe": "prb",
    "person": "ppl",
    "sequencing_run": "seq",
    "sample": "smp",
    "reaction_group": "grp",
    "nmr_reaction": "nmr",
    "result": "res",
    "task": "tsk",
    "experiment": "exp",
    "staged_exclusion": "stg",
    "event": "evt",
}
KINDS: Dict[str, str] = {prefix: kind for kind, prefix in PREFIXES.items()}

#: Kinds whose ID is derived from content (the registry).
NAMED_KINDS = ("buffer", "additive", "probe", "person")
CONTENT_KINDS = ("construct",) + NAMED_KINDS
#: Kinds whose ID is a UUIDv7.
GENERATED_KINDS = tuple(kind for kind in PREFIXES if kind not in CONTENT_KINDS)

_SEQUENCE_ALPHABET = re.compile(r"^[ACGTNRYKMSWBDHV]+$")
_ID_PATTERN = re.compile(r"^([a-z]{3})_([0-9a-z][0-9a-z.\-]*)$")


class IdError(ValueError):
    """A malformed ID, or a value that cannot be turned into one."""


def _prefix(kind: str) -> str:
    try:
        return PREFIXES[kind]
    except KeyError:
        raise IdError("Unknown ID kind %r; expected one of: %s." % (kind, ", ".join(PREFIXES))) from None


def uuid7_hex(ms: Optional[int] = None, rand: Optional[bytes] = None) -> str:
    """Return a UUIDv7 as 32 lower-case hex digits.

    ``ms`` and ``rand`` (10 bytes) exist for reproducible tests and fixtures;
    normal callers pass neither.
    """
    if ms is None:
        ms = time.time_ns() // 1_000_000
    if not 0 <= ms < 1 << 48:
        raise IdError("UUIDv7 timestamp out of range: %r" % ms)
    if rand is None:
        rand = os.urandom(10)
    if len(rand) != 10:
        raise IdError("UUIDv7 needs 10 random bytes, got %d." % len(rand))
    rand_a = int.from_bytes(rand[:2], "big") & 0x0FFF
    rand_b = int.from_bytes(rand[2:], "big") & ((1 << 62) - 1)
    value = (ms << 80) | (0x7 << 76) | (rand_a << 64) | (0b10 << 62) | rand_b
    return "%032x" % value


def new_id(kind: str, *, ms: Optional[int] = None, rand: Optional[bytes] = None) -> str:
    """A fresh UUIDv7 ID for a kind that is not content-derived."""
    if kind in CONTENT_KINDS:
        raise IdError("%s IDs are derived from content; use construct_id() or named_id()." % kind)
    return "%s_%s" % (_prefix(kind), uuid7_hex(ms, rand))


def normalize_sequence(sequence: str) -> str:
    """Whitespace removed, upper case, U written as T."""
    seq = re.sub(r"\s+", "", str(sequence or "")).upper().replace("U", "T")
    if not seq:
        raise IdError("A construct needs a sequence.")
    if not _SEQUENCE_ALPHABET.match(seq):
        bad = sorted(set(seq) - set("ACGTNRYKMSWBDHV"))
        raise IdError("Sequence has characters that are not nucleotides: %s." % "".join(bad))
    return seq


def construct_id(sequence: str) -> str:
    digest = hashlib.sha256(normalize_sequence(sequence).encode("ascii")).hexdigest()
    return "con_" + digest[:16]


def slug(name: str) -> str:
    """Lower case; runs of anything but letters, digits and dots become one dash."""
    value = re.sub(r"[^0-9a-z.]+", "-", str(name or "").strip().lower()).strip("-")
    if not value:
        raise IdError("Cannot make an ID from an empty name.")
    return value


def named_id(kind: str, name: str) -> str:
    if kind not in NAMED_KINDS:
        raise IdError("named_id() is for %s, not %s." % (", ".join(NAMED_KINDS), kind))
    return "%s_%s" % (_prefix(kind), slug(name))


def run_id(run_name: str) -> str:
    """A sequencing run's ID: ``seq_`` + a slug of its run_name (the lab registry's file name too)."""
    return "seq_%s" % slug(run_name)


def parse_id(value: str) -> Tuple[str, str]:
    """Split an ID into (kind, value), or raise IdError."""
    match = _ID_PATTERN.match(str(value or ""))
    if not match or match.group(1) not in KINDS:
        raise IdError("Not a nerd ID: %r (expected <prefix>_<value>, prefixes: %s)."
                      % (value, ", ".join(sorted(KINDS))))
    kind = KINDS[match.group(1)]
    body = match.group(2)
    # A sequencing run's ID is a slug of its run_name, or (written by 0.3.6 and older) a UUIDv7.
    if kind in GENERATED_KINDS and kind != "sequencing_run" and not re.fullmatch(r"[0-9a-f]{32}", body):
        raise IdError("%s IDs are 32 hex digits after the prefix: %r" % (kind, value))
    if kind == "construct" and not re.fullmatch(r"[0-9a-f]{16}", body):
        raise IdError("construct IDs are 16 hex digits after con_: %r" % value)
    return kind, body


def kind_of(value: str) -> str:
    return parse_id(value)[0]


def is_id(value: str, kind: Optional[str] = None) -> bool:
    try:
        parsed_kind, _ = parse_id(value)
    except IdError:
        return False
    return kind is None or parsed_kind == kind


def created_ms(value: str) -> int:
    """Unix milliseconds encoded in a UUIDv7 ID."""
    kind, body = parse_id(value)
    if kind not in GENERATED_KINDS:
        raise IdError("%s IDs carry no timestamp." % kind)
    return int(body[:12], 16)
