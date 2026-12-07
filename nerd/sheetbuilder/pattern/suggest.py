"""Suggest a naming pattern for a sample name that no pattern reads yet.

Two ways, tried in order:

1. **Edit a pattern you already have.** Names in one run usually differ
   from the first pattern in a few places: underscores instead of hyphens,
   an ``endpt`` where the replicate and time point were, or no delimiter
   before the temperature (``WT10c``). The name and each pattern are split
   at their delimiters (``- _ . +`` and space) and aligned segment by
   segment, like an edit distance: a segment that reads its chunk is kept,
   a chunk no segment reads plausibly is kept as literal text, a segment
   with no chunk is dropped, and two segments may read one chunk with no
   delimiter between them. The name's own delimiters replace the pattern's.
2. **Guess from the name alone**, chunk by chunk: a leading number is
   ``[id]``, ``25c`` is ``[temp]c``, ``p``/``m`` at the end is
   ``[treated]``, a single letter is ``[replicate]``, the word chunks before
   the temperature are the construct, and so on.

Either way the suggestion is only returned when it reads the whole name.
A token only reads text that looks like its kind: ``[id]`` a number,
``[replicate]`` ``a``/``2``/``rep2``, ``[tp_num]`` ``3``/``tp3``, a number
token a number, and a token with a vocabulary (``[treated]``) one of its words.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .compile import PatternError, compile_pattern, parse_name
from .tokens import WILDCARD_ALIASES, TokenRegistry, TokenSpec, _first_number

DELIMITERS = "-_.+ "
#: A delimiter; a dot between digits (52.5c) is part of a number, not one.
_SPLIT = re.compile(r"([-_+ ]|(?<!\d)\.|\.(?!\d))")
_TOKEN = re.compile(r"\[([^\[\]]*)\]")
_NEG = float("-inf")


@dataclass
class Suggestion:
    pattern: str
    #: The pattern it was edited from, or None when guessed from the name alone.
    based_on: Optional[str]
    values: Dict[str, Any]
    raw: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {"pattern": self.pattern, "based_on": self.based_on, "values": dict(self.values),
                "raw": dict(self.raw)}


def _split_name(name: str) -> Tuple[List[str], List[str]]:
    parts = _SPLIT.split(name)
    return parts[0::2], parts[1::2]


def _split_pattern(pattern: str) -> List[str]:
    """The pattern's segments: the text between delimiters outside [tokens]."""
    segments: List[str] = []
    current = ""
    depth = 0
    for char in pattern:
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(0, depth - 1)
        if depth == 0 and char in DELIMITERS:
            segments.append(current)
            current = ""
        else:
            current += char
    segments.append(current)
    return segments


def _plausible(token: str, spec: Optional[TokenSpec], text: Optional[str]) -> bool:
    """Whether ``text`` looks like what ``token`` reads."""
    if token in WILDCARD_ALIASES:
        return True
    value = (text or "").strip()
    if not value:
        return False
    low = value.lower()
    if token == "id":
        return value.isdigit()
    if token == "replicate":
        return bool(re.fullmatch(r"(?:rep|r)?\d+|[a-z]", low))
    if token == "tp_num":
        return bool(re.fullmatch(r"(?:tp|t)?\d+", low))
    if spec is not None and spec.value_map:
        return low in spec.value_map or value.isdigit()
    if spec is not None and spec.normalize in ("int", "float"):
        return _first_number(value) is not None
    return True


def _fit(segment: str, chunk: str, registry: TokenRegistry) -> Optional[int]:
    """How many tokens of ``segment`` read ``chunk`` whole (0 for an equal literal), or None."""
    names = [name.strip() for name in _TOKEN.findall(segment)]
    if not names:
        return 0 if segment == chunk else None
    try:
        compiled = compile_pattern(segment, registry)
    except PatternError:
        return None
    match = compiled.regex.match(chunk)
    if not match or match.end() != len(chunk):
        return None
    for group, token in compiled.groups:
        if token in WILDCARD_ALIASES:
            continue
        if not _plausible(token, registry.get(token), match.group(group)):
            return None
    return sum(1 for name in names if name not in WILDCARD_ALIASES)


def _recase(segment: str, chunk: str, registry: TokenRegistry) -> Optional[str]:
    """``segment`` with its literal text taken from ``chunk`` when only the case differs ([temp]c for 37C)."""
    if not _TOKEN.search(segment):
        return None
    try:
        compiled = compile_pattern(segment, registry)
    except PatternError:
        return None
    match = re.compile(compiled.regex.pattern, re.IGNORECASE).match(chunk)
    if not match or match.end() != len(chunk):
        return None
    tokens = re.findall(r"\[[^\]]*\]", segment)
    spans = [match.span(group) for group, _ in compiled.groups]
    if len(spans) != len(tokens) or any(start < 0 for start, _ in spans):
        return None
    text, at = "", 0
    for token, (start, end) in zip(tokens, spans):
        text += chunk[at:start] + token
        at = end
    text += chunk[at:]
    return text if text != segment else None


def _align(segments: Sequence[str], chunks: Sequence[str], registry: TokenRegistry
           ) -> Tuple[float, List[str]]:
    """The best alignment's score and one pattern piece per chunk."""
    n, m = len(segments), len(chunks)
    best = [[_NEG] * (m + 1) for _ in range(n + 1)]
    back: List[List[Optional[Tuple[int, int, Optional[str]]]]] = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0

    def relax(i: int, j: int, score: float, came: Tuple[int, int, Optional[str]]) -> None:
        if score > best[i][j]:
            best[i][j] = score
            back[i][j] = came

    fits: Dict[Tuple[str, str], Optional[int]] = {}

    def fit(segment: str, chunk: str) -> Optional[int]:
        key = (segment, chunk)
        if key not in fits:
            fits[key] = _fit(segment, chunk, registry)
        return fits[key]

    for i in range(n + 1):
        for j in range(m + 1):
            score = best[i][j]
            if score == _NEG:
                continue
            if i < n and j < m:
                found = fit(segments[i], chunks[j])
                recased = _recase(segments[i], chunks[j], registry) if found is None else None
                if found is not None:
                    relax(i + 1, j + 1, score + 10 * found + 1, (i, j, segments[i]))
                elif recased is not None and fit(recased, chunks[j]) is not None:
                    # The same tokens, the literal text in the name's case.
                    relax(i + 1, j + 1, score + 10 * fit(recased, chunks[j]), (i, j, recased))
                else:
                    # The chunk replaces the segment, as literal text.
                    relax(i + 1, j + 1, score - 3, (i, j, chunks[j]))
            if i + 1 < n and j < m:
                merged = segments[i] + segments[i + 1]
                found = fit(merged, chunks[j])
                if found is not None:
                    relax(i + 2, j + 1, score + 10 * found, (i, j, merged))
            if i < n:
                # The segment is dropped; on a tie, a later one (names lose their ends).
                relax(i + 1, j, score - 4 - 0.001 * (n - i), (i, j, None))
            if j < m:
                relax(i, j + 1, score - 2, (i, j, chunks[j]))  # the chunk is kept as literal text

    pieces: List[str] = []
    i, j = n, m
    while (i, j) != (0, 0):
        came = back[i][j]
        if came is None:  # pragma: no cover - (0, 0) is always reachable
            break
        pi, pj, piece = came
        if pj != j:
            pieces.append(piece if piece is not None else chunks[pj])
        i, j = pi, pj
    pieces.reverse()
    return best[n][m], pieces


def _join(pieces: Sequence[str], delimiters: Sequence[str]) -> str:
    text = ""
    for index, piece in enumerate(pieces):
        text += piece
        if index < len(delimiters):
            text += delimiters[index]
    return text


def _reads(pattern: str, name: str, registry: TokenRegistry) -> Optional[Dict[str, Any]]:
    """parse_name's result when ``pattern`` reads all of ``name``, else None."""
    try:
        compiled = compile_pattern(pattern, registry)
    except PatternError:
        return None
    parsed = parse_name(name, compiled, registry)
    if not parsed["matched"] or parsed["trailing"]:
        return None
    if not _TOKEN.search(pattern):
        return None
    return parsed


_TEMP = re.compile(r"\d+(?:\.\d+)?([cC])")
#: A word chunk with the temperature joined on: WT10c, A8C25c.
_WORD_TEMP = re.compile(r"([A-Za-z][A-Za-z0-9]*?)\d+(?:\.\d+)?([cC])")


def _guess(name: str, registry: TokenRegistry, constructs: Iterable[str]) -> str:
    """A pattern guessed from ``name`` alone (see the module docstring)."""
    known = {str(item).strip().lower() for item in constructs if str(item or "").strip()}
    chunks, delimiters = _split_name(name)
    treated = registry.get("treated")
    vocabulary = set(treated.value_map) if treated is not None else set()

    def is_word(chunk: str) -> bool:
        low = chunk.lower()
        return (len(chunk) >= 2 and bool(re.search(r"[A-Za-z]", chunk)) and low not in vocabulary
                and not re.fullmatch(r"(?:tp|rep)\d+|s\d+|\d+(?:\.\d+)?(?:c|min|m|s)", low))

    # The construct is the word chunks before the temperature (the chunk
    # holding it, when a word is joined to it).
    temp_at = next((index for index, chunk in enumerate(chunks)
                    if _TEMP.fullmatch(chunk) or _WORD_TEMP.fullmatch(chunk)), len(chunks))
    joined = temp_at < len(chunks) and _WORD_TEMP.fullmatch(chunks[temp_at]) is not None
    words = [index for index in range(temp_at) if is_word(chunks[index])]
    parts = words + ([temp_at] if joined else [])
    construct: Dict[int, str] = {}
    known_at = next((index for index in words if chunks[index].lower() in known), None)
    if known_at is not None:
        construct[known_at] = "[construct]"
    elif len(parts) == 1:
        construct[parts[0]] = "[construct]"
    elif len(parts) >= 2:
        construct[parts[0]] = "[construct_family]"
        construct[parts[-1] if joined else parts[1]] = "[construct_name]"

    # The chunks from an Illumina sample index (S12) on are ignored.
    end = next((index for index, chunk in enumerate(chunks) if index and re.fullmatch(r"S\d+", chunk)),
               len(chunks))
    pieces: List[str] = []
    used: set = set()
    for index, chunk in enumerate(chunks):
        low = chunk.lower()
        last = index == end - 1
        piece = chunk
        if re.fullmatch(r"S\d+", chunk) and index > 0:
            # An Illumina sample index: ignore it and everything after it.
            pieces.append("[*]")
            delimiters = delimiters[:len(pieces) - 1]
            break
        if index == 0 and chunk.isdigit():
            piece = "[id]"
        elif index == temp_at:
            letter = (_TEMP.fullmatch(chunk) or _WORD_TEMP.fullmatch(chunk)).groups()[-1]
            piece = (construct.get(index, "") if joined else "") + "[temp]" + letter
        elif index in construct:
            piece = construct[index]
        elif re.fullmatch(r"\d+(?:\.\d+)?(?:min|m)", low) and "time" not in used:
            unit = re.fullmatch(r"[\d.]+(\D+)", chunk)
            piece, _ = "[time_min]" + (unit.group(1) if unit else ""), used.add("time")
        elif re.fullmatch(r"\d+s", low) and "time" not in used:
            piece, _ = "[reaction_time]s", used.add("time")
        elif low in vocabulary and last and "treated" not in used:
            piece, _ = "[treated]", used.add("treated")
        elif re.fullmatch(r"tp\d+", low) and "tp_num" not in used:
            piece, _ = "[tp_num]", used.add("tp_num")
        elif re.fullmatch(r"rep\d+|[a-z]", low) and "replicate" not in used:
            piece, _ = "[replicate]", used.add("replicate")
        elif chunk.isdigit() and index > temp_at:
            following = chunks[index + 1] if index + 1 < len(chunks) else ""
            if "replicate" not in used and following.isdigit():
                piece, _ = "[replicate]", used.add("replicate")
            elif "tp_num" not in used:
                piece, _ = "[tp_num]", used.add("tp_num")
        pieces.append(piece)
    return _join(pieces, delimiters)


def suggest_pattern(name: str, patterns: Sequence[str], registry: TokenRegistry, *,
                    constructs: Iterable[str] = ()) -> Optional[Suggestion]:
    """A pattern that reads all of ``name``: an edit of one of ``patterns``, else a guess.

    ``constructs`` are construct names the experiment knows, so a name that
    holds one reads it as ``[construct]``. None when nothing reads the name.
    """
    name = str(name or "")
    if not name:
        return None
    chunks, delimiters = _split_name(name)
    candidates: List[Tuple[float, str, str]] = []
    for pattern in patterns:
        score, pieces = _align(_split_pattern(pattern), chunks, registry)
        if score == _NEG:
            continue
        text = _join(pieces, delimiters)
        if _reads(text, name, registry) is not None:
            candidates.append((score, text, pattern))
    if candidates:
        score, text, based_on = max(candidates, key=lambda item: item[0])
        parsed = _reads(text, name, registry) or {}
        return Suggestion(text, based_on, parsed.get("values", {}), parsed.get("raw", {}))
    guessed = _guess(name, registry, constructs)
    parsed = _reads(guessed, name, registry)
    if parsed is None:
        return None
    return Suggestion(guessed, None, parsed["values"], parsed["raw"])


__all__ = ["Suggestion", "suggest_pattern"]
