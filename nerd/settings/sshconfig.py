"""Reading ``~/.ssh/config`` Host entries, and adding a Quest one.

nerd connects with your own ``ssh`` and an OpenSSH ``Host`` alias; it never
asks for, or stores, a password. The setup wizard lists the aliases you
already have, finds the ones that reach a cluster's login node, and, only
after you confirm, appends a ``Host`` block for one that is missing
(:func:`append_host_block`).

The reader is deliberately small: it reads ``Host`` lines and the options
under each (``HostName``, ``User``, ...), case-insensitively, with ``key
value`` or ``key=value``. It does not follow ``Include`` or evaluate
``Match`` blocks; ``ssh -G`` remains the authority when nerd connects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shlex
from typing import Dict, List, Mapping, Optional

from nerd.settings.errors import SettingsError

QUEST_LOGIN = "login.quest.northwestern.edu"
_WILDCARD = re.compile(r"[*?!]")
_ALIAS = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class HostEntry:
    """One ``Host`` block: its patterns and options (keys lower-cased)."""

    patterns: List[str]
    options: Dict[str, str] = field(default_factory=dict)
    line: int = 0

    @property
    def aliases(self) -> List[str]:
        """The patterns that are plain names (no wildcards or negation)."""
        return [p for p in self.patterns if not _WILDCARD.search(p)]

    @property
    def hostname(self) -> Optional[str]:
        return self.options.get("hostname")

    @property
    def user(self) -> Optional[str]:
        return self.options.get("user")

    def reaches(self, host: str) -> bool:
        """Does this entry connect to ``host`` (by HostName, or by being named it)?"""
        target = host.lower()
        if self.hostname:
            return self.hostname.lower() == target
        return any(alias.lower() == target for alias in self.aliases)

    def to_dict(self) -> Dict[str, object]:
        return {"aliases": self.aliases, "hostname": self.hostname, "user": self.user,
                "line": self.line}


def ssh_config_path(environ: Optional[Mapping[str, str]] = None) -> Path:
    """``$HOME/.ssh/config`` (HOME from ``environ`` when given)."""
    env = os.environ if environ is None else environ
    home = Path(env["HOME"]) if env.get("HOME") else Path.home()
    return home / ".ssh" / "config"


def _split(line: str) -> Optional[tuple]:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    match = re.match(r"^(\S+?)(?:\s*=\s*|\s+)(.*)$", stripped)
    if not match:
        return stripped.lower(), ""
    return match.group(1).lower(), match.group(2).strip()


def read_host_entries(path: Optional[Path] = None) -> List[HostEntry]:
    """Every ``Host`` block in an OpenSSH config; a missing file has none."""
    source = Path(path) if path is not None else ssh_config_path()
    try:
        text = source.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise SettingsError("Could not read %s: %s" % (source, exc)) from exc
    entries: List[HostEntry] = []
    current: Optional[HostEntry] = None
    for number, line in enumerate(text.splitlines(), start=1):
        parsed = _split(line)
        if parsed is None:
            continue
        key, value = parsed
        if key == "host":
            try:
                patterns = shlex.split(value)
            except ValueError:
                patterns = value.split()
            current = HostEntry(patterns=patterns, line=number)
            entries.append(current)
        elif key == "match":
            current = None  # options under Match apply conditionally; ignore them
        elif current is not None:
            current.options.setdefault(key, value.strip('"'))
    return entries


def aliases_reaching(host: str, entries: List[HostEntry]) -> List[str]:
    """Plain aliases whose entry connects to ``host``, in file order (no duplicates)."""
    found: List[str] = []
    for entry in entries:
        if entry.reaches(host):
            for alias in entry.aliases:
                if alias not in found and alias.lower() != host.lower():
                    found.append(alias)
    return found


def all_aliases(entries: List[HostEntry]) -> List[str]:
    found: List[str] = []
    for entry in entries:
        for alias in entry.aliases:
            if alias not in found:
                found.append(alias)
    return found


def free_alias(entries: List[HostEntry], preferred: str = "quest") -> str:
    """``preferred`` unless another Host uses it; then ``preferred-nerd``, ``preferred-nerd2``..."""
    taken = {alias.lower() for alias in all_aliases(entries)}
    if preferred.lower() not in taken:
        return preferred
    candidate = "%s-nerd" % preferred
    number = 2
    while candidate.lower() in taken:
        candidate = "%s-nerd%d" % (preferred, number)
        number += 1
    return candidate


def validate_alias(value: str) -> str:
    text = (value or "").strip()
    if not _ALIAS.match(text):
        raise SettingsError("%r is not an SSH alias: use letters, digits, '.', '_' or '-'." % value,
                            hint="For example: quest")
    return text


def host_block(alias: str, *, hostname: str, user: str) -> str:
    """An OpenSSH ``Host`` block that reuses one login for 15 minutes (ControlMaster).

    nerd connects several times while it submits and collects a job; with
    ControlMaster, logging in once (``ssh ALIAS``, with password and Duo)
    covers them all. No password or key path is written.
    """
    alias = validate_alias(alias)
    return "\n".join([
        "Host %s" % alias,
        "    HostName %s" % hostname,
        "    User %s" % user,
        "    ServerAliveInterval 60",
        "    ServerAliveCountMax 3",
        "    ControlMaster auto",
        "    ControlPath ~/.ssh/nerd-%C",
        "    ControlPersist 15m",
    ]) + "\n"


def quest_host_block(netid: str, alias: str = "quest") -> str:
    """The ``Host`` block for Northwestern Quest."""
    return host_block(alias, hostname=QUEST_LOGIN, user=netid)


def append_host_block(block: str, path: Optional[Path] = None) -> Path:
    """Append ``block`` to the SSH config (creating ``~/.ssh`` 0700 and the file 0600).

    Refuses when one of the block's aliases is already a Host there. Call it
    only after the person has seen the block and agreed.
    """
    target = Path(path) if path is not None else ssh_config_path()
    first = block.strip().splitlines()[0] if block.strip() else ""
    if not first.lower().startswith("host "):
        raise SettingsError("Not an OpenSSH Host block: %r" % first)
    new_aliases = [a.lower() for a in first.split()[1:]]
    existing = {alias.lower() for alias in all_aliases(read_host_entries(target))}
    clash = [alias for alias in new_aliases if alias in existing]
    if clash:
        raise SettingsError("%s already has a Host %s; nerd will not add a second one."
                            % (target, clash[0]), hint="Pick another alias, or edit the file by hand.")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    existing_text = target.read_text(encoding="utf-8") if target.exists() else ""
    prefix = ""
    if existing_text and not existing_text.endswith("\n"):
        prefix = "\n"
    if existing_text.strip():
        prefix += "\n"
    with target.open("a", encoding="utf-8") as handle:
        handle.write(prefix + "# Added by nerd setup.\n" + block)
    os.chmod(target, 0o600)
    return target
