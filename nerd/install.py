"""How this nerd was installed, and how ``nerd upgrade`` moves it to a newer release.

nerd is installed in one of three ways:

* ``uv`` — ``uv tool install "nerd @ git+https://github.com/LucksLab/nerd"``
  (what ``scripts/install.sh`` runs). uv writes ``uv-receipt.toml`` into the
  tool's environment, naming the requirement it installed; ``nerd upgrade``
  runs ``uv tool upgrade nerd`` (same source) or ``uv tool install`` (another
  release).
* ``checkout`` — an editable install of a git checkout (``pip install -e .``).
  nerd does not pull for you: ``git pull`` in the checkout.
* ``pip`` — anything else; nerd says how to switch to the uv install.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nerd
from nerd.errors import NerdUserError
from nerd.specs.agents import INSTALL_SCRIPT

REPO = "https://github.com/LucksLab/nerd"
DEFAULT_BRANCH = "main"
INSTALL_LINE = "curl -LsSf %s | sh" % INSTALL_SCRIPT
#: The Python the install script asks uv for; uv downloads it when missing.
PYTHON = "3.12"


@dataclass
class Install:
    """This nerd: ``kind`` (uv, checkout or pip), its version and where it came from."""

    kind: str
    version: str
    prefix: str
    #: uv: the git URL or path it installed from (without ``?rev=``); checkout: the folder.
    source: Optional[str] = None
    #: uv: the tag, branch or commit the install is pinned to; None follows the default branch.
    ref: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _checkout_root() -> Optional[Path]:
    root = Path(nerd.__file__).resolve().parents[1]
    if (root / "pyproject.toml").is_file() and (root / ".git").exists():
        return root
    return None


def _receipt_requirement(prefix: Path) -> Optional[Dict[str, Any]]:
    receipt = prefix / "uv-receipt.toml"
    if not receipt.is_file():
        return None
    import tomllib

    try:
        data = tomllib.loads(receipt.read_text())
    except (OSError, ValueError):
        return None
    for req in data.get("tool", {}).get("requirements", []):
        if isinstance(req, dict) and req.get("name") == "nerd":
            return req
    return {}


def detect(prefix: Optional[Path] = None) -> Install:
    """How the running nerd was installed."""
    version = nerd.__version__
    prefix = Path(prefix or sys.prefix)
    root = _checkout_root()
    if root is not None:
        return Install("checkout", version, str(prefix), source=str(root))
    req = _receipt_requirement(prefix)
    if req is not None:
        source, ref = req.get("git"), None
        if source:
            source, _, query = source.partition("?")
            match = re.search(r"(?:^|&)(?:rev|tag|branch)=([^&]+)", query)
            ref = match.group(1) if match else None
        else:
            source = req.get("path") or req.get("directory") or req.get("url")
        return Install("uv", version, str(prefix), source=source, ref=ref)
    return Install("pip", version, str(prefix))


def find_uv() -> Optional[str]:
    """The uv executable: $UV, PATH, then where uv's installer and Homebrew put it."""
    candidates = [os.environ.get("UV"), shutil.which("uv"),
                  str(Path.home() / ".local" / "bin" / "uv"), str(Path.home() / ".cargo" / "bin" / "uv"),
                  "/opt/homebrew/bin/uv", "/usr/local/bin/uv"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def version_tuple(text: str) -> Tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text.split("+")[0])[:3])


def latest_version(ref: Optional[str] = None, *, source: Optional[str] = None,
                   timeout: float = 10.0) -> Optional[str]:
    """The version in pyproject.toml on GitHub at ``ref`` (default: the default branch).

    None when offline, or when ``source`` (where this nerd came from) is not the
    LucksLab repository: a fork or a local checkout has its own newest version.
    """
    import tomllib
    import urllib.request

    if source and source.rstrip("/").removesuffix(".git") != REPO:
        return None

    url = "https://raw.githubusercontent.com/LucksLab/nerd/%s/pyproject.toml" % (ref or DEFAULT_BRANCH)
    request = urllib.request.Request(url, headers={"User-Agent": "nerd/%s" % nerd.__version__})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - a fixed https URL
            return str(tomllib.loads(response.read().decode())["project"]["version"])
    except Exception:  # offline, rate-limited, a ref without pyproject.toml: the check just says unknown
        return None


def _requirement(source: str, ref: Optional[str]) -> str:
    url = source if "://" in source else Path(source).resolve().as_uri()
    return "nerd @ git+%s%s" % (url, "@%s" % ref if ref else "")


def upgrade_command(install: Install, to: Optional[str] = None, uv: Optional[str] = None) -> List[str]:
    """The uv command that upgrades ``install``: to ``to`` (a tag, a branch, or ``latest`` for the
    default branch), else along the source it was installed from.

    Raises NerdUserError for a checkout or a pip install, with what to do instead.
    """
    if install.kind == "checkout":
        raise NerdUserError(
            "this nerd runs from the git checkout %s, so nerd upgrade leaves it alone" % install.source,
            hint="Update it with `git -C %s pull`, or switch to the uv install: %s" % (
                shlex.quote(str(install.source)), INSTALL_LINE))
    if install.kind != "uv":
        raise NerdUserError(
            "this nerd was not installed with uv (%s), so nerd upgrade cannot update it" % install.prefix,
            hint="Install it with uv instead, which also makes upgrades one command: %s" % INSTALL_LINE)
    uv = uv or find_uv()
    if uv is None:
        raise NerdUserError("uv is not on this computer's PATH",
                            hint="Install uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`), then retry.")
    if to is None:  # along the same source: a branch moves on, a tag stays where it is
        return [uv, "tool", "upgrade", "nerd"]
    ref = None if to in ("latest", DEFAULT_BRANCH) else to
    return [uv, "tool", "install", "--python", PYTHON, _requirement(install.source or REPO, ref)]


def run_upgrade(command: List[str], *, quiet_stdout: bool = False) -> int:
    """Run the uv command, its output going to this terminal (stdout to stderr when
    ``quiet_stdout``, so --json keeps stdout for JSON); return its exit code."""
    return subprocess.run(command, check=False, stdout=sys.stderr if quiet_stdout else None).returncode


def installed_version(uv: str) -> Optional[str]:
    """The version uv now lists for nerd (after an upgrade, the running process still has the old one)."""
    try:
        out = subprocess.run([uv, "tool", "list"], check=False, capture_output=True, text=True).stdout
    except OSError:
        return None
    match = re.search(r"^nerd v(\S+)", out, re.M)
    return match.group(1) if match else None
