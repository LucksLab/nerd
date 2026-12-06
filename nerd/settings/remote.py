"""Talking to a cluster while setting it up: the SSH test, modules, folders.

Each function sends one shell command through a *runner factory*, the
same interface ``nerd doctor`` uses: ``factory(profile)`` returns an object
whose ``run(command, timeout)`` gives a :class:`subprocess.CompletedProcess`.
The default (:func:`default_runner_factory`) is doctor's, which runs the
command over ``ssh -o BatchMode=yes`` with a timeout, so nerd never waits
on a password prompt. Tests pass a fake factory; nothing here opens a
connection on import.

Every function returns a JSON-ready dict with ``ok``, a plain ``message``
and, on failure, a ``hint``, so the terminal wizard and the web UI show the
same words.
"""

from __future__ import annotations

import re
import shlex
import shutil
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from nerd.scheduler.profiles import ExecutorProfile

SSH_TIMEOUT = 10
#: Lmod prints ``avail`` to stderr; ask for both spellings of the runtime.
MODULE_COMMAND = "module -t avail singularity 2>&1; module -t avail apptainer 2>&1"
_MODULE = re.compile(r"^((?:singularity|singularityce|apptainer)[\w.+-]*)/([\w.+-]+)$", re.I)

RunnerFactory = Callable[[ExecutorProfile], Any]


def default_runner_factory() -> RunnerFactory:
    """doctor's runner (SSH with BatchMode and a timeout). Tests replace this function."""
    from nerd.doctor import default_runner

    return default_runner


def _runner(alias: str, factory: Optional[RunnerFactory], *,
            preamble: Optional[Sequence[str]] = None) -> Any:
    options: Dict[str, Any] = {"host": alias}
    if preamble:
        options["preamble"] = list(preamble)
    profile = ExecutorProfile(name=alias, executor_type="ssh_slurm", options=options)
    return (factory or default_runner_factory())(profile)


def _detail(result: Any) -> str:
    for text in (result.stderr, result.stdout):
        lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
        if lines:
            return lines[-1]
    return "exit %s" % result.returncode


def login_hint(alias: str) -> str:
    return ("Open another Terminal window and run `ssh %s` once: log in with your password "
            "(and Duo). The ControlMaster lines keep that login open for 15 minutes, so nerd "
            "can connect without asking. Then try again." % alias)


def try_ssh(alias: str, *, runner_factory: Optional[RunnerFactory] = None) -> Dict[str, Any]:
    """``ssh -o BatchMode=yes ALIAS true``: can nerd connect without a prompt?"""
    from nerd.doctor import default_runner

    factory = runner_factory or default_runner_factory()
    if factory is default_runner and shutil.which("ssh") is None:
        return {"ok": False, "alias": alias,
                "message": "OpenSSH (ssh) is not installed on this computer.",
                "hint": "Install the OpenSSH client, then try again."}
    result = _runner(alias, factory).run("true", timeout=SSH_TIMEOUT)
    if result.returncode == 0:
        return {"ok": True, "alias": alias, "message": "nerd connected to %s." % alias}
    return {"ok": False, "alias": alias,
            "message": "nerd could not connect to %s without a prompt: %s" % (alias, _detail(result)),
            "hint": login_hint(alias)}


def _version_key(name: str, version: str) -> tuple:
    head = version.split("-", 1)[0]
    numbers = tuple(int(part) for part in re.findall(r"\d+", head))
    return numbers, version, name


def parse_module_avail(text: str) -> List[str]:
    """Module names from ``module -t avail`` output, newest version first."""
    found = {}
    for raw in (text or "").splitlines():
        line = re.sub(r"\((?:default|D|L)\)|<[^>]*>", "", raw).strip()
        match = _MODULE.match(line)
        if match:
            found[line] = _version_key(match.group(1).lower(), match.group(2))
    return sorted(found, key=lambda name: found[name], reverse=True)


def preamble_module(preamble: Any) -> Optional[str]:
    """``X`` from a ``module load X`` line in a preamble."""
    lines = [preamble] if isinstance(preamble, str) else list(preamble or [])
    for line in lines:
        match = re.match(r"^\s*module\s+load\s+(\S+)", str(line))
        if match:
            return match.group(1)
    return None


def singularity_modules(alias: str, *, fallback: Optional[str] = None,
                        runner_factory: Optional[RunnerFactory] = None) -> Dict[str, Any]:
    """The Singularity or Apptainer modules the cluster offers, newest first.

    ``default`` is the newest, or ``fallback`` (the preset's module) when
    the list cannot be read.
    """
    result = _runner(alias, runner_factory).run(MODULE_COMMAND, timeout=30)
    modules = parse_module_avail("%s\n%s" % (result.stdout or "", result.stderr or ""))
    if modules:
        return {"ok": True, "modules": modules, "default": modules[0], "source": "cluster",
                "message": "%s offers %s; the newest is %s." % (
                    alias, ", ".join(modules), modules[0])}
    return {"ok": False, "modules": [fallback] if fallback else [], "default": fallback,
            "source": "preset",
            "message": "Could not list Singularity modules on %s (%s); using %s." % (
                alias, _detail(result), fallback or "no module")}


def make_dirs(alias: str, folders: Iterable[str], *,
              runner_factory: Optional[RunnerFactory] = None) -> Dict[str, Any]:
    """``mkdir -p`` each folder on the cluster and check it is writable."""
    folders = [str(folder) for folder in folders if folder]
    quoted = " ".join(shlex.quote(folder) for folder in folders)
    command = ("mkdir -p %s && for d in %s; do test -w \"$d\" || { echo \"$d\"; exit 1; }; done"
               % (quoted, quoted))
    result = _runner(alias, runner_factory).run(command, timeout=SSH_TIMEOUT * 3)
    if result.returncode == 0:
        return {"ok": True, "folders": folders,
                "message": "Created (or found) %s on %s." % (", ".join(folders), alias)}
    return {"ok": False, "folders": folders,
            "message": "Could not create %s on %s: %s" % (", ".join(folders), alias, _detail(result)),
            "hint": "Check the paths; on Quest your scratch folder is /scratch/<netid>."}


def check_dirs(runner: Any, folders: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    """For each ``label: folder``, whether it exists and is writable (no folder is created)."""
    checked: Dict[str, Dict[str, Any]] = {}
    for label, folder in folders.items():
        quoted = shlex.quote(str(folder))
        result = runner.run("test -d %s && test -w %s" % (quoted, quoted), timeout=SSH_TIMEOUT * 3)
        checked[label] = {"ok": result.returncode == 0, "folder": str(folder)}
    return checked
