"""Scripted prompt sessions and a fake cluster, for the wizard tests.

``scripted(...)`` feeds keystrokes to every question asked inside it, the
way questionary's own tests do (a prompt_toolkit pipe input and a dummy
output). Keys sent ahead carry over from one question to the next, and the
pipe is closed after them, so a wizard that asks more than the script
answers fails with PromptCancelled instead of hanging.
"""

from __future__ import annotations

from contextlib import contextmanager
import shlex
import subprocess
from typing import Dict, Iterator, List, Optional, Tuple, Union

from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from nerd.prompts import prompt_io

ENTER = "\r"
DOWN = "\x1b[B"
UP = "\x1b[A"
SPACE = " "
CLEAR = "\x15"  # Ctrl-U: delete the line typed so far (or the default shown)
CTRL_C = "\x03"


@contextmanager
def scripted(*keys: str) -> Iterator[None]:
    with create_pipe_input() as pipe:
        pipe.send_text("".join(keys))
        pipe.close()
        with prompt_io(input=pipe, output=DummyOutput()):
            yield


def done(code: int, out: str = "", err: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], code, out, err)


MODULES = ("/hpc/software/lmod/Core:\nsingularity/3.8.1\nsingularityce/4.3.1-gcc-8.5.0\n"
           "apptainer/1.1.9(default)\n")


class FakeCluster:
    """Answers the shell commands setup, `executor test` and the sample draft's FASTQ listing send; records them.

    Use ``factory`` wherever a runner factory is expected, or patch
    ``nerd.settings.remote.default_runner_factory`` to return it.
    """

    def __init__(self, *, ssh_ok: Union[bool, List[bool]] = True, modules: str = MODULES, dirs_ok: bool = True,
                 image: bool = False, slurm: bool = True, runtime: bool = True,
                 files: Optional[Dict[str, List[str]]] = None) -> None:
        self.ssh_ok = ssh_ok
        #: Folder -> the names of the files in it, for `find DIR -maxdepth 1 -type f -print`.
        self.files = dict(files or {})
        self.modules = modules
        self.dirs_ok = dirs_ok
        self.image = image
        self.slurm = slurm
        self.runtime = runtime
        self.calls: List[Tuple[Optional[str], str]] = []

    def factory(self, profile):
        cluster = self

        class Runner:
            def run(self, command, timeout=60):
                cluster.calls.append((profile.options.get("host"), command))
                return cluster.answer(command)

        return Runner()

    def commands(self) -> List[str]:
        return [command for _, command in self.calls]

    def answer(self, command: str) -> subprocess.CompletedProcess:
        if command == "true":
            # A list answers the connection tests in turn (its last value repeats).
            ok = self.ssh_ok
            if isinstance(ok, list):
                ok = ok.pop(0) if len(ok) > 1 else ok[0]
            return done(0) if ok else done(255, "", "abc123@login: Permission denied (publickey).")
        if command.startswith("module -t avail"):
            return done(0, self.modules)
        if command.startswith("mkdir -p"):
            return done(0) if self.dirs_ok else done(1, "", "mkdir: cannot create directory: Permission denied")
        if "sbatch squeue sacct scancel" in command:
            return done(0) if self.slurm else done(1, "sbatch\n")
        if command.startswith("test -d"):
            return done(0) if self.dirs_ok else done(1)
        if "--version" in command:
            return done(0, "singularity-ce version 4.3.1\n") if self.runtime else done(1)
        if command.startswith("test -f") or command.startswith("test -r"):
            return done(0) if self.image else done(1)
        if command.startswith("find "):
            words = shlex.split(command)
            folder = words[1]
            if words[2:] != ["-maxdepth", "1", "-type", "f", "-print"]:
                raise AssertionError("unexpected command: %s" % command)
            if folder not in self.files:
                return done(1, "", "find: '%s': No such file or directory" % folder)
            return done(0, "".join("%s/%s\n" % (folder.rstrip("/"), name) for name in self.files[folder]))
        raise AssertionError("unexpected command: %s" % command)
