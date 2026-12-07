"""Copy the demo experiment out of a nerd source checkout (``nerd demo``).

The demo ships about 25 MB of FASTQ files, so it lives in the git repository
(``demo_folder/``) rather than in the wheel. ``nerd demo`` finds it next to
the imported ``nerd`` package, which works for editable installs and for
running from a checkout.

The copy is a new experiment: ``nerd demo`` makes it with ``nerd init``'s
code, so you are its owner (your NetID, else your OS login), it has its own
experiment_id and an empty inputs store, and every step of the quick start
runs in it as written.
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import List, Optional

import nerd

CLONE_HINT = (
    "nerd demo copies demo_folder/ from a nerd source checkout, and this nerd was "
    "installed without one. Clone the repository and install it in editable mode:\n"
    "  git clone https://github.com/LucksLab/nerd.git\n"
    "  pip install -e ./nerd\n"
    "then run 'nerd demo' again (or use nerd/demo_folder directly)."
)

# Run outputs that may sit in a checkout's demo_folder after someone ran it
# in place; a fresh copy should not carry them along.
_OUTPUT_DIRS = {
    "outputs", "run_logs", "create", "nmr_create", "nmr_deg_kinetics", "nmr_add_kinetics",
    "nmr_kinetic_fit", "tempgrad_fit", "tempgrad", "mut_count", "probe_timecourse", "timecourse",
    "drop", "nerd_output",
}
# The demo's own .nerd/ (its experiment.toml marks the folder as the demo); the
# copy gets a new one from `nerd init`.
_PROJECT_DIR = ".nerd"
DEMO_NAME = "nerd-demo"

# The README quick start, in order.
STEPS: List[str] = [
    "nerd create samples 01_create_samples/configs/create_meta.yaml",
    "nerd create samples 01_create_samples/configs/create_probing_samples.yaml",
    "nerd create nmr 01_create_samples/configs/create_nmr_deg_samples.yaml",
    "nerd create nmr 01_create_samples/configs/create_nmr_add_samples.yaml",
    "nerd run nmr_kinetic_fit 02_nmr_kinetics/fit_deg.yaml",
    "nerd run nmr_kinetic_fit 02_nmr_kinetics/fit_add.yaml",
    "nerd run tempgrad 03_nmr_arrhenius/tempgrad_deg.yaml",
    "nerd run tempgrad 03_nmr_arrhenius/tempgrad_atp_c8.yaml",
    "nerd run mut_count 04_run_mutcounts/mutcount_1.yaml",
    "nerd run timecourse 05_probe_tc_kinetics/config.yaml",
    "nerd run tempgrad 06_probe_tempgrad_fit/config.yaml",
]


class DemoError(RuntimeError):
    """The demo cannot be copied; the message says what to do."""


def source_demo() -> Optional[Path]:
    """The checkout's demo_folder, or None for an installed (non-editable) nerd."""
    candidate = Path(nerd.__file__).resolve().parents[1] / "demo_folder"
    if (candidate / ".nerd" / "experiment.toml").is_file():
        return candidate
    return None


def _ignore_outputs(root: Path):
    """shutil.copytree ignore: stores anywhere, run outputs at the top two levels, the demo's .nerd/."""
    def ignore(directory: str, names: List[str]) -> List[str]:
        here = Path(directory)
        top = here == root or here.parent == root
        return [
            name for name in names
            if name.endswith((".sqlite", ".sqlite-wal", ".sqlite-shm", ".DS_Store"))
            or (top and name in _OUTPUT_DIRS and (here / name).is_dir())
            or (here == root and name == _PROJECT_DIR)
        ]
    return ignore


def copy_demo(destination: Path, source: Optional[Path] = None) -> Path:
    """Copy the demo inputs to ``destination`` (which must not exist or be empty) as a new experiment."""
    from nerd.settings.services import project_new

    source = source or source_demo()
    if source is None:
        raise DemoError(CLONE_HINT)
    destination = destination.expanduser().resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise DemoError(
            "Refusing to copy the demo into %s: it already exists and is not empty. "
            "Pass a new directory, for example 'nerd demo nerd-demo-2'." % destination
        )
    if destination.exists():
        destination.rmdir()
    shutil.copytree(source, destination, ignore=_ignore_outputs(source), symlinks=False)
    project_new(destination, name=DEMO_NAME, existing=True)
    return destination
