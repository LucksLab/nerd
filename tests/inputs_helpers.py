"""Shared helpers for the tests of nerd.inputs (tests/test_inputs_*.py).

Every test runs under conftest's autouse settings isolation, so no lab is
joined unless a test joins one; these helpers make a lab, FASTQ files and
sample rows, and run imports into a store under the test's tmp_path.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from nerd.inputs import create_inputs
from nerd.settings import registry
from nerd.settings.lab import init_lab

REPO = Path(__file__).resolve().parents[1]
DEMO_CONFIGS = REPO / "demo_folder" / "01_create_samples" / "configs"
DEMO_SHEET = DEMO_CONFIGS / "to_import" / "filtered.csv"

OWNER = "ekc"
PROJECT = "prj_" + "0" * 31 + "1"
#: A construct whose case gives the default numbering: 4 nt flank, target, 4 nt flank.
SEQUENCE = "ggacAUGCAUGCAUGCuucg"


def make_lab(tmp_path: Path, *, probes: Iterable[str] = ("dms", "etoh"),
             constructs: Iterable[Dict[str, Any]] = (), buffers: Iterable[Dict[str, Any]] = (),
             additives: Iterable[Dict[str, Any]] = ()) -> Path:
    """A lab folder with a few registry entries, as `nerd lab add` writes them."""
    root = init_lab(tmp_path / "lab", name="Test Lab").root
    for name in probes:
        registry.add_entry(root, registry.probe_entry(name=name), added_by="smf")
    for fields in constructs:
        registry.add_entry(root, registry.construct_entry(**fields), added_by="smf")
    for fields in buffers:
        registry.add_entry(root, registry.buffer_entry(**fields), added_by="smf")
    for fields in additives:
        registry.add_entry(root, registry.additive_entry(**fields), added_by="smf")
    return root


def standard_lab(tmp_path: Path) -> Path:
    """A lab with construct WT, buffer pH7 (10 mM MgCl2), probes dms/etoh and additives ZTP, MgCl2."""
    return make_lab(
        tmp_path,
        constructs=[{"name": "WT", "disp_name": "wt", "sequence": SEQUENCE}],
        buffers=[{"name": "pH7", "ph": 7.0, "components": ["MgCl2=10mM"]}],
        additives=[{"name": "ZTP", "kind": "ligand"}, {"name": "MgCl2", "kind": "metal"}],
    )


def fastq_dir(tmp_path: Path, names: Iterable[str]) -> Path:
    """A folder with a non-empty R1/R2 pair for each sample name."""
    folder = tmp_path / "fastq"
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        for read in ("R1", "R2"):
            (folder / ("%s_%s.fastq.gz" % (name, read))).write_bytes(b"@r\nACGT\n+\nIIII\n")
    return folder


def sample(name: str, folder: Path, **overrides: Any) -> Dict[str, Any]:
    """One sample row with sensible defaults; ``overrides`` replace or (as None) remove keys."""
    row: Dict[str, Any] = {
        "sample_name": name, "sequencing_run": "run1", "fq_dir": str(folder),
        "r1_file": "%s_R1.fastq.gz" % name, "r2_file": "%s_R2.fastq.gz" % name,
        "construct": "wt", "buffer": "pH7", "probe": "dms", "temperature_c": 37,
        "probe_concentration_m": 0.0158, "reaction_time_s": 60, "treated": 1, "replicate": 1,
        "rt_protocol": "MRT", "done_by": "ekc", "reaction_group": "g1",
    }
    for key, value in overrides.items():
        if value is None:
            row.pop(key, None)
        else:
            row[key] = value
    return row


RUN = {"run_name": "run1", "date": "240101", "sequencer": "MiSeq", "run_manager": "ekc"}


def time_course(tmp_path: Path, label: str = "g1", times=(30, 60, 120), prefix: str = "s",
                control: bool = True, **common: Any) -> List[Dict[str, Any]]:
    """Treated samples at ``times`` plus one untreated control at the last time."""
    names = ["%s%d" % (prefix, i) for i in range(len(times) + (1 if control else 0))]
    folder = fastq_dir(tmp_path, names)
    rows = [sample(names[i], folder, reaction_time_s=t, reaction_group=label, **common)
            for i, t in enumerate(times)]
    if control:
        # The control's treatment wins over ``common``.
        rows.append(sample(names[-1], folder, reaction_time_s=times[-1], reaction_group=label,
                           **dict(common, treated=0, probe="etoh", probe_concentration_m=0)))
    return rows


def run(store: Path, inputs: Dict[str, Any], **kwargs: Any):
    kwargs.setdefault("owner", OWNER)
    kwargs.setdefault("project_uuid", PROJECT)
    return create_inputs(store, inputs, **kwargs)


def query(store: Path, sql: str, params: Iterable[Any] = ()) -> List[sqlite3.Row]:
    conn = sqlite3.connect("%s?mode=ro" % Path(store).resolve().as_uri(), uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql, tuple(params)).fetchall()
    finally:
        conn.close()


def count(store: Path, table: str) -> int:
    return query(store, "SELECT COUNT(*) AS n FROM %s" % table)[0]["n"]


def codes(report) -> List[str]:
    return [issue.code for issue in report.issues]


def issue(report, code: str):
    found = [item for item in report.issues if item.code == code]
    assert found, "no %s issue in %s" % (code, [(i.code, i.message) for i in report.issues])
    return found[0]


def table_counts(store: Path, tables: Iterable[str]) -> Dict[str, int]:
    return {table: count(store, table) for table in tables}


INPUT_TABLES = (
    "constructs", "nucleotides", "buffers", "buffer_components", "additives", "probes",
    "sequencing_runs", "samples", "sample_additives", "reaction_groups", "reaction_group_members",
    "nmr_reactions", "nmr_reaction_additives", "nmr_trace_files",
)


def nothing_written(store: Path, before: Optional[Dict[str, int]] = None) -> bool:
    """True when the store does not exist, or every input table has the counts in ``before``."""
    if not Path(store).exists():
        return before is None
    return table_counts(store, INPUT_TABLES) == (before or {t: 0 for t in INPUT_TABLES})
