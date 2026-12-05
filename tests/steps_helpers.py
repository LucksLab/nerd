"""Builders for the nerd.steps tests: an inputs store with rows inserted directly
into the A1 schema (in the demo's shapes), and synthetic mut_count profiles.
"""

from __future__ import annotations

import csv
import math
import uuid
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from nerd import ids
from nerd.steps import mut_count as mc
from nerd.steps.stores import Workspace, inputs_path
from nerd.store import open_store
from nerd.store.connect import transaction

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "demo_folder"
STUB = REPO / "scripts" / "demo_stubs" / "shapemapper"
FOURU_SEQUENCE = "ggtgtaagggtgaagtgtaAGGTTGAACTTTTGAATAGTGATTCAGGAGGTTAATGGAAgtaaaggtaatgaaggtgaag"
FOURU_NT_INFO = DEMO / "01_create_samples" / "configs" / "nt_info" / "fourU_WT.csv"
NMR_DEG = DEMO / "demo_data" / "nmr_degradation_data"
# A short construct for fits: fast, and every base is represented.
TINY_SEQUENCE = "AACCAGCUAACG"

BUFFER = ids.named_id("buffer", "Schwalbe_bistris")
PROBE = ids.named_id("probe", "dms")
DMS_M = 0.015852692


def fourU_nucleotides() -> List[Dict[str, object]]:
    with FOURU_NT_INFO.open(encoding="utf-8-sig", newline="") as handle:
        return [{"site": int(r["site"]), "base": r["base"], "base_region": r["base_region"]}
                for r in csv.DictReader(handle)]


class Project:
    """A project folder with an inputs store owned by ``owner``."""

    def __init__(self, root: Path, owner: str = "ekc") -> None:
        self.root = Path(root)
        self.owner = owner
        self.uuid = str(uuid.uuid4())
        self.conn = open_store(inputs_path(self.root), "inputs", create=True, owner=owner,
                               project_uuid=self.uuid)
        self.run_id = ids.new_id("sequencing_run")
        with transaction(self.conn):
            self.conn.execute("INSERT INTO buffers (id, name, disp_name, pH, composition) VALUES (?, ?, ?, ?, ?)",
                              (BUFFER, "Schwalbe_bistris", "pH6.5_A", 6.5,
                               "150 mM bis-tris, 15 mM Kx(HPO4)y, 25 mM KCl"))
            self.conn.execute("INSERT INTO probes (id, name, disp_name, solvent) VALUES (?, 'dms', 'DMS', 'etoh')",
                              (PROBE,))
            self.conn.execute("INSERT INTO sequencing_runs (id, run_name, date, sequencer, run_manager) "
                              "VALUES (?, '230607_M05164_0144', '230607', 'MiSeq', 'EKC')", (self.run_id,))
        self.fourU = self.add_construct("4U_wt", FOURU_SEQUENCE, fourU_nucleotides())
        self.tiny = self.add_construct("tiny", TINY_SEQUENCE, [
            {"site": i + 1, "base": b, "base_region": "1"} for i, b in enumerate(TINY_SEQUENCE)])

    def workspace(self, person: Optional[str] = None, **kwargs) -> Workspace:
        return Workspace(self.root, person or self.owner, **kwargs)

    def add_construct(self, disp_name: str, sequence: str, nts: Sequence[Mapping[str, object]]) -> str:
        construct_id = ids.construct_id(sequence)
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO constructs (id, family, name, version, sequence, disp_name) VALUES (?, ?, ?, ?, ?, ?)",
                (construct_id, "test", disp_name, "1", sequence, disp_name))
            self.conn.executemany(
                "INSERT INTO nucleotides (construct_id, site, base, base_region) VALUES (?, ?, ?, ?)",
                [(construct_id, nt["site"], nt["base"], nt["base_region"]) for nt in nts])
        return construct_id

    def add_sample(self, name: str, *, construct: Optional[str] = None, temperature: float = 37.0,
                   time_s: float = 0.0, treated: bool = True, replicate: int = 1, rt: str = "MRT",
                   probe_conc: float = DMS_M, fq_dir: Optional[Path] = None,
                   additives: Iterable[tuple] = ()) -> str:
        sample_id = ids.new_id("sample")
        fq_dir = Path(fq_dir) if fq_dir else self.root / "fastq"
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO samples (id, sample_name, sequencing_run_id, fq_source, fq_dir, r1_file, r2_file, "
                "construct_id, buffer_id, probe_id, temperature_c, probe_concentration_m, reaction_time_s, "
                "treated, replicate, rt_protocol, done_by) VALUES (?, ?, ?, 'local', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sample_id, name, self.run_id, str(fq_dir), "%s_R1.fastq.gz" % name, "%s_R2.fastq.gz" % name,
                 construct or self.tiny, BUFFER, PROBE, temperature, probe_conc if treated else 0.0,
                 time_s if treated else 0.0, int(treated), replicate, rt, "EKC"))
            for additive_id, conc, unit in additives:
                self.conn.execute("INSERT OR IGNORE INTO additives (id, name, kind) VALUES (?, ?, 'ligand')",
                                  (additive_id, additive_id[4:]))
                self.conn.execute("INSERT INTO sample_additives VALUES (?, ?, ?, ?)",
                                  (sample_id, additive_id, conc, unit))
        return sample_id

    def add_group(self, label: str, varies: str, members: Iterable[str], **fixed) -> str:
        group_id = ids.new_id("reaction_group")
        columns = ["id", "label", "varies"] + list(fixed)
        with transaction(self.conn):
            self.conn.execute("INSERT INTO reaction_groups (%s) VALUES (%s)" % (
                ", ".join(columns), ", ".join("?" for _ in columns)), [group_id, label, varies] + list(fixed.values()))
            self.conn.executemany("INSERT INTO reaction_group_members (group_id, sample_id) VALUES (?, ?)",
                                  [(group_id, sample_id) for sample_id in members])
        return group_id

    def add_nmr_reaction(self, temperature: float, replicate: int, trace: Path, *, reaction_type: str = "deg",
                         substrate: str = "none", substrate_conc: float = 0.0) -> str:
        reaction_id = ids.new_id("nmr_reaction")
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO nmr_reactions (id, reaction_type, temperature_c, replicate, num_scans, "
                "time_per_read_min, total_kinetic_reads, total_kinetic_time_s, probe_id, probe_concentration_m, "
                "probe_solvent, substrate, substrate_concentration_m, buffer_id, nmr_machine, kinetic_data_dir) "
                "VALUES (?, ?, ?, ?, 64, 5.0, 96, 28800.0, ?, 0.01585, 'etoh', ?, ?, ?, 'A600', ?)",
                (reaction_id, reaction_type, temperature, replicate, PROBE, substrate, substrate_conc, BUFFER,
                 str(trace.with_suffix("").resolve())))
            role = "decay_trace" if reaction_type == "deg" else "peak_trace"
            self.conn.execute("INSERT INTO nmr_trace_files (nmr_reaction_id, role, path, species) "
                              "VALUES (?, ?, ?, ?)", (reaction_id, role, str(trace.resolve()), "dms"))
        return reaction_id

    def close(self) -> None:
        self.conn.close()


# ---------------------------------------------------------------------------
# Synthetic mut_count results
# ---------------------------------------------------------------------------

def write_profile(sample_dir: Path, name: str, bases: Sequence[str], rates: Sequence[Optional[float]],
                  depth: int = 5000) -> Path:
    """A ShapeMapper-shaped profile: the columns mut_count reads."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    path = sample_dir / ("%s_%s_profile.txt" % (name, name))
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["Nucleotide", "Sequence", "Modified_mutations", "Modified_read_depth", "Modified_rate"])
        for index, (base, rate) in enumerate(zip(bases, rates), start=1):
            writer.writerow([index, base, 0, depth, "nan" if rate is None else "%.10g" % rate])
    return path


def model_fmod(t: float, kappa: float, kdeg: float = 1e-3, fmod0: float = 0.002) -> float:
    """The baseline engine's fmod(t), for synthetic time courses."""
    return 1.0 - math.exp(-kappa * (1.0 - math.exp(-kdeg * t))) + fmod0


def count(ws: Workspace, sample_ids: Iterable[str], rates: Mapping[str, Sequence[Optional[float]]],
          work: Path, **record_kwargs) -> Dict[str, object]:
    """Record a mut_count result for each sample from synthetic rates (by sample ID)."""
    recorded = {}
    for unit in mc.select_mut_count(ws, samples=list(sample_ids)):
        bases = [nt["base"] for nt in unit.data.nucleotides]
        sample_dir = Path(work) / ws.owner / unit.data.sample_name
        write_profile(sample_dir, unit.data.sample_name, bases, rates[unit.subject_id])
        recorded[unit.subject_id] = mc.record_mut_count(ws, unit, sample_dir, **record_kwargs)
    return recorded


def kappas_for(temperature: float, sites: int) -> List[float]:
    """Per-site kappa growing with temperature, so kobs differs across a series."""
    scale = math.exp((temperature - 37.0) / 15.0)
    return [0.05 * scale * (1 + 0.3 * (site % 4)) for site in range(sites)]


def time_course(project: Project, label: str, temperature: float, *, times=(0, 120, 600, 1800, 3600),
                replicate: int = 1, construct: Optional[str] = None, rt: str = "MRT") -> Dict[str, object]:
    """A time-axis group at one temperature; returns its ID, sample IDs and synthetic rates."""
    samples, rates = [], {}
    construct = construct or project.tiny
    n_sites = len(TINY_SEQUENCE) if construct == project.tiny else len(FOURU_SEQUENCE)
    kappas = kappas_for(temperature, n_sites)
    for t in times:
        treated = t > 0
        name = "%s_t%d" % (label, t)
        sample_id = project.add_sample(name, construct=construct, temperature=temperature, time_s=float(t),
                                       treated=treated, replicate=replicate, rt=rt)
        samples.append(sample_id)
        rates[sample_id] = [model_fmod(float(t), kappa) for kappa in kappas]
    group_id = project.add_group(label, "time", samples, construct_id=construct, temperature_c=temperature)
    return {"id": group_id, "label": label, "samples": samples, "rates": rates, "temperature": temperature}
