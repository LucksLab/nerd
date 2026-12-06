#!/usr/bin/env python3
"""Write docs/design/fixtures/*.json for the web UI design (docs/design/ui-brief.md).

Inputs (construct, buffer, sequencing runs, samples, reaction groups, NMR
reactions) come from the demo experiment's real metadata. Every reactivity, rate
and fit value is SYNTHETIC: drawn from a simple model so plots look plausible
(DMS reacts mainly with A and C; the fourU thermometer hairpin melts near
48 °C). The shapes are a proposal for the wave 4.5b API.

    python scripts/make_design_fixtures.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List

import yaml

from nerd import ids

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo_folder" / "01_create_samples" / "configs"
OUT = ROOT / "docs" / "design" / "fixtures"
NOTE = ("Example data for UI design. Inputs are the nerd demo experiment's real metadata; "
        "every reactivity, rate and fit value is synthetic. Shapes are a proposal for "
        "the wave 4.5b API. Regenerate with scripts/make_design_fixtures.py.")

rng = random.Random(7)
BASE_MS = 1_733_000_000_000  # 2024-11-30; fixture IDs sort by this clock
_clock = [0]


def gen_id(kind: str, minutes: float = 1.0) -> str:
    _clock[0] += int(minutes * 60_000)
    rand = hashlib.sha256(("%s%d" % (kind, _clock[0])).encode()).digest()[:10]
    return ids.new_id(kind, ms=BASE_MS + _clock[0], rand=rand)


def iso(identifier: str) -> str:
    import datetime as dt
    ms = ids.created_ms(identifier)
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sig(x: float, n: int = 4) -> float:
    return float("%.*g" % (n, x)) if x else 0.0


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------- lab registry

meta = yaml.safe_load((DEMO / "create_meta.yaml").read_text())["create"]
c = meta["constructs"][0]
nt_rows = read_csv(DEMO / "nt_info" / "fourU_WT.csv")
construct = {
    "id": ids.construct_id(c["sequence"]),
    "name": c["name"], "disp_name": c["disp_name"], "family": c["family"], "version": c["version"],
    "sequence": c["sequence"], "length_nt": len(c["sequence"]),
    "nucleotides": [{"site": int(r["site"]), "base": r["base"].upper(), "region": int(r["base_region"])}
                    for r in nt_rows],
    "added_by": "ppl_ekc",
}
b = meta["buffers"][0]
buffer = {"id": ids.named_id("buffer", b["name"]), "name": b["name"], "disp_name": b["disp_name"],
          "pH": b["pH"], "components": [
              {"name": "bis-tris", "concentration": 0.150, "unit": "M"},
              {"name": "Kx(HPO4)y", "concentration": 0.015, "unit": "M"},
              {"name": "KCl", "concentration": 0.025, "unit": "M"}],
          "composition_text": b["composition"], "added_by": "ppl_ekc"}
additives = [
    {"id": ids.named_id("additive", "ZTP"), "name": "ZTP", "kind": "ligand", "default_unit": "M", "added_by": "ppl_smf"},
    {"id": ids.named_id("additive", "MgCl2"), "name": "MgCl2", "kind": "metal", "default_unit": "M", "added_by": "ppl_ekc"},
]
probes = [{"id": ids.named_id("probe", "dms"), "name": "dms", "disp_name": "DMS", "solvent": "etoh"}]
people = [{"id": "ppl_ekc", "netid": "ekc", "name": "E. K. C."},
          {"id": "ppl_smf", "netid": "smf", "name": "S. M. F."},
          {"id": "ppl_jdl", "netid": "jdl", "name": "J. D. L."}]

# ---------------------------------------------------------------- inputs

seq_runs = [{"id": gen_id("sequencing_run"), "name": r["run_name"], "date": r["date"],
             "sequencer": r["sequencer"], "run_manager": r["run_manager"].lower()}
            for r in read_csv(DEMO / "to_import" / "sequencing_runs.csv")]
seq_by_name = {r["name"]: r["id"] for r in seq_runs}

sheet = read_csv(DEMO / "to_import" / "filtered.csv")
groups: Dict[str, Dict[str, Any]] = {}
samples: List[Dict[str, Any]] = []
for row in sorted(sheet, key=lambda r: (float(r["temperature"]), r["reaction_group"], float(r["reaction_time"]))):
    label = row["reaction_group"]
    if label not in groups:
        groups[label] = {"id": gen_id("reaction_group", 0.1), "label": label, "varies": "time",
                         "fixed": {"temperature_c": float(row["temperature"]), "construct": construct["id"],
                                   "buffer": buffer["id"], "probe": probes[0]["id"]},
                         "sample_ids": []}
    sample = {
        "id": gen_id("sample", 0.1), "name": row["sample_name"], "reaction_group": groups[label]["id"],
        "construct": construct["id"], "buffer": buffer["id"], "additives": [],
        "temperature_c": float(row["temperature"]), "probe": probes[0]["id"],
        "probe_concentration_m": float(row["probe_concentration"]),
        "reaction_time_s": float(row["reaction_time"]), "treated": row["treated"] == "1",
        "replicate": int(row["replicate"]), "rt_protocol": row["RT"],
        "sequencing_run": seq_by_name[row["sequencing_run_name"]],
        "r1": row["r1_file"], "r2": row["r2_file"], "done_by": row["done_by"].lower(),
    }
    groups[label]["sample_ids"].append(sample["id"])
    samples.append(sample)

# One synthetic endpoint group, so the UI has a temperature-axis example.
ep = {"id": gen_id("reaction_group"), "label": "EP_1", "varies": "temperature", "synthetic": True,
      "fixed": {"reaction_time_s": 600.0, "construct": construct["id"], "buffer": buffer["id"],
                "probe": probes[0]["id"]}, "sample_ids": []}
for i, temp in enumerate([20, 30, 40, 50, 60, 70], start=1):
    s = {"id": gen_id("sample", 0.1), "name": "%03d-EKC-WT-%dc-endpt-p" % (200 + i, temp),
         "reaction_group": ep["id"], "construct": construct["id"], "buffer": buffer["id"],
         "additives": [], "temperature_c": float(temp), "probe": probes[0]["id"],
         "probe_concentration_m": 0.0159, "reaction_time_s": 600.0, "treated": True, "replicate": 1,
         "rt_protocol": "MRT", "sequencing_run": seq_runs[-1]["id"],
         "r1": "synthetic_R1.fastq.gz", "r2": "synthetic_R2.fastq.gz", "done_by": "ekc", "synthetic": True}
    ep["sample_ids"].append(s["id"])
    samples.append(s)
groups["EP_1"] = ep
group_list = list(groups.values())

# ---------------------------------------------------------------- synthetic chemistry

TM_C, WIDTH_C = 48.0, 4.0
EA_KCAL = 15.0
R_KCAL = 0.0019872
K25 = {"A": 3e-4, "C": 1.5e-4, "G": 2e-5, "T": 5e-6}
nts = construct["nucleotides"]
roi = [n for n in nts if n["region"] == 1] or nts
roi_sites = [n["site"] for n in roi]
loop = set(roi_sites[len(roi_sites) // 2 - 3: len(roi_sites) // 2 + 3])
paired = {s for s in roi_sites if s not in loop}
k25 = {n["site"]: K25[n["base"]] * math.exp(rng.gauss(0, 0.5)) for n in nts}


def kobs(site: int, temp_c: float) -> float:
    t = temp_c + 273.15
    k = k25[site] * math.exp(-EA_KCAL / R_KCAL * (1 / t - 1 / 298.15))
    if site in paired:
        unfolded = 1 / (1 + math.exp((TM_C - temp_c) / WIDTH_C))
        k *= 0.04 + 0.96 * unfolded
    return k


def reactivity(sample: Dict[str, Any], noise: float = 0.1) -> Dict[str, Any]:
    """Per-nucleotide values as columns (one array per field), the shape plots take."""
    modrate, depth = [], []
    for n in nts:
        f = 0.002 * math.exp(rng.gauss(0, 0.4))
        if sample["treated"]:
            f += 1 - math.exp(-kobs(n["site"], sample["temperature_c"]) * sample["reaction_time_s"])
        modrate.append(sig(min(f * math.exp(rng.gauss(0, noise)), 1.0)))
        depth.append(int(rng.uniform(2e4, 1e5)))
    return {"site": [n["site"] for n in nts], "base": "".join(n["base"] for n in nts),
            "modrate": modrate, "depth": depth}


def qc(status: str, checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"status": status, "checks": checks}


# ---------------------------------------------------------------- results

results: List[Dict[str, Any]] = []
tasks: List[Dict[str, Any]] = []
SM_SETTINGS = {"plugin": "shapemapper", "params": {"dms_mode": True, "amplicon": True, "min_depth": 5000, "n_proc": 8}}


def add_task(step: str, owner: str, executor: str, state: str, scope: str, n: int, message: str = "") -> str:
    t = {"id": gen_id("task", 5), "step": step, "owner": "ppl_" + owner, "executor": executor,
         "state": state, "scope": scope, "result_count": n, "message": message}
    t["created_at"] = iso(t["id"])
    tasks.append(t)
    return t["id"]


def add_result(step: str, subject_kind: str, subject_id: str, owner: str, version: int, task: str,
               settings: Dict[str, Any], uses: List[Dict[str, Any]], payload: Dict[str, Any],
               qc_block: Dict[str, Any], pick=None, saved=False) -> Dict[str, Any]:
    r = {"id": gen_id("result", 0.2), "step": step, "subject": {"kind": subject_kind, "id": subject_id},
         "owner": "ppl_" + owner, "version": version, "task": task, "settings": settings, "uses": uses,
         "qc": qc_block, "pick": pick, "saved_to_lab": saved, "payload": payload}
    r["created_at"] = iso(r["id"])
    results.append(r)
    return r


sample_by_id = {s["id"]: s for s in samples}
mc_latest: Dict[str, Dict[str, Any]] = {}

task_mc = add_task("mut_count", "ekc", "quest", "completed", "11 reaction groups + EP_1", len(samples))
for s in samples:
    low = rng.random() < 0.05
    r = add_result("mut_count", "sample", s["id"], "ekc", 1, task_mc, SM_SETTINGS,
                   [{"kind": "sample", "id": s["id"]}], {"reactivity": reactivity(s)},
                   qc("completed_with_warnings" if low else "completed",
                      [{"name": "median_depth", "value": 3800 if low else 41000, "warn": 5000,
                        "level": "warn" if low else "ok"}]))
    mc_latest[s["id"]] = r

# ekc re-counts 25_4 with a stricter depth cut (v2); smf counts 37_4 independently.
task_mc2 = add_task("mut_count", "ekc", "quest", "completed", "25_4", 7)
for sid in groups["25_4"]["sample_ids"]:
    s = sample_by_id[sid]
    mc_latest[sid] = add_result("mut_count", "sample", sid, "ekc", 2, task_mc2,
                                {**SM_SETTINGS, "params": {**SM_SETTINGS["params"], "min_depth": 10000}},
                                [{"kind": "sample", "id": sid}], {"reactivity": reactivity(s, 0.08)},
                                qc("completed", []))
task_mc3 = add_task("mut_count", "smf", "quest", "completed", "37_4", 7)
smf_mc = {}
for sid in groups["37_4"]["sample_ids"]:
    smf_mc[sid] = add_result("mut_count", "sample", sid, "smf", 1, task_mc3, SM_SETTINGS,
                             [{"kind": "sample", "id": sid}], {"reactivity": reactivity(sample_by_id[sid])},
                             qc("completed", []))


def tc_payload(group: Dict[str, Any], noise: float = 0.15) -> Dict[str, Any]:
    temp = group["fixed"]["temperature_c"]
    sites = []
    for n in nts:
        k = kobs(n["site"], temp) * math.exp(rng.gauss(0, noise))
        err = abs(math.log(k)) * 0.02 + rng.uniform(0.05, 0.3)
        sites.append({"site": n["site"], "base": n["base"], "kobs_per_s": sig(k), "log_kobs": sig(math.log(k)),
                      "log_kobs_err": sig(err), "r2": sig(rng.uniform(0.85, 0.995), 3), "round": "constrained"})
    return {"temperature_c": temp, "sites": sites}


tc_by_group: Dict[str, Dict[str, Any]] = {}
task_tc = add_task("timecourse", "ekc", "local", "completed", "11 reaction groups", 11)
for g in group_list:
    if g["varies"] != "time":
        continue
    uses = [{"kind": "result", "id": mc_latest[sid]["id"], "role": "counts"} for sid in g["sample_ids"]]
    tc_by_group[g["label"]] = add_result(
        "timecourse", "reaction_group", g["id"], "ekc", 1, task_tc,
        {"engine": "python_baseline", "rounds": ["free", "global", "constrained"]}, uses, tc_payload(g),
        qc("completed", [{"name": "median_r2", "value": 0.96, "warn": 0.8, "level": "ok"}]), pick="picked",
        saved=g["label"] in {"10_1", "25_4", "52_1"})
task_tc2 = add_task("timecourse", "ekc", "local", "completed_with_warnings", "25_4", 1)
tc_by_group["25_4"] = add_result(
    "timecourse", "reaction_group", groups["25_4"]["id"], "ekc", 2, task_tc2,
    {"engine": "python_baseline", "rounds": ["free", "global", "constrained"], "exclude": [groups["25_4"]["sample_ids"][0]]},
    [{"kind": "result", "id": mc_latest[sid]["id"], "role": "counts"} for sid in groups["25_4"]["sample_ids"][1:]],
    tc_payload(groups["25_4"], 0.1),
    qc("completed_with_warnings", [{"name": "points_per_fit", "value": 5, "warn": 6, "level": "warn"}]))
task_tc3 = add_task("timecourse", "smf", "local", "completed", "37_4", 1)
smf_tc = add_result(
    "timecourse", "reaction_group", groups["37_4"]["id"], "smf", 1, task_tc3,
    {"engine": "python_baseline", "rounds": ["free", "constrained"]},
    [{"kind": "result", "id": smf_mc[sid]["id"], "role": "counts"} for sid in groups["37_4"]["sample_ids"]],
    tc_payload(groups["37_4"]), qc("completed", []), pick="picked")

# tempgrad: ekc melts across all time-course groups; smf runs Arrhenius below the melt.
task_tg = add_task("tempgrad", "ekc", "local", "completed", "4U_wt pH6.5_A 10-80 C", 1)
tg_uses = [{"kind": "result", "id": tc_by_group[label]["id"], "role": "point:%g C" % tc_by_group[label]["payload"]["temperature_c"]}
           for label in sorted(tc_by_group, key=lambda l: tc_by_group[l]["payload"]["temperature_c"])]
melt_sites = []
for n in nts:
    if n["site"] in paired and n["base"] in "AC":
        melt_sites.append({"site": n["site"], "base": n["base"], "tm_c": sig(TM_C + rng.gauss(0, 1.5), 3),
                           "dh_kcal_per_mol": sig(rng.uniform(35, 60), 3), "r2": sig(rng.uniform(0.9, 0.99), 3)})
add_result("tempgrad", "series", "4U_wt|pH6.5_A|dms|10-80C", "ekc", 1, task_tg,
           {"mode": "two_state_melt", "model": "free_kadd"}, tg_uses,
           {"series": {"construct": construct["id"], "buffer": buffer["id"], "temperatures_c": [u["role"] for u in tg_uses]},
            "sites": melt_sites},
           qc("completed", [{"name": "sites_fit", "value": len(melt_sites), "level": "ok"}]), pick="picked")
task_tg2 = add_task("tempgrad", "smf", "local", "completed", "4U_wt pH6.5_A 10-37 C", 1)
low_labels = [l for l in tc_by_group if tc_by_group[l]["payload"]["temperature_c"] <= 37]
arr_uses = [{"kind": "result", "id": (smf_tc if l == "37_4" else tc_by_group[l])["id"],
             "role": "point:%g C" % tc_by_group[l]["payload"]["temperature_c"]} for l in low_labels]
add_result("tempgrad", "series", "4U_wt|pH6.5_A|dms|10-37C", "smf", 1, task_tg2, {"mode": "arrhenius"}, arr_uses,
           {"sites": [{"site": n["site"], "base": n["base"],
                       "activation_energy_kcal_per_mol": sig(EA_KCAL + rng.gauss(0, 1.5), 3),
                       "ln_prefactor": sig(math.log(k25[n["site"]]) + EA_KCAL / (R_KCAL * 298.15), 4)}
                      for n in nts if n["base"] in "AC"]},
           qc("completed", []))

add_task("mut_count", "jdl", "quest", "running", "70_3 (re-count)", 0)
add_task("timecourse", "jdl", "local", "failed", "80_3", 0,
         "Fit did not converge for 31 of 82 sites; try the global round or exclude sample 078.")

# ---------------------------------------------------------------- NMR

nmr_reactions, nmr_results = [], []
task_nmr = add_task("nmr_kinetic_fit", "ekc", "local", "completed", "deg + add reactions", 0)
for fname, rtype in (("create_nmr_deg_samples.yaml", "deg"), ("create_nmr_add_samples.yaml", "add")):
    for rx in yaml.safe_load((DEMO / fname).read_text())["nmr_create"]["reactions"]:
        item = {"id": gen_id("nmr_reaction", 0.1), "reaction_type": rx["reaction_type"],
                "temperature_c": float(rx["temperature"]), "replicate": int(rx["replicate"]),
                "substrate": rx.get("substrate"), "probe": probes[0]["id"],
                "probe_concentration_m": rx.get("probe_conc"), "buffer": buffer["id"],
                "nmr_machine": rx.get("nmr_machine")}
        nmr_reactions.append(item)
        t = item["temperature_c"] + 273.15
        k = (2e-5 if rtype == "deg" else 4e-4) * math.exp(-20.0 / R_KCAL * (1 / t - 1 / 298.15)) * math.exp(rng.gauss(0, 0.05))
        r = {"id": gen_id("result", 0.1), "step": "nmr_kinetic_fit",
             "subject": {"kind": "nmr_reaction", "id": item["id"]}, "owner": "ppl_ekc", "version": 1,
             "task": task_nmr, "settings": {"model": "exponential"},
             "uses": [{"kind": "nmr_reaction", "id": item["id"]}], "qc": qc("completed", []),
             "pick": "picked", "saved_to_lab": False,
             "payload": {"k_per_s": sig(k), "k_err_per_s": sig(k * 0.04), "species": rx.get("substrate")}}
        r["created_at"] = iso(r["id"])
        nmr_results.append(r)
next(t for t in tasks if t["id"] == task_nmr)["result_count"] = len(nmr_results)

# ---------------------------------------------------------------- experiments (Home)

experiments = [
    {"id": "EKC.07.00.001", "name": "EKC.07.00.001", "title": "fourU thermometer, DMS temperature series",
     "owner": "ppl_ekc", "path": "~/LucksLab Dropbox/EKC/EKC.07.00.001", "last_activity": tasks[-1]["created_at"],
     "counts": {"samples": len(samples), "reaction_groups": len(group_list), "results": len(results) + len(nmr_results)},
     "running_tasks": 1, "picked_not_saved": 9, "this_fixture": True},
    {"id": "SMF.03.002", "name": "SMF.03.002", "title": "ZTP riboswitch titration", "owner": "ppl_smf",
     "path": "~/LucksLab Dropbox/SMF/SMF.03.002", "last_activity": "2024-11-28T16:02:00Z",
     "counts": {"samples": 212, "reaction_groups": 24, "results": 260}, "running_tasks": 0, "picked_not_saved": 0},
    {"id": "JDL.01.004", "name": "JDL.01.004", "title": "NMR NTP adduction kinetics", "owner": "ppl_jdl",
     "path": "~/LucksLab Dropbox/JDL/JDL.01.004", "last_activity": "2024-11-20T10:44:00Z",
     "counts": {"samples": 0, "nmr_reactions": 19, "results": 19}, "running_tasks": 0, "picked_not_saved": 3},
]


def write(name: str, data: Dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps({"_note": NOTE, **data}, indent=None if name == "results.json" else 1, separators=(",", ":")) + "\n")


write("lab.json", {"lab": {"name": "LucksLab", "path": "~/LucksLab Dropbox/nerd-lab"},
                   "registry": {"constructs": [construct], "buffers": [buffer], "additives": additives,
                                "probes": probes, "people": people}})
write("experiments.json", {"experiments": experiments})
write("inputs.json", {"experiment": "EKC.07.00.001", "owner": "ppl_ekc", "sequencing_runs": seq_runs,
                      "reaction_groups": group_list, "samples": samples})
write("results.json", {"experiment": "EKC.07.00.001", "results": results})
write("nmr.json", {"experiment": "EKC.07.00.001", "nmr_reactions": nmr_reactions, "results": nmr_results})
write("tasks.json", {"experiment": "EKC.07.00.001", "tasks": tasks})
print("wrote %s: %d samples, %d groups, %d results, %d NMR reactions, %d tasks"
      % (OUT.relative_to(ROOT), len(samples), len(group_list), len(results), len(nmr_reactions), len(tasks)))
