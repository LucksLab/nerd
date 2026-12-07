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

# ================================================================ wave 4.6 additions
# What the v7 prototype invented, so the Svelte app's MockApi can serve it
# (docs/design/ui-handoff-v7.md §4, §6). Everything below draws from its own
# random stream and from hashes, so the values above don't move.

rng2 = random.Random(46)
PROJECT, NMR_PROJECT = "EKC.07.00.001", "EKC.07.00.002"


def h01(*parts: Any) -> float:
    """A stable number in [0, 1) from the parts, like the prototype's hz()."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:6], "big") / float(1 << 48)


def median(values: List[float]) -> float:
    vals = sorted(v for v in values if v is not None and math.isfinite(v))
    return vals[len(vals) // 2] if vals else float("nan")


group_by_label = {g["label"]: g for g in group_list}
time_groups = [g for g in group_list if g["varies"] == "time"]
result_by_id = {r["id"]: r for r in results}

# Tasks name the experiment and the subjects they ran on, so the sidebar can show
# what is running or failed (§4 tasks).
for t in tasks:
    t["experiment"] = PROJECT
    t["subjects"] = []
next(t for t in tasks if t["id"] == task_nmr)["experiment"] = NMR_PROJECT
next(t for t in tasks if t["id"] == task_mc)["subjects"] = [s["id"] for s in samples]
next(t for t in tasks if t["id"] == task_mc2)["subjects"] = list(groups["25_4"]["sample_ids"])
next(t for t in tasks if t["id"] == task_mc3)["subjects"] = list(groups["37_4"]["sample_ids"])
next(t for t in tasks if t["id"] == task_tc)["subjects"] = [g["id"] for g in time_groups]
next(t for t in tasks if t["id"] == task_tc2)["subjects"] = [groups["25_4"]["id"]]
next(t for t in tasks if t["id"] == task_tc3)["subjects"] = [groups["37_4"]["id"]]
next(t for t in tasks if t["id"] == task_tg)["subjects"] = ["4U_wt|pH6.5_A|dms|10-80C"]
next(t for t in tasks if t["id"] == task_tg2)["subjects"] = ["4U_wt|pH6.5_A|dms|10-37C"]
next(t for t in tasks if t["step"] == "mut_count" and t["state"] == "running")["subjects"] = list(groups["70_3"]["sample_ids"])
next(t for t in tasks if t["state"] == "failed")["subjects"] = [groups["80_3"]["id"]]
next(t for t in tasks if t["id"] == task_nmr)["subjects"] = [x["id"] for x in nmr_reactions]

# A top-up sequencing run: the treated reactions of 25_4 and 37_4 were
# sequenced again, so each has a second sequencing sample (no mut_count yet).
topup_run = {"id": gen_id("sequencing_run"), "name": "241002_M05164_0171_000000000-LTOPU",
             "date": "241002", "sequencer": "MiSeq", "run_manager": "ekc", "synthetic": True}
seq_runs.append(topup_run)
for label in ("25_4", "37_4"):
    for sid in groups[label]["sample_ids"]:
        s = sample_by_id[sid]
        if not s["treated"]:
            continue
        tag = "_S%d_" % (100 + int(s["name"][:3]))
        top = {**s, "id": gen_id("sample", 0.1), "sequencing_run": topup_run["id"], "reaction_of": sid,
               "r1": s["r1"].replace("_S%s_" % s["r1"].split("_S")[1].split("_")[0], tag),
               "r2": s["r2"].replace("_S%s_" % s["r2"].split("_S")[1].split("_")[0], tag), "synthetic": True}
        samples.append(top)

# S6: alignment metrics per mut count, from the counting tool's log. A count
# whose depth QC warned also merged and aligned poorly, so those cards warn.
for r in results:
    if r["step"] != "mut_count":
        continue
    rx = r["payload"]["reactivity"]
    low = r["qc"]["status"] != "completed"
    md = next((c["value"] for c in r["qc"]["checks"] if c["name"] == "median_depth" and c["level"] != "ok"),
              median(rx["depth"]))
    hh = h01(r["id"])
    pairs = round(md * (2.6 + hh * 0.7) + 40000)
    merged_pct = 81.4 if low else round(91 + h01(r["id"], "m") * 6, 1)
    aligned_pct = 76.2 if low else round(94 + h01(r["id"], "a") * 5, 1)
    multi = round(0.4 + h01(r["id"], "x") * 0.9, 1)
    merged = round(pairs * merged_pct / 100)
    aligned = round(merged * aligned_pct / 100)
    counted = round(aligned * (96.5 + h01(r["id"], "u") * 3) / 100)
    r["payload"]["metrics"] = {
        "read_pairs": pairs, "merged_pct": merged_pct, "merged_mean_len": 112 + int(h01(r["id"], "l") * 14),
        "too_short": round(2 + h01(r["id"], "s") * 4, 1), "not_merged": pairs - merged,
        "aligned_pct": aligned_pct, "aligned_once_pct": round(aligned_pct - multi, 1), "aligned_multi_pct": multi,
        "not_aligned_pct": round(100 - aligned_pct, 1), "counted_reads": counted,
        "median_depth": md, "median_mutation_rate": sig(median(rx["modrate"]), 4)}
    if low:
        r["qc"]["checks"] += [{"name": "merged_pct", "value": merged_pct, "warn": 85, "level": "warn"},
                              {"name": "aligned_pct", "value": aligned_pct, "warn": 85, "level": "warn"}]

# 45_3 left its fourth reaction out on purpose.
tc45 = tc_by_group["45_3"]
left_out = groups["45_3"]["sample_ids"][3]
tc45["uses"] = [u for u in tc45["uses"] if u["id"] != mc_latest[left_out]["id"]]
tc45["settings"]["exclude"] = [left_out]

# Unreviewed re-fits: 25_4, 37_4, 52_1 and 70_3 each have a newer version that
# nobody has accepted yet (52_1's has a QC warning and an odd k_deg).
task_refit = add_task("timecourse", "ekc", "local", "completed", "25_4, 37_4, 52_1, 70_3", 4)
next(t for t in tasks if t["id"] == task_refit).update(experiment=PROJECT, subjects=[groups[l]["id"] for l in ("25_4", "37_4", "52_1", "70_3")])
refits = {}
for i, label in enumerate(("25_4", "37_4", "52_1", "70_3")):
    prev = tc_by_group[label] if label != "37_4" else smf_tc
    mine = [x for x in results if x["step"] == "timecourse" and x["subject"]["id"] == groups[label]["id"] and x["owner"] == "ppl_ekc"]
    nr = add_result("timecourse", "reaction_group", groups[label]["id"], "ekc", max([x["version"] for x in mine] or [0]) + 1,
                    task_refit, {**prev["settings"], "rounds": ["free", "global", "constrained"]}, list(prev["uses"]),
                    tc_payload(groups[label], 0.12),
                    qc("completed_with_warnings", [{"name": "points_per_fit", "value": 5, "warn": 6, "level": "warn"}]) if label == "52_1"
                    else qc("completed", [{"name": "median_r2", "value": 0.95, "warn": 0.8, "level": "ok"}]))
    refits[label] = nr
    result_by_id[nr["id"]] = nr

# The fitted curve's other parameters, so the browser can draw the model
# without fitting anything: y = baseline + amp * (1 - exp(-kobs * t)).
mc_by_id = {r["id"]: r for r in results if r["step"] == "mut_count"}
for r in results:
    if r["step"] != "timecourse":
        continue
    used = [mc_by_id[u["id"]] for u in r["uses"] if u["id"] in mc_by_id]
    for site in r["payload"]["sites"]:
        pts = []
        for m in used:
            s = sample_by_id[m["subject"]["id"]]
            k = m["payload"]["reactivity"]["site"].index(site["site"])
            pts.append((s["reaction_time_s"], m["payload"]["reactivity"]["modrate"][k], s["treated"]))
        b0 = next((y for _, y, tr in pts if not tr), 0.0)
        xs = [(1 - math.exp(-site["kobs_per_s"] * t), y - b0) for t, y, tr in pts if tr]
        den = sum(x * x for x, _ in xs) or 1.0
        site["baseline"] = sig(b0)
        site["amp"] = sig(sum(x * y for x, y in xs) / den)

# S5: the global k_deg, checked against the NMR degradation reference (D5:
# same probe and buffer, reaction_type deg; here EKC.07.00.002).
deg_by_t: Dict[float, List[float]] = {}
for x, r in zip(nmr_reactions, nmr_results):
    if x["reaction_type"] == "deg":
        deg_by_t.setdefault(x["temperature_c"], []).append(r["payload"]["k_per_s"])
nmr_pts = [{"temperature_c": T, "k_per_s": sig(sum(ks) / len(ks)), "se": sig(sum(ks) / len(ks) * 0.04)}
           for T, ks in sorted(deg_by_t.items())]
_xs = [1 / (p["temperature_c"] + 273.15) for p in nmr_pts]
_ys = [math.log(p["k_per_s"]) for p in nmr_pts]
_mx, _my = sum(_xs) / len(_xs), sum(_ys) / len(_ys)
_b = sum((x - _mx) * (y - _my) for x, y in zip(_xs, _ys)) / sum((x - _mx) ** 2 for x in _xs)
nmr_fit = {"ea_kcal_per_mol": sig(-_b * R_KCAL, 4), "ln_a": sig(_my - _b * _mx, 6),
           "reference": {"experiment": NMR_PROJECT, "label": "DMS degradation, pH6.5_A, %d reactions" % sum(len(v) for v in deg_by_t.values())}}


def nmr_at(temp_c: float) -> float:
    return math.exp(nmr_fit["ln_a"] - nmr_fit["ea_kcal_per_mol"] / R_KCAL / (temp_c + 273.15))


KDEG_THRESHOLDS = {"ci_rel": 0.30, "coverage": 0.50, "chi2": 1.5, "nmr_ratio": (0.5, 2.0)}  # D4: prototype values
free_round: Dict[str, List[float]] = {}
for r in results:
    if r["step"] != "timecourse":
        continue
    T = r["payload"]["temperature_c"]
    odd = r is refits.get("52_1")
    f = 2.4 if odd else 0.82 + h01(r["id"], "f") * 0.36
    k = nmr_at(T) * f
    se = k * (0.05 + h01(r["id"], "se") * 0.09) * (3.2 if odd else 1)
    n = len(r["payload"]["sites"])
    used = min(n, 48 + int(h01(r["id"], "n") * 26))
    chi = round(0.92 + h01(r["id"], "c") * 0.45, 2)
    lo, hi = k - 1.96 * se, k + 1.96 * se
    ratio = k / nmr_at(T)
    flags = []
    if (hi - lo) / 2 / k > KDEG_THRESHOLDS["ci_rel"]:
        flags.append("wide CI")
    if used / n < KDEG_THRESHOLDS["coverage"]:
        flags.append("few sites")
    if chi > KDEG_THRESHOLDS["chi2"]:
        flags.append("high χ²")
    if not KDEG_THRESHOLDS["nmr_ratio"][0] <= ratio <= KDEG_THRESHOLDS["nmr_ratio"][1]:
        flags.append("%.1f× NMR" % ratio)
    r["payload"]["kdeg"] = {"value_per_s": sig(k), "se_per_s": sig(se), "half_life_s": sig(math.log(2) / k),
                            "ci95": [sig(max(lo, 0.0)), sig(hi)], "n_sites": used, "n_sites_total": n,
                            "chi2_red": chi, "nmr_per_s": sig(nmr_at(T)), "nmr_ratio": sig(ratio, 3), "flags": flags}
    r["payload"]["best_round"] = "constrained"
    free_round[r["id"]] = [sig(10 ** (math.log10(k) + (h01(i, r["id"]) + h01(i + 9, r["id"]) + h01(i + 17, 3) - 1.5) * 0.5))
                           for i in range(used)]

# S4: residuals, observed minus fit in SDs, time point × site. Some groups have
# one bad time point (026 in 25_4); a few single points spike.
RESID_SD = 2.8  # D4: the prototype's per-point threshold; a whole time point at a mean |z| above 1.6
residuals: Dict[str, Any] = {}
for r in results:
    if r["step"] != "timecourse":
        continue
    g = next(x for x in group_list if x["id"] == r["subject"]["id"])
    rows = [sample_by_id[sid] for sid in g["sample_ids"] if sample_by_id[sid]["treated"]]
    sites = [s["site"] for s in r["payload"]["sites"]]
    gh = int(h01(g["label"]) * 1e6)
    bad = 1 if g["label"] == "25_4" else (1 + (gh >> 3) % max(1, len(rows) - 1) if gh % 3 == 0 else -1)
    used_ids = {u["id"] for u in r["uses"]}
    excluded = set(r["settings"].get("exclude", []))
    counted_in = {m["subject"]["id"] for m in results if m["step"] == "mut_count" and m["id"] in used_ids}
    out = {s["id"] for s in rows if s["id"] in excluded or s["id"] not in counted_in}
    cells = []
    for i, s in enumerate(rows):
        line = []
        for site in sites:
            v = (h01(site, i, gh) + h01(site + 7, i + 3) + h01(site + 13, i + 5) - 1.5) * 2
            if i == bad:
                v += 2.3 * (1 if h01(site, 99) > 0.2 else -0.3)
            if h01(site * 3 + gh % 11, i * 5 + 1, r["id"][:8]) > 0.99:
                v = (1 if v >= 0 else -1) * 3.3
            line.append(None if s["id"] in out else round(v, 2))
        cells.append(line)
    suggested = []
    for i, s in enumerate(rows):
        if s["id"] in out:
            continue
        if sum(abs(v) for v in cells[i]) / len(sites) > 1.6:
            suggested.append({"sample_id": s["id"], "site": None, "valtype": "modrate"})
    whole = {x["sample_id"] for x in suggested}
    for i, s in enumerate(rows):
        if s["id"] in out or s["id"] in whole:
            continue
        for j, site in enumerate(sites):
            if abs(cells[i][j]) > RESID_SD:
                suggested.append({"sample_id": s["id"], "site": site, "valtype": "modrate"})
    residuals[r["id"]] = {"result_id": r["id"], "times": [s["reaction_time_s"] for s in rows], "sites": sites,
                          "samples": [s["id"] for s in rows], "cells": cells, "left_out": sorted(out),
                          "excluded_points": r["settings"].get("outliers", []), "threshold_sd": RESID_SD,
                          "suggested": suggested}

kdeg_context = {
    "groups": [], "nmr": nmr_pts, "nmr_fit": nmr_fit, "free_round_kdeg": free_round,
    "thresholds": {"ci_rel": 0.30, "coverage": 0.50, "chi2_red": 1.5, "nmr_ratio": [0.5, 2.0]},
}

# NMR traces, so the reaction page draws measured points, not invented ones.
for x, r in zip(nmr_reactions, nmr_results):
    k = r["payload"]["k_per_s"]
    t_max = 5 / k
    ts = [t_max * (i + 0.5) / 14 for i in range(14)]
    r["payload"]["trace"] = {"t_s": [sig(t) for t in ts],
                             "fraction": [sig(math.exp(-k * t) + math.sin(i * 7.3) * 0.02, 3) for i, t in enumerate(ts)]}

# S8: history events, everyone's, newest last here (the API sorts).
events: List[Dict[str, Any]] = []


def add_event(at: str, owner: str, kind: str, subject_kind: str, subject_id: str, result_id: str = None,
              detail: Dict[str, Any] = None, experiment: str = PROJECT) -> None:
    events.append({"id": "evt_%04d" % (len(events) + 1), "experiment": experiment, "owner": owner, "at": at, "kind": kind,
                   "subject_kind": subject_kind, "subject_id": subject_id, "result_id": result_id, "detail": detail or {}})


for t in tasks:
    add_event(t["created_at"], t["owner"], "run", "task", t["id"], None,
              {"step": t["step"], "state": t["state"], "scope": t["scope"], "message": t["message"]}, t["experiment"])
for r in results + nmr_results:
    if r.get("pick") == "picked":
        add_event(r["created_at"][:-1].rsplit(":", 1)[0] + ":59Z", r["owner"], "accept", r["subject"]["kind"], r["subject"]["id"],
                  r["id"], {"step": r["step"], "version": r["version"]}, NMR_PROJECT if r["step"] == "nmr_kinetic_fit" else PROJECT)
add_event("2024-11-30T21:55:10Z", "ppl_ekc", "stage_drop", "sample", groups["25_4"]["sample_ids"][0], None,
          {"group_id": groups["25_4"]["id"], "kind": "sample", "reason": "Odd sample"})
add_event("2024-11-30T21:56:02Z", "ppl_ekc", "refit", "reaction_group", groups["25_4"]["id"], tc_by_group["25_4"]["id"],
          {"dropped": "1 time point (049)"})

# S10: the create draft the wizard opens on (§4 draft endpoints). The listing
# is the FASTQ folder; patterns, fills, ladders and groups are what the
# terminal wizard would propose.
TOKEN_HELP = [
    ["id", "Leading sample or tube number. Read for context, not written to the sheet."],
    ["doneby", "Experimenter initials → done_by"], ["construct", "Construct name, looked up in the experiment"],
    ["construct_family", "Construct family, for names that split family and variant"],
    ["construct_name", "Construct variant, for names that split family and variant"],
    ["temp", "Reaction temperature; a trailing c is dropped (25c → 25)"], ["replicate", "Replicate label (a, b, 1, 2…)"],
    ["tp_num", "Time-point index within a group (1, 2, 3…). Not seconds: the seconds come from the group's time ladder."],
    ["reaction_time", "Reaction time in seconds"], ["time_min", "Reaction time in minutes, converted to seconds"],
    ["time_hr", "Reaction time in hours, converted to seconds"],
    ["treated", "p / plus / t = treated (1) · m / minus / u = untreated (0)"],
    ["buffer", "Buffer name, looked up in the experiment"], ["probe", "Probe reagent (dms, …)"],
    ["probe_conc", "Probe concentration"], ["rt", "RT protocol"]]
TOKEN_COLOR = {"id": "#8f8f8f", "construct_family": "#00b894", "construct_name": "#00b894", "temp": "#f47230",
               "replicate": "#257de0", "tp_num": "#9b59b6", "treated": "#c0392b"}


def ladder_of(g: Dict[str, Any]) -> List[float]:
    return sorted({sample_by_id[i]["reaction_time_s"] for i in g["sample_ids"] if sample_by_id[i]["treated"]})


draft = {
    "revision": 1, "owner": "ppl_ekc", "saved_at": "2024-11-30T22:28:00Z",
    "source": {"kind": "local", "dirs": {"local": "~/LucksLab Dropbox/EKC/seq/240405_M05164_0164",
                                         "quest": "/projects/b1044/Sequencing/240405_M05164_0164"}},
    "listing": [{"name": s["name"], "r1": s["r1"], "r2": s["r2"]} for s in samples if "reaction_of" not in s],
    "patterns": ["{id}-{construct_family}-{construct_name}-{temp}c-{replicate}-{tp_num}-{treated}"],
    "pattern_library": [
        {"pattern": "{id}-{construct_family}-{construct_name}-{temp}c-endpt-{treated}", "note": "endpoint names"},
        {"pattern": "{id}_{construct_family}_{construct_name}_{temp}c_{replicate}_{tp_num}_{treated}", "note": "underscore names"},
        {"pattern": "{id}_{construct_family}_{construct_name}{temp}c_{replicate}_{tp_num}_{treated}", "note": "no gap before the temperature"}],
    "tokens": [{"name": n, "help": h, "color": TOKEN_COLOR.get(n)} for n, h in TOKEN_HELP],
    "fills": [{"column": "probe", "suggested": "dms"}, {"column": "probe_concentration", "suggested": "15.9 mM"},
              {"column": "buffer", "suggested": "Schwalbe BisTris"}, {"column": "RT", "suggested": "MRT"},
              {"column": "done_by", "suggested": "ekc"}, {"column": "sequencing_run", "suggested": "240405_M05164_0164"}],
    "known_constructs": ["fourU_WT"], "construct_display": construct["disp_name"],
    "ladders": [{"name": "DMS long (10–20 °C)", "times_s": ladder_of(group_by_label["10_1"])},
                {"name": "DMS mid (25–45 °C)", "times_s": ladder_of(group_by_label["25_4"])},
                {"name": "DMS short (52–80 °C)", "times_s": ladder_of(group_by_label["80_3"])}],
    "groups": [{"label": g["label"], "varies": g["varies"], "temperature_c": g["fixed"].get("temperature_c"),
                "sample_names": [sample_by_id[i]["name"] for i in g["sample_ids"]],
                "n_time_points": sum(1 for i in g["sample_ids"] if sample_by_id[i]["treated"]),
                "suggested_ladder": None if g["varies"] != "time" else (0 if g["fixed"]["temperature_c"] < 25 else 1 if g["fixed"]["temperature_c"] < 50 else 2)}
               for g in group_list],
}

# The run dialog's generated form: each step's settings as JSON Schema, with
# defaults and where each default comes from (§4 GET /specs/{step}).


def spec(step: str, title: str, fields: List[List[Any]]) -> Dict[str, Any]:
    return {"step": step, "title": title, "type": "object", "properties": {
        k: {"type": "string", "default": d, "description": hlp, "x-unit": u, "x-source": src} for k, d, u, hlp, src in fields}}


specs = {
    "mut_count": spec("mut_count", "Mutation count", [["plugin", "shapemapper", "", "Counting tool.", "built-in"], ["dms_mode", "true", "", "Count DMS-specific mutations.", "lab"], ["min_depth", "5000", "reads", "Sites below this depth are masked.", "lab"], ["n_proc", "8", "cores", "Cores per job.", "experiment"]]),
    "timecourse": spec("timecourse", "Group fit", [["engine", "python_baseline", "", "Fitting engine.", "built-in"], ["rounds", "free, global, constrained", "", "Fit rounds, in order.", "built-in"], ["min_points", "6", "points", "Fewer points gives a QC warning.", "experiment"], ["kdeg_s", "", "1/s", "Probe degradation rate; blank = from NMR.", "built-in"]]),
    "tempgrad": spec("tempgrad", "Series fit", [["mode", "two_state_melt", "", "two_state_melt or arrhenius.", "built-in"], ["model", "free_kadd", "", "How k_add is treated across T.", "built-in"], ["t_min_c", "10", "°C", "Lowest temperature.", "built-in"], ["t_max_c", "80", "°C", "Highest temperature.", "built-in"]]),
    "nmr_kinetic_fit": spec("nmr_kinetic_fit", "Reaction fit", [["model", "exponential", "", "Decay model.", "built-in"], ["baseline", "arpls", "", "Baseline correction.", "built-in"]]),
}

# Settings, with the level each value comes from (Settings screen, v1 design).
settings_rows = [
    {"section": "You", "rows": [["user.name", "E. K. C.", "you", ""], ["user.netid", "ekc", "you", ""], ["ui.theme", "light", "you", ""]]},
    {"section": "Lab", "rows": [["lab.path", "~/LucksLab Dropbox/nerd-lab", "you", ""], ["qc.mut_count.median_depth.warn", "5000", "lab", ""], ["qc.timecourse.median_r2.warn", "0.8", "lab", ""]]},
    {"section": "Experiment defaults", "rows": [["mut_count.min_depth", "5000", "lab", "built-in 1000"], ["mut_count.n_proc", "16", "experiment", "lab 8"], ["timecourse.min_points", "6", "experiment", "built-in 4"], ["timecourse.engine", "python_baseline", "built-in", ""]]},
    {"section": "Quest (executor)", "rows": [["executor.quest.ssh_alias", "quest", "you", ""], ["executor.quest.account", "p31234", "lab", ""], ["executor.quest.partition", "short", "you", "lab normal"], ["executor.quest.scratch", "/scratch/ekc/nerd", "you", ""]]},
]
settings_doc = {"sections": [{"section": s["section"], "rows": [{"key": k, "value": v, "source": src, "overrides": o}
                                                                   for k, v, src, o in s["rows"]]} for s in settings_rows]}

# Results accepted in other people's experiments (Interpret's sidebar, Lab).
external_accepted = [
    {"id": "res_ext_smf_tg1", "experiment": "SMF.03.002", "step": "tempgrad", "owner": "ppl_smf", "version": 2,
     "subject_label": "ZTP_wt · pH7.5_B · DMS · 10–60 °C", "construct": "ZTP_wt", "buffer": "pH7.5_B", "additive": "ZTP 1 mM",
     "probe": "DMS", "temperatures": "10–60", "accepted_at": "2024-11-21T15:00:00Z"},
    {"id": "res_ext_jdl_nmr", "experiment": "JDL.01.004", "step": "nmr_kinetic_fit", "owner": "ppl_jdl", "version": 1,
     "subject_label": "DMS degradation, 25 °C", "construct": "–", "buffer": "pH6.5_A", "additive": "–", "probe": "DMS",
     "temperatures": "25", "accepted_at": "2024-11-18T11:00:00Z"},
]

# ---------------------------------------------------------------- experiments (Home)

experiments = [
    {"id": "EKC.07.00.001", "name": "EKC.07.00.001", "title": "fourU thermometer, DMS temperature series", "kind": "probing",
     "owner": "ppl_ekc", "path": "~/LucksLab Dropbox/EKC/EKC.07.00.001", "last_activity": tasks[-1]["created_at"],
     "counts": {"samples": len(samples), "reaction_groups": len(group_list), "results": len(results)},
     "running_tasks": 1, "picked_not_saved": 9, "this_fixture": True},
    {"id": NMR_PROJECT, "name": NMR_PROJECT, "title": "fourU · DMS NMR kinetics: degradation and adduction", "kind": "nmr",
     "owner": "ppl_ekc", "path": "~/LucksLab Dropbox/EKC/EKC.07.00.002", "last_activity": "2024-11-30T21:10:00Z",
     "counts": {"samples": 0, "nmr_reactions": len(nmr_reactions), "results": len(nmr_results)},
     "running_tasks": 0, "picked_not_saved": 0, "this_fixture": True},
    {"id": "SMF.03.002", "name": "SMF.03.002", "title": "ZTP riboswitch titration", "kind": "probing", "owner": "ppl_smf",
     "path": "~/LucksLab Dropbox/SMF/SMF.03.002", "last_activity": "2024-11-28T16:02:00Z",
     "counts": {"samples": 212, "reaction_groups": 24, "results": 260}, "running_tasks": 0, "picked_not_saved": 0},
    {"id": "JDL.01.004", "name": "JDL.01.004", "title": "NMR NTP adduction kinetics", "kind": "nmr", "owner": "ppl_jdl",
     "path": "~/LucksLab Dropbox/JDL/JDL.01.004", "last_activity": "2024-11-20T10:44:00Z",
     "counts": {"samples": 0, "nmr_reactions": 19, "results": 19}, "running_tasks": 0, "picked_not_saved": 3},
]


def write(name: str, data: Dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps({"_note": NOTE, **data}, indent=None if name in ("results.json", "review.json") else 1, separators=(",", ":")) + "\n")


write("lab.json", {"lab": {"name": "LucksLab", "path": "~/LucksLab Dropbox/nerd-lab"},
                   "registry": {"constructs": [construct], "buffers": [buffer], "additives": additives,
                                "probes": probes, "people": people}})
write("experiments.json", {"experiments": experiments})
write("inputs.json", {"experiment": "EKC.07.00.001", "owner": "ppl_ekc", "sequencing_runs": seq_runs,
                      "reaction_groups": group_list, "samples": samples})
write("results.json", {"experiment": "EKC.07.00.001", "results": results})
write("nmr.json", {"experiment": NMR_PROJECT, "nmr_reactions": nmr_reactions, "results": nmr_results})
write("tasks.json", {"experiment": "EKC.07.00.001", "tasks": tasks})
# wave 4.6: what the v7 prototype invented (ui-handoff-v7.md §4)
write("review.json", {"residuals": residuals, "kdeg_context": kdeg_context})
write("events.json", {"events": events})
write("draft.json", {"experiment": PROJECT, "draft": draft})
write("ui.json", {"me": "ppl_ekc", "specs": specs, "settings": settings_doc, "external_accepted": external_accepted})
print("wrote %s: %d samples, %d groups, %d results, %d NMR reactions, %d tasks"
      % (OUT.relative_to(ROOT), len(samples), len(group_list), len(results), len(nmr_reactions), len(tasks)))
