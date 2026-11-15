"""Shared seed data for the best-fit, view and query tests."""

from __future__ import annotations

import math

from nerd.db import api as db_api

FREE = "round1_free"
GLOBAL = "round2_global"
PROFILED = "round2_global_profiled"
CONSTRAINED = "round3_constrained"


def fresh(tmp_path, name="nerd.sqlite"):
    conn = db_api.connect(tmp_path / name)
    db_api.init_schema(conn)
    seed_metadata(conn)
    return conn


def seed_metadata(conn):
    with conn:
        conn.execute(
            "INSERT INTO meta_buffers (id, name, pH, composition, disp_name) "
            "VALUES (1, 'tris', 8.0, '50 mM Tris', 'Tris pH 8')"
        )
        conn.execute(
            "INSERT INTO meta_constructs (id, family, name, version, sequence, disp_name) "
            "VALUES (1, 'switch', 'WT', 'v1', 'AU', 'WT construct')"
        )
        conn.execute(
            "INSERT INTO meta_nucleotides (id, construct_id, site, base, base_region) "
            "VALUES (1, 1, 10, 'A', '1'), (2, 1, 11, 'U', '1')"
        )
        conn.execute(
            "INSERT INTO sequencing_runs (id, run_name, date, sequencer, run_manager) "
            "VALUES (1, 'run1', '2026-01-01', 'NovaSeq', 'person')"
        )
        conn.execute(
            "INSERT INTO sequencing_samples (id, seqrun_id, sample_name, fq_dir, r1_file, r2_file) "
            "VALUES (1, 1, 'sample-a', '.', 'r1.fastq', 'r2.fastq'), "
            "(2, 1, 'sample-b', '.', 'r1b.fastq', 'r2b.fastq')"
        )
        conn.execute("INSERT INTO probe_reaction_groups (rg_id, rg_label) VALUES (7, 'rg-seven')")
        conn.execute(
            "INSERT INTO probe_reactions "
            "(id, rg_id, s_id, construct_id, buffer_id, temperature, replicate, "
            "reaction_time, probe_concentration, probe, rt_protocol, done_by, treated) "
            "VALUES (1, 7, 1, 1, 1, 37.0, 2, 0.0, 0.1, 'DMS', 'rt', 'person', 0), "
            "(2, 7, 2, 1, 1, 37.0, 2, 30.0, 0.1, 'DMS', 'rt', 'person', 1)"
        )


def task(conn, name="probe_timecourse"):
    return db_api.begin_task(conn, name, "rg", 7, "local", "/tmp/out", "test", None)


def fit(conn, task_id, fit_kind, nt_id, values, *, valtype="modrate", text=None, rg_id=7):
    run_id = db_api.begin_probe_tc_fit_run(
        conn, fit_kind=fit_kind, task_id=task_id, rg_id=rg_id, nt_id=nt_id,
        valtype=valtype, model="python_baseline",
    )
    entries = [{"param_name": key, "param_numeric": value} for key, value in values.items()]
    entries += [{"param_name": key, "param_text": value} for key, value in (text or {}).items()]
    db_api.record_probe_tc_fit_params(conn, fit_run_id=run_id, entries=entries)
    return run_id


def rates(kobs, kdeg, *, r2=0.95, fmod0=0.01, kobs_err=None):
    """Current-engine (kappa = kobs / kdeg) parameters for one site."""
    kappa = kobs / kdeg
    values = {
        "kobs": kobs, "log_kobs": math.log(kobs),
        "kdeg": kdeg, "log_kdeg": math.log(kdeg),
        "kappa": kappa, "log_kappa": math.log(kappa),
        "log_fmod0": math.log(fmod0), "diag:r2": r2,
    }
    if kobs_err is not None:
        values["log_kobs_err"] = kobs_err
    return values


def best_ids(conn):
    return sorted(
        row[0] for row in conn.execute("SELECT id FROM probe_tc_fit_runs WHERE is_best = 1")
    )
