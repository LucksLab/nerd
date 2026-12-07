"""FASTQ sources: local folders and FASTQs on a remote HPC, read in place through its SSH alias."""

import sqlite3

import pytest

from nerd import ids
from nerd.fastq_sources import (
    FastqSourceError, list_remote_directory, normalize_source, profile_for_source,
    remote_profiles,
)
from tests.helpers_workflows import demo_project, group_samples, inputs_store, mut_count_config, run
from tests.inputs_helpers import RUN, run as import_rows, standard_lab, time_course


EXECUTORS = {
    "quest": {
        "type": "ssh_slurm", "host": "quest",
        "remote_base_dir": "/scratch/user/nerd-runs",
    },
    "local": {"type": "local"},
}


def test_source_normalization_and_remote_profile_choices():
    assert normalize_source(None) == "local"
    assert normalize_source("remote_HPC:quest") == "remote_hpc:quest"
    assert remote_profiles(EXECUTORS) == [{
        "value": "remote_hpc:quest", "label": "Remote HPC — quest (SSH: quest)",
        "alias": "quest", "host": "quest",
    }]
    assert profile_for_source("remote_hpc:quest", EXECUTORS).name == "quest"
    with pytest.raises(FastqSourceError, match="not configured"):
        profile_for_source("remote_hpc:other", EXECUTORS)


def test_remote_profile_uses_per_computer_ssh_alias(monkeypatch):
    monkeypatch.setenv("NERD_SSH_HOST_QUEST", "quest-login")

    profile = profile_for_source("remote_hpc:quest", EXECUTORS)

    assert profile.name == "quest"
    assert profile.options["host"] == "quest-login"
    assert remote_profiles(EXECUTORS)[0] == {
        "value": "remote_hpc:quest",
        "label": "Remote HPC — quest (SSH: quest-login)",
        "alias": "quest",
        "host": "quest-login",
    }


def test_remote_listing_uses_selected_profile(monkeypatch):
    observed = {}

    def fake_run(profile, command, timeout=30):
        observed["profile"] = profile.name
        observed["command"] = list(command)
        return type("Result", (), {
            "returncode": 0,
            "stdout": "/projects/run/b_R2.fastq.gz\n/projects/run/a_R1.fastq.gz\n",
            "stderr": "",
        })()

    monkeypatch.setattr("nerd.fastq_sources._remote_run", fake_run)
    names = list_remote_directory("/projects/run", profile_for_source("remote_hpc:quest", EXECUTORS))

    assert names == ["a_R1.fastq.gz", "b_R2.fastq.gz"]
    assert observed == {
        "profile": "quest",
        "command": ["find", "/projects/run", "-maxdepth", "1", "-type", "f", "-print"],
    }


def test_create_checks_remote_reads_through_declared_alias(tmp_path, monkeypatch):
    listings = []
    listed = {"names": None}

    def fake_run(profile, command, timeout=30):
        listings.append((profile.name, profile.options["host"], list(command)))
        stdout = "".join("/projects/run/%s\n" % name for name in listed["names"])
        return type("Result", (), {"returncode": 0, "stdout": stdout, "stderr": ""})()

    monkeypatch.setattr("nerd.fastq_sources._remote_run", fake_run)
    rows = time_course(tmp_path, fq_source="remote_hpc:quest", fq_dir="/projects/run")
    names = sorted(name for row in rows for name in (row["r1_file"], row["r2_file"]))
    listed["names"] = names
    inputs = {"sequencing_runs": [RUN], "samples": rows}
    lab = standard_lab(tmp_path)

    report = import_rows(tmp_path / "inputs.sqlite", inputs, lab=lab, executors=EXECUTORS, dry_run=True)

    assert report.ok, [issue.line() for issue in report.issues]
    # One listing for the folder, through the alias the source names.
    assert listings == [("quest", "quest", ["find", "/projects/run", "-maxdepth", "1", "-type", "f", "-print"])]

    listed["names"] = names[1:]
    report = import_rows(tmp_path / "inputs.sqlite", inputs, lab=lab, executors=EXECUTORS, dry_run=True)
    (missing,) = report.errors
    assert missing.code == "missing_file" and "/projects/run/%s" % names[0] in missing.message
    assert "via quest" in missing.message


# ---------------------------------------------------------------------------
# mut_count reads remote FASTQs in place
# ---------------------------------------------------------------------------

def _remote_group(root, tmp_path, *, cluster_dir="/projects/run"):
    """Move the FASTQs of group 70_3 to the cluster; a config that runs there."""
    conn = sqlite3.connect(inputs_store(root))
    conn.execute("UPDATE samples SET fq_source = 'remote_hpc:quest', fq_dir = ? WHERE id IN "
                 "(SELECT m.sample_id FROM reaction_group_members m JOIN reaction_groups g ON g.id = m.group_id "
                 "WHERE g.label = '70_3')", (cluster_dir,))
    conn.commit()
    conn.close()
    cfg = mut_count_config(["70_3"])
    cfg["run"]["executor"] = "quest"
    cfg["executors"] = {"quest": {"type": "ssh_slurm", "host": "fakehpc", "remote_base_dir": str(tmp_path / "r")}}
    return cfg


def test_a_group_uses_its_own_samples_when_a_name_exists_in_another_run(tmp_path, monkeypatch):
    root = demo_project(tmp_path, monkeypatch)
    name = group_samples(root, "70_3")[0]
    cfg = _remote_group(root, tmp_path)
    # The same sample name in a second sequencing run, with FASTQs elsewhere.
    conn = sqlite3.connect(inputs_store(root))
    other_run, other_sample = ids.new_id("sequencing_run"), ids.new_id("sample")
    conn.execute("INSERT INTO sequencing_runs (id, run_name, date, sequencer, run_manager) "
                 "VALUES (?, 'other-run', '20260102', 'miseq', 'user')", (other_run,))
    conn.execute("INSERT INTO samples (id, sample_name, sequencing_run_id, fq_source, fq_dir, r1_file, r2_file, "
                 "construct_id, buffer_id, probe_id, temperature_c, probe_concentration_m, reaction_time_s, treated, "
                 "replicate, rt_protocol, done_by) SELECT ?, sample_name, ?, fq_source, "
                 "'/projects/wrong', 'wrong_R1.fastq.gz', 'wrong_R2.fastq.gz', construct_id, buffer_id, probe_id, "
                 "temperature_c, probe_concentration_m, reaction_time_s, treated, replicate, rt_protocol, done_by "
                 "FROM samples WHERE sample_name = ?", (other_sample, other_run, name))
    conn.commit()
    conn.close()

    plan = run(root, "mut_count", cfg, dry_run=True).plan

    assert len(plan["units"]) == 7 and other_sample not in {u["subject_id"] for u in plan["units"]}
    commands = "\n".join(plan["commands"])
    assert "/projects/run/" in commands and "/projects/wrong/" not in commands
    assert plan["stage_in"] == []  # remote FASTQs are read where they are, never staged


@pytest.mark.parametrize("mode", ["R1", "R2"])
def test_a_remote_sample_reads_only_the_selected_mate(tmp_path, monkeypatch, mode):
    root = demo_project(tmp_path, monkeypatch)
    cfg = _remote_group(root, tmp_path)
    cfg["mut_count"]["params"] = dict(cfg["mut_count"]["params"], unpaired_mode=mode)
    plan = run(root, "mut_count", cfg, dry_run=True).plan
    other = "R2" if mode == "R1" else "R1"
    commands = "\n".join(plan["commands"])
    unit = plan["units"][0]["detail"]
    selected = unit["r1"] if mode == "R1" else unit["r2"]
    skipped = unit["r2"] if mode == "R1" else unit["r1"]
    assert "--U /projects/run/%s" % selected in commands, other
    assert skipped not in commands
