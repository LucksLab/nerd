"""Local paths are stored relative to the project root, so a synced project works on every computer."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from nerd.inputs import PROJECT_PREFIX, read_create_config, resolve_input_path
from nerd.inputs import paths
from tests.inputs_helpers import fastq_dir, issue, query, run, standard_lab

YAML = """\
create:
  sequencing_runs:
    - {run_name: run1, date: '240101', sequencer: MiSeq, run_manager: ekc}
  samples:
%(samples)s
nmr_create:
  reactions:
    - reaction_type: deg
      temperature: 25.0
      replicate: 1
      num_scans: 64
      time_per_read: 5.0
      total_kinetic_reads: 96
      total_kinetic_time: 28800.0
      probe: dms
      probe_conc: 0.01585
      probe_solvent: etoh
      substrate: none
      substrate_conc: 0.0
      buffer: pH7
      nmr_machine: A600
      kinetic_data_dir: ../nmr/rep1
      trace_files:
        decay_trace: ../nmr/rep1.csv
"""
SAMPLE = """\
    - {sample_name: %(name)s, sequencing_run: run1, fq_dir: ../../data/fastq, r1_file: %(name)s_R1.fastq.gz,
       r2_file: %(name)s_R2.fastq.gz, construct: wt, buffer: pH7, probe: %(probe)s, temperature_c: 37,
       probe_concentration_m: %(conc)s, reaction_time_s: %(time)s, treated: %(treated)s, replicate: 1,
       rt_protocol: MRT, done_by: ekc, reaction_group: g1}"""


def _synced_folder(top: Path) -> Path:
    """<top>/proj (the project, with a create YAML and NMR data) beside <top>/data/fastq."""
    project = top / "proj"
    names = ["s1", "s2", "c1"]
    fastq_dir(top / "data", names)
    (project / "nmr" / "rep1").mkdir(parents=True)
    (project / "nmr" / "rep1.csv").write_text("time,peak\n0,1.0\n")
    rows = [SAMPLE % dict(name="s1", probe="dms", conc=0.0158, time=30, treated=1),
            SAMPLE % dict(name="s2", probe="dms", conc=0.0158, time=60, treated=1),
            SAMPLE % dict(name="c1", probe="etoh", conc=0, time=60, treated=0)]
    (project / "configs").mkdir()
    (project / "configs" / "create.yaml").write_text(YAML % {"samples": "\n".join(rows)})
    return project


def _stored_paths(store: Path):
    return ([r["fq_dir"] for r in query(store, "SELECT DISTINCT fq_dir FROM samples")]
            + [r["kinetic_data_dir"] for r in query(store, "SELECT kinetic_data_dir FROM nmr_reactions")]
            + [r["path"] for r in query(store, "SELECT path FROM nmr_trace_files")])


def test_a_moved_project_resolves_its_inputs_where_it_now_is(tmp_path):
    lab = standard_lab(tmp_path)
    owner_copy = _synced_folder(tmp_path / "ekc" / "Dropbox")
    store = owner_copy / ".nerd" / "inputs.sqlite"
    report = run(store, read_create_config(owner_copy / "configs" / "create.yaml"), lab=lab)
    assert report.ok and report.written and not report.warnings, [i.line() for i in report.issues]
    assert _stored_paths(store) == ["experiment:../data/fastq", "experiment:nmr/rep1", "experiment:nmr/rep1.csv"]

    # A labmate's computer sees the synced folder elsewhere, at another depth.
    labmate = tmp_path / "smf" / "Library" / "CloudStorage" / "Dropbox"
    shutil.copytree(tmp_path / "ekc" / "Dropbox", labmate)
    moved_store = labmate / "proj" / ".nerd" / "inputs.sqlite"
    for stored in _stored_paths(moved_store):
        resolved = resolve_input_path(labmate / "proj", stored)
        assert resolved.exists() and labmate in resolved.parents, resolved
    assert resolve_input_path(labmate / "proj", "experiment:../data/fastq") == (labmate / "data" / "fastq").resolve()

    # The same config read from the moved copy is the same import: nothing changes.
    again = run(moved_store, read_create_config(labmate / "proj" / "configs" / "create.yaml"), lab=lab)
    assert again.ok and not again.written, [i.line() for i in again.issues]
    assert again.counts["samples"] == {"unchanged": 3} and again.counts["nmr_reactions"] == {"unchanged": 1}


def test_the_steps_find_the_inputs_of_a_moved_project(tmp_path):
    from nerd.steps import mut_count, nmr_kinetic_fit
    from nerd.steps.stores import Workspace

    lab = standard_lab(tmp_path)
    owner_copy = _synced_folder(tmp_path / "ekc" / "Dropbox")
    assert run(owner_copy / ".nerd" / "inputs.sqlite", read_create_config(owner_copy / "configs" / "create.yaml"),
               lab=lab).written
    labmate = tmp_path / "smf" / "Dropbox"
    shutil.copytree(tmp_path / "ekc" / "Dropbox", labmate)

    with Workspace(labmate / "proj", "smf") as ws:
        units = mut_count.select_mut_count(ws, reaction_groups=["g1"])
        assert len(units) == 3
        for unit in units:
            r1, r2 = mut_count.fastq_paths(unit)
            assert r1.is_file() and r2.is_file() and labmate in r1.parents
        (fit,) = nmr_kinetic_fit.select_nmr_kinetic_fit(ws, fit_type="degradation")
        trace = fit.data.traces["decay_trace"]
        assert trace.is_file() and labmate in trace.parents


def test_data_on_another_volume_is_stored_absolute_with_a_warning(tmp_path, monkeypatch):
    real_volume = paths._volume
    monkeypatch.setattr(paths, "_volume",
                        lambda path: 99 if "external" in str(path) else real_volume(path))
    folder = fastq_dir(tmp_path / "external", ["s1"])
    lab = standard_lab(tmp_path)
    store = tmp_path / "proj" / ".nerd" / "inputs.sqlite"
    rows = [{"sample_name": "s1", "sequencing_run": "run1", "fq_dir": str(folder), "r1_file": "s1_R1.fastq.gz",
             "r2_file": "s1_R2.fastq.gz", "construct": "wt", "buffer": "pH7", "probe": "dms",
             "temperature_c": 37, "probe_concentration_m": 0.01, "reaction_time_s": 30, "treated": 1,
             "replicate": 1, "rt_protocol": "MRT", "done_by": "ekc"}]
    report = run(store, {"sequencing_runs": [{"run_name": "run1", "date": "240101", "sequencer": "MiSeq",
                                              "run_manager": "ekc"}], "samples": rows}, lab=lab)
    assert report.ok and report.written
    warning = issue(report, "path_not_portable")
    assert warning.severity == "warning" and warning.rows == [1] and warning.field == "fq_dir"
    assert str(folder.resolve()) in warning.message
    (stored,) = [r["fq_dir"] for r in query(store, "SELECT fq_dir FROM samples")]
    assert stored == str(folder.resolve())
    assert resolve_input_path(tmp_path / "anywhere", stored) == folder.resolve()


def test_to_stored_climbs_out_of_the_project_and_writes_forward_slashes(tmp_path):
    root = tmp_path / "a" / "proj"
    root.mkdir(parents=True)
    assert paths.to_stored(tmp_path / "a" / "data" / "x", root) == PROJECT_PREFIX + "../data/x"
    assert paths.to_stored(root, root) == PROJECT_PREFIX + "."
    assert resolve_input_path(root, PROJECT_PREFIX + ".") == root.resolve()


def test_a_path_relpath_cannot_reach_is_not_portable(tmp_path, monkeypatch):
    def other_drive(path, start=None):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(paths.os.path, "relpath", other_drive)
    assert paths.to_stored(tmp_path / "x", tmp_path) is None


def test_resolve_input_path_refuses_what_the_store_did_not_write(tmp_path):
    with pytest.raises(ValueError, match="not a path the inputs store wrote"):
        resolve_input_path(tmp_path, "data/fastq")
    with pytest.raises(ValueError, match="not an absolute path"):
        paths.to_stored("data/fastq", tmp_path)
