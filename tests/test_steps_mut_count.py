"""The mut_count step: ShapeMapper profiles imported as one result per sample."""

import csv
import shlex
import subprocess
import sys

import pytest

from nerd.errors import ConfigError, SelectionError
from nerd.steps import mut_count as mc
from nerd.store import results as R

from tests.steps_helpers import STUB, Project, write_profile

FIXTURE = (STUB.parents[2] / "tests" / "data" / "samples" / "fourU_WT_65c_rep1_tp1__subsample-n10000-s42"
           / ("fourU_WT_65c_rep1_tp1__subsample-n10000-s42_" * 2).rstrip("_"))


@pytest.fixture
def project(tmp_path):
    proj = Project(tmp_path / "proj")
    yield proj
    proj.close()


def _run_stub(command, cwd):
    """Run the demo's stub ShapeMapper with this Python, whatever the shebang finds."""
    argv = shlex.split(command)
    assert argv[0] == str(STUB)
    subprocess.run([sys.executable, str(STUB)] + argv[1:], check=True, cwd=cwd, capture_output=True)


def _fourU_samples(project):
    fq_dir = project.root / "fastq"
    fq_dir.mkdir(parents=True)
    treated = project.add_sample("fourU_t600", construct=project.fourU, time_s=600.0, fq_dir=fq_dir)
    untreated = project.add_sample("fourU_t0", construct=project.fourU, treated=False, fq_dir=fq_dir)
    for name in ("fourU_t600", "fourU_t0"):
        for read in ("R1", "R2"):
            (fq_dir / ("%s_%s.fastq.gz" % (name, read))).write_bytes(b"")
    group = project.add_group("fourU_tc", "time", [treated, untreated], construct_id=project.fourU)
    return group, treated, untreated


def _fixture_rates(suffix=".txt"):
    path = FIXTURE.with_name(FIXTURE.name + "_profile" + suffix)
    with path.open(newline="") as handle:
        return [row for row in csv.DictReader(handle, delimiter="\t")]


def test_the_stub_profiles_are_imported_one_result_per_sample(project, tmp_path):
    _, treated, untreated = _fourU_samples(project)
    with project.workspace() as ws:
        units = mc.select_mut_count(ws, reaction_groups=["fourU_tc"], params={"dms_mode": True})
        assert {u.subject_id for u in units} == {treated, untreated}
        assert all(u.existing is None for u in units)
        recorded = {}
        for unit in units:
            sample_dir = tmp_path / "run" / "artifacts" / unit.data.sample_name
            command = mc.mut_count_command(unit, sample_dir, bin_path=str(STUB), n_proc=2)
            assert "--dms" in command and "--nproc 2" in command
            assert (sample_dir / "target.fa").read_text().startswith(">%s\nggtg" % unit.data.sample_name)
            _run_stub(command, tmp_path)
            recorded[unit.subject_id] = mc.record_mut_count(ws, unit, sample_dir, run_dir=tmp_path / "run")

        for sample_id, rec in recorded.items():
            assert (rec.version, rec.cached, rec.status) == (1, False, "completed")
            conn = ws.results.connection_of("ekc")
            result = R.get_result(conn, rec.result_id)
            assert result.uses == (R.Use("sample", sample_id, ""),)
            assert result.settings["params"]["dms_mode"] is True and "n_proc" not in result.settings["params"]
            counts = dict(conn.execute("SELECT valtype, COUNT(*) FROM mut_count_values WHERE result_id = ? "
                                       "GROUP BY valtype", (rec.result_id,)).fetchall())
            assert counts == {"modrate": 80, "GAmodrate": 80}
            details = conn.execute("SELECT software_name, output_dir FROM mut_count_details WHERE result_id = ?",
                                   (rec.result_id,)).fetchone()
            assert details[0] == "shapemapper" and details[1].endswith(
                "artifacts/%s" % ("fourU_t600" if sample_id == treated else "fourU_t0"))
            checks = {r[0] for r in conn.execute("SELECT check_name FROM result_qc WHERE result_id = ?",
                                                 (rec.result_id,))}
            assert {"read_depth_median", "read_depth_min", "zero_depth_fraction", "sequence_mismatches"} <= checks

        # Values are the fixture's, by site: the construct's first site is -19.
        fixture = _fixture_rates()
        conn = ws.results.connection_of("ekc")
        site_rows = conn.execute("SELECT site, fmod, read_depth FROM mut_count_values WHERE result_id = ? "
                                 "AND valtype = 'modrate' ORDER BY site", (recorded[treated].result_id,)).fetchall()
        assert site_rows[0][0] == -19
        for (site, fmod, depth), row in zip(site_rows, fixture):
            expected = row["Modified_rate"]
            assert fmod == (None if expected == "nan" else pytest.approx(float(expected)))
            assert depth == int(float(row["Modified_read_depth"]))


def test_recording_again_is_a_cache_hit_and_force_makes_a_new_version(project, tmp_path):
    _, treated, _ = _fourU_samples(project)
    with project.workspace() as ws:
        unit = mc.select_mut_count(ws, samples=["fourU_t600"])[0]
        sample_dir = tmp_path / "fourU_t600"
        _run_stub(mc.mut_count_command(unit, sample_dir, bin_path=str(STUB)), tmp_path)
        first = mc.record_mut_count(ws, unit, sample_dir)
        again = mc.record_mut_count(ws, unit, sample_dir)
        assert (again.result_id, again.version, again.cached) == (first.result_id, 1, True)

        # Select marks the unit whose result already exists, so a caller can skip the run.
        unit = mc.select_mut_count(ws, samples=[treated])[0]
        assert unit.existing is not None and unit.existing.id == first.result_id

        forced = mc.record_mut_count(ws, unit, sample_dir, force=True)
        assert (forced.version, forced.cached) == (2, False) and forced.result_id != first.result_id

        # New settings are a new version of the same lineage.
        changed = mc.select_mut_count(ws, samples=[treated], params={"amplicon": False})[0]
        assert changed.existing is None
        assert mc.record_mut_count(ws, changed, sample_dir).version == 3
        assert ws.results.latest("mut_count", "sample", treated).result.version == 3


def test_a_missing_profile_fails_and_is_retried_in_place(project, tmp_path):
    sample = project.add_sample("s1")
    with project.workspace() as ws:
        unit = mc.select_mut_count(ws, samples=["s1"])[0]
        failed = mc.record_mut_count(ws, unit, tmp_path / "empty")
        assert failed.status == "failed" and "No profile for sample s1" in failed.message
        assert ws.results.latest("mut_count", "sample", sample) is None

        bases = [nt["base"] for nt in unit.data.nucleotides]
        write_profile(tmp_path / "s1", "s1", bases, [0.01] * len(bases))
        retried = mc.record_mut_count(ws, unit, tmp_path / "s1")
        assert (retried.result_id, retried.version, retried.status) == (failed.result_id, 1, "completed")


def test_a_profile_for_another_sequence_is_refused(project, tmp_path):
    project.add_sample("s1")
    with project.workspace() as ws:
        unit = mc.select_mut_count(ws, samples=["s1"])[0]
        write_profile(tmp_path / "s1", "s1", list("GGGGGGGGGGGG"), [0.01] * 12)
        rec = mc.record_mut_count(ws, unit, tmp_path / "s1")
        assert rec.status == "failed" and "does not match construct" in rec.message


def test_qc_thresholds_set_the_status(project, tmp_path):
    project.add_sample("s1")
    with project.workspace() as ws:
        unit = mc.select_mut_count(ws, samples=["s1"])[0]
        bases = [nt["base"] for nt in unit.data.nucleotides]
        write_profile(tmp_path / "s1", "s1", bases, [0.01] * len(bases), depth=200)
        rec = mc.record_mut_count(ws, unit, tmp_path / "s1",
                                  thresholds={"read_depth_median": {"warn": 1000},
                                              "below_depth_floor_fraction": {"floor": 500, "fail": 0.5}})
        assert rec.status == "failed_qc"
        rows = dict(ws.results.connection_of("ekc").execute(
            "SELECT check_name, status FROM result_qc WHERE result_id = ?", (rec.result_id,)).fetchall())
        assert rows["read_depth_median"] == "warn" and rows["below_depth_floor_fraction"] == "fail"


def test_settings_fill_defaults_and_leave_out_n_proc():
    assert mc.mut_count_settings("shapemapper", {"n_proc": 8}) == mc.mut_count_settings("shapemapper", {})
    assert mc.mut_count_settings()["params"]["amplicon"] is True
    with pytest.raises(ConfigError, match="dms_mod.*Did you mean 'dms_mode'"):
        mc.mut_count_settings("shapemapper", {"dms_mod": True})
    with pytest.raises(ConfigError, match="Unknown mut_count plugin 'shapemaper'. Did you mean"):
        mc.mut_count_settings("shapemaper")


def test_selection_errors_name_the_problem(project):
    project.add_sample("sample_a")
    with project.workspace() as ws:
        with pytest.raises(SelectionError, match="No sample .sample_b. in the inputs. Did you mean .sample_a."):
            mc.select_mut_count(ws, samples=["sample_b"])
        with pytest.raises(SelectionError, match="selected no samples"):
            mc.select_mut_count(ws)
