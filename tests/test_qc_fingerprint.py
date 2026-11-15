"""The cache key is hash(config + input fingerprint): changed inputs rerun."""

import pytest

from nerd.db import api as db_api
from nerd.pipeline.plugins.timecourse import base as tc_base
from nerd.pipeline.plugins.timecourse.base import (
    NucleotideSeries, PerNucleotideFit, RoundResult, TimecourseEngine, TimecourseResult,
)
from nerd.pipeline.tasks.create import CreateTask
from nerd.pipeline.tasks.timecourse import ProbeTimecourseTask
from nerd.utils.hashing import cache_key, config_hash


@pytest.fixture
def conn(tmp_path):
    connection = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(connection)
    connection.execute("PRAGMA foreign_keys = OFF")
    connection.execute("INSERT INTO probe_reaction_groups (rg_id, rg_label) VALUES (1, 'g1')")
    connection.execute(
        "INSERT INTO sequencing_samples (id, seqrun_id, sample_name, fq_dir, r1_file, r2_file) "
        "VALUES (1, 1, 's1', '/fq', 'a', 'b')")
    connection.execute(
        "INSERT INTO probe_reactions (id, rg_id, s_id, construct_id, buffer_id, temperature, "
        "replicate, reaction_time, probe_concentration, probe, rt_protocol, done_by, treated) "
        "VALUES (1, 1, 1, 1, 1, 25, 1, 10.0, 1.0, 'dms', 'mrt', 'x', 1)")
    connection.execute(
        "INSERT INTO probe_fmod_values (id, nt_id, fmod_run_id, rxn_id, valtype, fmod_val, "
        "read_depth, outlier) VALUES (1, 1, 1, 1, 'modrate', 0.01, 1000, 0)")
    connection.commit()
    yield connection
    connection.close()


def test_cache_key_without_fingerprint_is_the_config_hash():
    cfg = {"run": {"label": "x"}}
    assert cache_key(cfg, None) == config_hash(cfg, length=64)
    assert cache_key(cfg, "abc") != cache_key(cfg, "abd")


def test_timecourse_fingerprint_follows_fmod_values(conn):
    task = ProbeTimecourseTask()
    inputs, _ = task.prepare({"probe_timecourse": {"reaction_groups": ["g1"]}})
    before = task.input_fingerprint(conn, inputs)
    assert before == task.input_fingerprint(conn, dict(inputs))
    # Outlier flags are rewritten by every run from its config; they are not inputs.
    conn.execute("UPDATE probe_fmod_values SET outlier = 1")
    assert task.input_fingerprint(conn, inputs) == before
    conn.execute("UPDATE probe_fmod_values SET fmod_val = 0.02")
    assert task.input_fingerprint(conn, inputs) != before
    changed = task.input_fingerprint(conn, inputs)
    conn.execute("UPDATE sequencing_samples SET to_drop = 1")
    assert task.input_fingerprint(conn, inputs) != changed


class _OneRoundEngine(TimecourseEngine):
    name = "_one_round"

    def run(self, request):
        fit = PerNucleotideFit(nt_id=1, valtype="modrate", params={"kobs": 0.1})
        return TimecourseResult(engine=self.name, engine_version="0", metadata={"rg_id": request.rg_id},
                                rounds=(RoundResult("round1_free", "completed", per_nt=(fit,)),))


def test_changed_input_rows_are_not_a_cache_hit(conn, tmp_path, monkeypatch):
    monkeypatch.setitem(tc_base._REGISTRY, _OneRoundEngine.name, _OneRoundEngine)
    series = [NucleotideSeries(nt_id=1, timepoints=[0, 1, 2], fmod_values=[0, 0.1, 0.2])]
    monkeypatch.setattr(ProbeTimecourseTask, "_load_rg_dataset", lambda self, *a, **k: (series, {}))
    monkeypatch.setattr(ProbeTimecourseTask, "_persist_result", lambda self, *a, **k: None)
    cfg = {"run": {"label": "fp", "output_dir": str(tmp_path / "out"), "backend": "local"},
           "probe_timecourse": {"engine": _OneRoundEngine.name, "reaction_groups": [1],
                                "rounds": ["round1_free"]}}

    first = ProbeTimecourseTask().exec(conn, cfg)
    assert first.status == "completed"
    assert ProbeTimecourseTask().exec(conn, cfg).status == "cached"

    conn.execute("UPDATE probe_fmod_values SET fmod_val = 0.5")
    conn.commit()
    rerun = ProbeTimecourseTask().exec(conn, cfg)
    assert rerun.status == "completed"
    assert rerun.task_id != first.task_id


def test_create_fingerprint_follows_sheet_contents(tmp_path):
    sheet = tmp_path / "buffers.csv"
    sheet.write_text("name,pH,composition,disp_name\nb1,7.0,x,B1\n")
    config = {"run": {"label": "c"}, "create": {"buffer": str(sheet)}}
    task = CreateTask()
    before = task.input_fingerprint(None, task.prepare(config)[0])
    sheet.write_text("name,pH,composition,disp_name\nb1,7.5,x,B1\n")
    after = task.input_fingerprint(None, task.prepare(config)[0])
    assert before != after
