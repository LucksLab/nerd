"""`nerd status`: reaction groups by step, with QC symbols and the round reached."""

import json

from nerd.cli import app
from nerd.db import api as db_api
from nerd.pipeline.plugins.timecourse import base as tc_base
from nerd.pipeline.plugins.timecourse.base import (
    NucleotideSeries, PerNucleotideFit, RoundResult, TimecourseEngine, TimecourseResult,
)
from nerd.pipeline.tasks.timecourse import ProbeTimecourseTask


class _Engine(TimecourseEngine):
    name = "_status_engine"

    def run(self, request):
        fits = (PerNucleotideFit(1, "modrate", params={"kobs": 0.1}, diagnostics={"r2": 0.5}),)
        rounds = [RoundResult("round1_free", "completed", per_nt=fits)]
        if request.rg_id == 1:
            rounds.append(RoundResult("round3_constrained", "completed", per_nt=fits))
        return TimecourseResult(engine=self.name, engine_version="0",
                                metadata={"rg_id": request.rg_id}, rounds=tuple(rounds))


def test_status_matrix_shows_qc_and_round(cli_runner, tmp_path, monkeypatch):
    monkeypatch.setitem(tc_base._REGISTRY, _Engine.name, _Engine)
    series = [NucleotideSeries(nt_id=1, timepoints=[0, 1, 2], fmod_values=[0, 0.1, 0.2],
                               metadata={"valtype": "modrate"})]
    monkeypatch.setattr(ProbeTimecourseTask, "_load_rg_dataset", lambda self, *a, **k: (series, {}))
    monkeypatch.setattr(ProbeTimecourseTask, "_persist_result", lambda self, *a, **k: None)
    db_path = tmp_path / "nerd.sqlite"
    conn = db_api.connect(db_path)
    db_api.init_schema(conn)
    conn.execute("INSERT INTO probe_reaction_groups (rg_id, rg_label) VALUES "
                 "(1, 'warm'), (2, 'cold'), (3, 'unfit')")
    conn.commit()
    cfg = {"run": {"label": "s", "output_dir": str(tmp_path / "out"), "backend": "local"},
           "probe_timecourse": {"engine": _Engine.name, "reaction_groups": [1, 2],
                                "rounds": ["round1_free", "round3_constrained"],
                                "qc": {"r2_median": {"warn": 0.9}}}}
    summary = ProbeTimecourseTask().exec(conn, cfg)
    assert summary.status == "completed_with_warnings"
    conn.close()

    shown = cli_runner.invoke(app, ["status", "--db", str(db_path)])
    assert shown.exit_code == 0, shown.output
    lines = {line.split()[0]: line.split()[1:] for line in shown.output.splitlines() if line.strip()}
    assert lines["warm"] == ["·", "⚠C", "·"]
    assert lines["cold"] == ["·", "⚠F", "·"]
    assert lines["unfit"] == ["·", "·", "·"]

    as_json = cli_runner.invoke(app, ["status", "--db", str(db_path), "--json"])
    payload = json.loads(as_json.stdout)
    cell = payload["reaction_groups"][0]["steps"]["probe_timecourse"]
    assert cell["status"] == "warn" and cell["round_reached"] == "constrained"
    assert cell["task_id"] == summary.task_id
    assert payload["reaction_groups"][1]["steps"]["probe_timecourse"]["round_counts"]["F"] == 1
