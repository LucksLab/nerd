"""`nerd status`: reaction groups by step, with QC symbols and the round reached."""

import json

from nerd.cli import app
from nerd.pipeline.plugins.timecourse import base as tc_base
from nerd.pipeline.plugins.timecourse.base import PerNucleotideFit, RoundResult, TimecourseEngine, TimecourseResult
from nerd.tasks import service
from tests.helpers_tasks import as_person, timecourse_project
from tests.tasks_store_helpers import query, results_file, write_config


class _Engine(TimecourseEngine):
    """Every site fits with R^2 0.5; only the ``warm`` group reaches the constrained round."""

    name = "_status_engine"

    def run(self, request):
        fits = tuple(PerNucleotideFit(s.nt_id, "modrate", params={"kobs": 0.1}, diagnostics={"r2": 0.5})
                     for s in request.nucleotides)
        rounds = [RoundResult("round1_free", "completed", per_nt=fits)]
        if request.global_metadata.get("rg_label") == "warm":
            rounds.append(RoundResult("round3_constrained", "completed", per_nt=fits))
        return TimecourseResult(engine=self.name, engine_version="0",
                                metadata={"rg_id": request.rg_id}, rounds=tuple(rounds))


def test_status_matrix_shows_qc_and_round(cli_runner, tmp_path, monkeypatch):
    monkeypatch.setitem(tc_base._REGISTRY, _Engine.name, _Engine)
    root, groups = timecourse_project(tmp_path, groups=(("warm", 45.0), ("cold", 25.0), ("unfit", 37.0)))
    config = write_config(root, "tc.yaml", {"run": {"label": "s"}, "timecourse": {
        "engine": _Engine.name, "reaction_groups": ["warm", "cold"],
        "rounds": ["round1_free", "round3_constrained"], "qc": {"r2_median": {"warn": 0.9}}}})
    outcome = service.run_task("timecourse", config, project=root, person="ekc")
    assert outcome.status == "completed_with_warnings"
    as_person("ekc")

    shown = cli_runner.invoke(app, ["--experiment", str(root), "status"])

    assert shown.exit_code == 0, shown.output
    rows = [[cell.strip() for cell in line.split("│")] for line in shown.output.splitlines() if "│" in line]
    cells = {row[0]: row[3:6] for row in rows}  # mut_count, timecourse, tempgrad
    assert cells["warm"] == ["✓ 5/5", "⚠C", "·"]
    assert cells["cold"] == ["✓ 5/5", "⚠F", "·"]
    assert cells["unfit"] == ["✓ 5/5", "·", "·"]

    as_json = cli_runner.invoke(app, ["--experiment", str(root), "status", "--json"])
    assert as_json.exit_code == 0, as_json.output
    by_label = {row["label"]: row["cells"] for row in json.loads(as_json.stdout)["reaction_groups"]}
    warm = by_label["warm"]["timecourse"]
    assert (warm["qc"], warm["round_reached"], warm["round_letter"]) == ("warn", "constrained", "C")
    assert warm["latest"]["status"] == "completed_with_warnings"
    (task_id,) = query(results_file(root), "SELECT task_id FROM results WHERE id = ?",
                       (warm["latest"]["result_id"],))[0]
    assert task_id == outcome.task_id
    assert by_label["cold"]["timecourse"]["round_counts"] == {"C": 0, "G": 0, "F": 12, "none": 0}
    assert by_label["unfit"]["timecourse"]["state"] == "not_run"
    assert by_label["unfit"]["timecourse"]["qc"] is None
