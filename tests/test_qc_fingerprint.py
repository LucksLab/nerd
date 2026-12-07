"""A cache hit needs the same settings and the same inputs: changed inputs rerun.

0.2 hashed the config with an input fingerprint. In 0.3 a result is reused
only when its settings and the results it used (``result_uses``) are both
identical, so a new upstream mut_count version or another exclusion is a
new version; create compares each sheet row with the inputs store.
"""

from pathlib import Path

import pytest

from nerd.pipeline.plugins.timecourse import base as tc_base
from nerd.pipeline.plugins.timecourse.base import PerNucleotideFit, RoundResult, TimecourseEngine, TimecourseResult
from nerd.steps.stores import Workspace
from nerd.tasks import service
from nerd.utils.hashing import cache_key, config_hash
from tests.helpers_tasks import timecourse_project
from tests.steps_helpers import count
from tests.tasks_store_helpers import new_project, query, results_file, write_config


def test_cache_key_without_fingerprint_is_the_config_hash():
    cfg = {"run": {"label": "x"}}
    assert cache_key(cfg, None) == config_hash(cfg, length=64)
    assert cache_key(cfg, "abc") != cache_key(cfg, "abd")


class _OneRoundEngine(TimecourseEngine):
    name = "_one_round"

    def run(self, request):
        fits = tuple(PerNucleotideFit(nt_id=s.nt_id, valtype="modrate", params={"kobs": 0.1})
                     for s in request.nucleotides)
        return TimecourseResult(engine=self.name, engine_version="0", metadata={"rg_id": request.rg_id},
                                rounds=(RoundResult("round1_free", "completed", per_nt=fits),))


@pytest.fixture
def fitted(tmp_path, monkeypatch):
    """A fitted, then cached, timecourse of one group: (root, group, config, first outcome)."""
    monkeypatch.setitem(tc_base._REGISTRY, _OneRoundEngine.name, _OneRoundEngine)
    root, groups = timecourse_project(tmp_path, groups=(("warm", 45.0),))
    config = write_config(root, "tc.yaml", _tc_config())
    first = service.run_task("timecourse", config, project=root, person="ekc")
    assert first.status == "completed"
    assert service.run_task("timecourse", config, project=root, person="ekc").status == "cached"
    return root, groups["warm"], config, first


def _tc_config(**block):
    settings = {"engine": _OneRoundEngine.name, "reaction_groups": ["warm"], "rounds": ["round1_free"]}
    settings.update(block)
    return {"run": {"label": "fp"}, "timecourse": settings}


def _versions(root):
    return [tuple(r) for r in query(results_file(root), "SELECT version, task_id FROM results "
                                                        "WHERE step = 'timecourse' ORDER BY version")]


def test_a_new_upstream_count_reruns_the_timecourse(fitted, tmp_path):
    root, group, config, first = fitted
    ws = Workspace(root, "ekc")
    try:
        recounted = count(ws, group["samples"][1:2], group["rates"], tmp_path / "recount", force=True)
    finally:
        ws.close()
    assert [r.version for r in recounted.values()] == [2]

    rerun = service.run_task("timecourse", config, project=root, person="ekc")

    assert rerun.status == "completed"
    assert rerun.task_id != first.task_id
    assert _versions(root) == [(1, first.task_id), (2, rerun.task_id)]


def test_another_exclusion_is_not_a_cache_hit(fitted):
    root, group, _, first = fitted
    name = query(root / ".nerd" / "inputs.sqlite", "SELECT sample_name FROM samples WHERE id = ?",
                 (group["samples"][-1],))[0][0]

    rerun = service.run_task("timecourse", write_config(root, "exclude.yaml", _tc_config(exclude=[name])),
                             project=root, person="ekc")

    assert rerun.status == "completed"
    assert _versions(root) == [(1, first.task_id), (2, rerun.task_id)]
    (role,) = query(results_file(root), "SELECT u.role FROM result_uses u JOIN results r ON r.id = u.result_id "
                                        "WHERE r.version = 2 AND u.used_id = ?", (group["samples"][-1],))
    assert role[0] == "excluded"


def test_create_compares_its_sheet_with_the_inputs(tmp_path):
    root = new_project(tmp_path)
    sheet = root / "configs" / "sheets" / "buffers.csv"
    sheet.parent.mkdir(parents=True)
    sheet.write_text("name,pH,composition,disp_name\nb1,7.0,x,B1\n")
    config = write_config(root, "create.yaml", {"run": {"label": "c"}, "create": {"buffers": "sheets/buffers.csv"}})

    assert service.run_task("create", config, project=root, person="ekc").status == "completed"
    assert service.run_task("create", config, project=root, person="ekc").status == "cached"

    # The same config with another sheet is never a cache hit: a changed row conflicts ...
    sheet.write_text("name,pH,composition,disp_name\nb1,7.5,x,B1\n")
    changed = service.run_task("create", config, project=root, person="ekc")
    assert changed.status == "failed"
    assert "buffer buf_b1 in this experiment differs from this import: ph: 7.0 vs 7.5" in changed.summary.failures[0].message

    # ... and a new row is imported.
    sheet.write_text("name,pH,composition,disp_name\nb1,7.0,x,B1\nb2,8.0,y,B2\n")
    assert service.run_task("create", config, project=root, person="ekc").status == "completed"
    buffers = query(Path(root) / ".nerd" / "inputs.sqlite", "SELECT name, pH FROM buffers ORDER BY name")
    assert [tuple(r) for r in buffers] == [("b1", 7.0), ("b2", 8.0)]
