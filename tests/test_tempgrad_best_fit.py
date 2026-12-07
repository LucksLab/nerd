"""tempgrad's timecourse points: the best fit per site of each group's chosen result, or one named round.

That the chosen result is the latest one, and that `uses` overrides it, is
covered in tests/test_steps_tempgrad.py::test_timecourse_points_are_the_latest_fits_with_overrides.
"""

from __future__ import annotations

import pytest

from nerd.errors import SelectionError
from nerd.steps import tempgrad as tg
from nerd.steps import timecourse as tc
from tests.steps_helpers import Project, count, time_course

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture
def project(tmp_path):
    """Groups tc37 and tc45, counted and fitted with the default rounds."""
    proj = Project(tmp_path / "proj")
    groups = [time_course(proj, "tc37", 37.0), time_course(proj, "tc45", 45.0)]
    with proj.workspace() as ws:
        for g in groups:
            count(ws, g["samples"], g["rates"], tmp_path)
        proj.first = {unit.label: tc.record_timecourse(ws, unit, tc.run_timecourse(unit))
                      for unit in tc.select_timecourse(ws, reaction_groups=["tc37", "tc45"])}
    yield proj
    proj.close()


def _fit_kinds(ws, **kwargs):
    """Temperature -> the rounds its points were read from."""
    unit = tg.select_tempgrad(ws, source="timecourse", reaction_groups=["tc37", "tc45"],
                              fits=[{"mode": "arrhenius"}], **kwargs)
    kinds = {}
    for curve in unit.data.curves:
        for point in curve.points:
            kinds.setdefault(point["temperature_c"], set()).add(point["fit_kind"])
    return kinds


def test_points_are_the_best_fit_per_site_unless_a_round_is_named(project):
    with project.workspace() as ws:
        assert _fit_kinds(ws) == {37.0: {"round3_constrained"}, 45.0: {"round3_constrained"}}
        assert _fit_kinds(ws, fit_kind="round1_free") == {37.0: {"round1_free"}, 45.0: {"round1_free"}}


def test_a_newer_free_only_result_gives_its_own_best_fit(project):
    with project.workspace() as ws:
        newer = tc.select_timecourse(ws, reaction_groups=["tc37"], rounds=["round1_free"])[0]
        assert tc.record_timecourse(ws, newer, tc.run_timecourse(newer)).version == 2

        assert _fit_kinds(ws) == {37.0: {"round1_free"}, 45.0: {"round3_constrained"}}
        # A named round is read from the result chosen for the group: pin the older one to read its round.
        pinned = _fit_kinds(ws, fit_kind="round3_constrained", results={"tc37": project.first["tc37"].result_id})
        assert pinned == {37.0: {"round3_constrained"}, 45.0: {"round3_constrained"}}
        # Unpinned, the newer result lacks that round: an error, not a series missing 37 C.
        with pytest.raises(SelectionError, match="of reaction group tc37 has no round3_constrained fits") as excinfo:
            _fit_kinds(ws, fit_kind="round3_constrained")
        assert "leave fit_kind out" in excinfo.value.hint
