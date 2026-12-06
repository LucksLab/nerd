"""Which reaction groups a timecourse run fits, and which rounds it keeps.

The demo's groups 70_3 and 75_3 are counted; 70_3 already has a timecourse
result, and the other time-axis groups have no counts. include_dropped_samples is removed (tests/test_tasks_store_ported.py::
test_removed_and_renamed_keys_name_their_replacement); exclusion is
covered in tests/test_steps_timecourse.py.
"""

from __future__ import annotations

import dataclasses

import pytest

from nerd.errors import SelectionError
from nerd.pipeline.plugins.timecourse.baseline import BaselinePythonEngine
from nerd.steps import timecourse as tc
from tests.helpers_workflows import config, demo_project, group_id, query, run, unit_labels
from tests.tasks_store_helpers import results_file


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = demo_project(tmp_path, monkeypatch, counted=["70_3", "75_3"])
    fitted = run(root, "timecourse", config("timecourse", {"reaction_groups": ["70_3"]}), name="fitted.yaml")
    assert fitted.status == "completed", fitted.summary.failures
    return root


def _dry(root, **block):
    return run(root, "timecourse", config("timecourse", block), dry_run=True)


def test_missing_only_leaves_out_named_groups_that_already_have_a_result(project):
    outcome = _dry(project, reaction_groups=["70_3", "75_3"], missing_only=True)
    assert unit_labels(outcome) == ["75_3"]
    assert outcome.plan["skipped"] == [{"label": "70_3",
                                        "reason": "Reaction group 70_3 already has a timecourse result."}]
    # Without missing_only, a fitted group is selected again.
    assert unit_labels(_dry(project, reaction_groups=["70_3", "75_3"])) == ["70_3", "75_3"]


def test_with_no_groups_named_uncounted_groups_are_skipped(project):
    outcome = _dry(project, missing_only=True)
    assert unit_labels(outcome) == ["75_3"]
    reasons = {item["label"]: item["reason"] for item in outcome.plan["skipped"]}
    assert reasons["70_3"] == "Reaction group 70_3 already has a timecourse result."
    uncounted = [label for label, reason in reasons.items() if "has no completed mut_count result" in reason]
    assert uncounted and "75_3" not in reasons
    # A named group that is not ready is still an error.
    with pytest.raises(SelectionError, match="has no completed mut_count result"):
        _dry(project, reaction_groups=[uncounted[0]])


def test_nothing_left_to_fit_is_an_empty_selection_that_says_why(project):
    with pytest.raises(SelectionError, match="timecourse selected no reaction groups to fit") as excinfo:
        _dry(project, reaction_groups=["70_3"], missing_only=True)
    assert "already has a timecourse result" in excinfo.value.hint


def test_a_group_named_by_id_and_label_is_fitted_once(project):
    gid = group_id(project, "75_3")
    assert unit_labels(_dry(project, reaction_groups=[gid, "75_3", gid])) == ["75_3"]


def test_an_unknown_group_is_an_error_that_lists_the_known_ones(project):
    with pytest.raises(SelectionError, match="No reaction group 'typo'") as excinfo:
        _dry(project, reaction_groups=["typo"])
    assert excinfo.value.hint.startswith("Known groups: 10_1, 15_1")


def test_only_the_requested_rounds_are_kept(project, monkeypatch):
    class EveryRound:
        """Runs all three rounds, whatever it is asked for."""

        def run(self, request):
            return BaselinePythonEngine().run(dataclasses.replace(request, rounds=list(tc.DEFAULT_ROUNDS)))

    monkeypatch.setattr("nerd.steps.timecourse.load_timecourse_engine", lambda name, **options: EveryRound())

    outcome = run(project, "timecourse", config("timecourse", {"reaction_groups": ["75_3"], "rounds": ["round1_free"]}))

    assert outcome.status == "completed", outcome.summary.failures
    kinds = query(results_file(project), "SELECT DISTINCT f.fit_kind FROM timecourse_fits f JOIN results r "
                                         "ON r.id = f.result_id WHERE r.subject_id = ?", (group_id(project, "75_3"),))
    assert [row[0] for row in kinds] == ["round1_free"]
