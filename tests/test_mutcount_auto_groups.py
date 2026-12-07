"""How a mut_count selection splits into jobs when detached, and what an empty selection does.

A selection spanning two or more named reaction groups fans out into one
job per group; samples named directly share one more job; a sample is
counted once, in the first named group holding it.
"""

import pytest

from nerd.errors import SelectionError
from tests.helpers_workflows import demo_project, group_samples, mut_count_config, run


@pytest.fixture
def demo(tmp_path, monkeypatch):
    return demo_project(tmp_path, monkeypatch)


def test_named_groups_and_samples_fan_out_into_work_units(demo):
    loose = group_samples(demo, "80_3")[0]
    also_in_a_group = group_samples(demo, "70_3")[0]
    plan = run(demo, "mut_count", mut_count_config(["70_3", "75_3"], samples=[loose, also_in_a_group]),
               dry_run=True).plan
    assert plan["work_units"] == [
        {"key": "rg-70_3", "label": "70_3", "units": 7},
        {"key": "rg-75_3", "label": "75_3", "units": 7},
        {"key": "samples", "label": "named samples", "units": 1},
    ]
    assert len(plan["units"]) == 15  # each sample once


def test_a_single_group_is_one_job(demo):
    plan = run(demo, "mut_count", mut_count_config(["75_3"]), dry_run=True).plan
    assert len(plan["units"]) == 7 and "work_units" not in plan


def test_no_pending_samples_does_not_plan_an_empty_job(tmp_path, monkeypatch):
    root = demo_project(tmp_path, monkeypatch, counted=["70_3"])
    with pytest.raises(SelectionError, match="selected no samples to count") as excinfo:
        run(root, "mut_count", mut_count_config(["70_3"], missing_only=True), dry_run=True)
    assert "already has a mut_count result" in excinfo.value.hint
