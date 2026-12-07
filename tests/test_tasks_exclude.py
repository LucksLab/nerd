"""0.2's drop flags are gone: a step's ``exclude:`` leaves samples out, and ``force:`` reruns.

drop marked samples in the database so every later step skipped them;
0.3 records nothing on the sample. Each step names what it leaves out, and
the result records it (``result_uses`` role ``excluded``).
"""

from __future__ import annotations

import pytest

from nerd.errors import ConfigError, SelectionError
from nerd.specs.workflows import workflow_name
from tests.helpers_workflows import (
    config, demo_project, group_samples, inputs_store, mut_count_config, query, run,
    unit_labels,
)
from tests.tasks_store_helpers import results_file


@pytest.fixture
def demo(tmp_path, monkeypatch):
    return demo_project(tmp_path, monkeypatch)


def test_drop_is_removed_and_names_exclude(tmp_path):
    with pytest.raises(ConfigError, match="`drop` was removed.*`exclude:`") as excinfo:
        workflow_name("drop")
    assert "mut_count" in excinfo.value.hint


def test_a_drop_block_in_a_config_names_exclude(demo):
    cfg = dict(mut_count_config(["70_3"]), drop={"samples": ["s1"]})
    with pytest.raises(ConfigError, match="`exclude:`"):
        run(demo, "mut_count", cfg, dry_run=True)


def test_mut_count_exclude_leaves_samples_out_of_the_named_groups(demo):
    members = group_samples(demo, "70_3")
    left_out = members[1]
    cfg = mut_count_config(["70_3"], exclude=[left_out])

    dry = run(demo, "mut_count", cfg, dry_run=True)
    assert sorted(unit_labels(dry)) == [m for m in members if m != left_out]
    assert dry.plan["skipped"] == [{"label": left_out, "reason": "Sample %s is excluded." % left_out}]

    outcome = run(demo, "mut_count", cfg)
    assert outcome.status == "completed"
    assert _counted(demo) == set(members) - {left_out}


def test_exclude_must_name_a_sample(demo):
    with pytest.raises(SelectionError, match="No sample 'nope'"):
        run(demo, "mut_count", mut_count_config(["70_3"], exclude=["nope"]), dry_run=True)


def test_force_reruns_what_would_be_a_cache_hit(demo):
    cfg = mut_count_config(["70_3"])
    assert run(demo, "mut_count", cfg).status == "completed"
    assert run(demo, "mut_count", cfg).status == "cached"
    forced = run(demo, "mut_count", mut_count_config(["70_3"], force=True))
    assert forced.status == "completed"
    versions = query(results_file(demo), "SELECT version, COUNT(*) FROM results WHERE step = 'mut_count' "
                                         "GROUP BY version ORDER BY version")
    assert [tuple(r) for r in versions] == [(1, 7), (2, 7)]

    tc = config("timecourse", {"reaction_groups": ["70_3"]})
    assert run(demo, "timecourse", tc).status == "completed"
    assert run(demo, "timecourse", tc).status == "cached"
    refit = run(demo, "timecourse", config("timecourse", {"reaction_groups": ["70_3"], "force": True}))
    assert refit.status == "completed"
    assert [r[0] for r in query(results_file(demo), "SELECT version FROM results WHERE step = 'timecourse' "
                                                    "ORDER BY version")] == [1, 2]


@pytest.mark.parametrize("old", ["overwrite", "force_run"])
def test_the_old_rerun_keys_name_force(demo, old):
    with pytest.raises(ConfigError, match="force"):
        run(demo, "mut_count", mut_count_config(["70_3"], **{old: True}), dry_run=True)


def _counted(root):
    """The names of the samples with a mut_count result."""
    ids = {str(r[0]) for r in query(results_file(root), "SELECT subject_id FROM results WHERE step = 'mut_count'")}
    return {str(r[1]) for r in query(inputs_store(root), "SELECT id, sample_name FROM samples") if str(r[0]) in ids}
