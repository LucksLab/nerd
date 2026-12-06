"""Which samples mut_count counts: name tokens, missing_only and the named samples."""

import pytest

from nerd.sheetbuilder.pattern.compile import compile_pattern, parse_name
from nerd.sheetbuilder.pattern.tokens import TokenRegistry
from tests.helpers_workflows import demo_project, group_samples, inputs_store, mut_count_config, query, run, unit_labels


@pytest.mark.parametrize('raw, expected', [('rep1', '1'), ('rep2', '2'), ('REP12', '12'), ('2', '2'), ('a', 'a')])
def test_replicate_prefix(raw, expected):
    registry = TokenRegistry.load()
    pattern = compile_pattern('[replicate]_[construct]', registry)
    result = parse_name(raw + '_RNA', pattern, registry)
    assert result['values']['replicate'] == expected
    assert result['raw']['replicate'] == raw


def test_missing_only_selection(tmp_path, monkeypatch):
    root = demo_project(tmp_path, monkeypatch, counted=["70_3"])
    counted = group_samples(root, "70_3")
    every = [str(r[0]) for r in query(inputs_store(root), "SELECT sample_name FROM samples")]

    # Nothing named: every sample without a result yet.
    block = dict(mut_count_config()["mut_count"], reaction_groups=None, missing_only=True)
    dry = run(root, "mut_count", {"run": {"label": "mc"}, "mut_count": block}, dry_run=True)
    assert sorted(unit_labels(dry)) == sorted(set(every) - set(counted))
    assert {item["label"] for item in dry.plan["skipped"]} == set(counted)
    assert all("already has a mut_count result" in item["reason"] for item in dry.plan["skipped"])

    # Named samples: only those without a result.
    new = next(name for name in every if name not in counted)
    block = dict(block, samples=[counted[0], new])
    dry = run(root, "mut_count", {"run": {"label": "mc"}, "mut_count": block}, dry_run=True)
    assert unit_labels(dry) == [new]
