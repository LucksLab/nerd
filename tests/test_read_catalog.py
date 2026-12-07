"""Schema and summary data for nerd db schema and nerd db summary."""

import json

import pytest

from nerd.read import describe_schema, open_project_reader, summarize, views
from nerd.store import dictionary, schema

from tests.read_helpers import demo_project


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return demo_project(tmp_path_factory)


def test_the_schema_needs_no_project():
    described = describe_schema()
    assert [t["name"] for t in described["tables"]] == list(schema.TABLE_NAMES)
    assert [v["name"] for v in described["views"]] == list(views.PUBLIC_VIEWS)
    samples = next(t for t in described["tables"] if t["name"] == "samples")
    temperature = next(c for c in samples["columns"] if c["name"] == "temperature_c")
    assert temperature["units"] == dictionary.CELSIUS and samples["group"] == schema.INPUTS
    rates = next(v for v in described["views"] if v["name"] == "v_timecourse_rates")
    kobs = next(c for c in rates["columns"] if c["name"] == "kobs_per_s")
    assert kobs["units"] == dictionary.PER_S and kobs["meaning"]
    assert all(c["meaning"] for v in described["views"] for c in v["columns"])
    alias = next(v for v in described["views"] if v["name"] == "v_probe_site_rates")
    assert alias["alias_of"] == "v_timecourse_rates"
    assert "timecourse" in described["fit_params"]
    json.dumps(described)


def _meanings(described):
    return [(v["name"], [(c["name"], c["meaning"], c["units"]) for c in v["columns"]]) for v in described["views"]]


def test_the_schema_of_a_reader_is_the_same(demo):
    # Declared types may differ (a UNION over several files has no single affinity); names and meaning do not.
    with open_project_reader(demo.root) as reader:
        described = describe_schema(reader)
    assert _meanings(described) == _meanings(describe_schema())
    assert described["tables"] == describe_schema()["tables"]


def test_the_summary_counts_every_file(demo):
    with open_project_reader(demo.root) as reader:
        summary = summarize(reader)
    json.dumps(summary)
    assert [f["owner"] for f in summary["files"]] == ["ppl_ekc", "ppl_abc", "ppl_ekc", "ppl_smf"]
    assert summary["inputs"]["samples"] == 78 and summary["inputs"]["reaction_groups"] == 11
    results = summary["results"]
    assert results["total"] == 104
    assert results["by_step"] == {"mut_count": 94, "nmr_kinetic_fit": 4, "tempgrad": 1, "timecourse": 5}
    assert results["by_status"] == {"completed": 102, "failed": 1, "pending": 1}
    assert results["by_owner"] == {"ppl_abc": 2, "ppl_ekc": 93, "ppl_smf": 9}
    assert results["latest"] == {"mut_count": 78, "nmr_kinetic_fit": 3, "tempgrad": 1, "timecourse": 3}
    assert summary["timecourse"]["best_sites_by_round"] == {"constrained": 80}
    assert summary["tasks"]["total"] == 1 and summary["tasks"]["latest"]["state"] == "running"
