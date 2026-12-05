"""The 0.2 features the 0.3 tasks port: derived samples, the Arrhenius kdeg seed, mut_count's
task-level QC, done_by / rt_protocol filters, remote FASTQs, and the renamed keys."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pytest

from nerd.errors import ConfigError, NerdUserError
from nerd.tasks import service
from tests.inputs_helpers import make_lab
from tests.steps_helpers import NMR_DEG, Project, count, time_course
from tests.tasks_store_helpers import (
    import_demo, mut_count_config, new_project, query, results_file, statuses, stub_on_path, write_config,
)


@pytest.fixture
def demo(tmp_path, monkeypatch):
    stub_on_path(monkeypatch)
    root = new_project(tmp_path)
    import_demo(root, tmp_path)
    return root


def _inputs(root: Path) -> Path:
    return root / ".nerd" / "inputs.sqlite"


def _first_sample(root: Path, group: str = "70_3", treated: int = 1) -> str:
    return query(_inputs(root), "SELECT s.sample_name FROM samples s JOIN reaction_group_members m "
                                "ON m.sample_id = s.id JOIN reaction_groups g ON g.id = m.group_id "
                                "WHERE g.label = ? AND s.treated = ? ORDER BY s.sample_name LIMIT 1",
                 (group, treated))[0][0]


# ---------------------------------------------------------------------------
# Derived samples
# ---------------------------------------------------------------------------

# Placeholders are filled in as they are, so a path with spaces needs the template's quotes.
SUBSAMPLE = 'gzip -dc "{R1}" | awk "NR <= {n}" > "{OUT_R1}"; gzip -dc "{R2}" | awk "NR <= {n}" > "{OUT_R2}"'


def _derived_config(root: Path, parent: str, **row) -> Path:
    entry = {"child_name": "%s.sub100" % parent, "parent_sample": parent, "kind": "subsample", "tool": "awk",
             "cmd_template": SUBSAMPLE, "params": {"n": 400}}
    entry.update(row)
    return write_config(root, "derived.yaml", {"run": {"label": "derived"}, "create": {"derived_samples": [entry]}})


def test_derived_samples_import_with_create_and_are_counted_by_mut_count(demo, tmp_path):
    root = demo
    parent = _first_sample(root)
    config = _derived_config(root, parent)
    lab = make_lab(tmp_path / "lab2")
    made = service.run_task("create", config, project=root, person="ekc", task_kwargs={"lab": lab})
    assert made.status == "completed" and made.summary.counts["derived_samples"] == 1
    (row,) = query(_inputs(root), "SELECT d.id, d.child_name, d.kind, d.tool, s.sample_name FROM derived_samples d "
                                  "JOIN samples s ON s.id = d.parent_sample_id")
    assert (row["child_name"], row["kind"], row["tool"], row["sample_name"]) == (
        "%s.sub100" % parent, "subsample", "awk", parent)
    again = service.run_task("create", config, project=root, person="ekc", task_kwargs={"lab": lab})
    assert again.status == "cached"
    changed = _derived_config(root, parent, params={"n": 800})
    refused = service.run_task("create", changed, project=root, person="ekc", task_kwargs={"lab": lab})
    assert refused.status == "failed" and refused.summary.failures[0].code == "changed"

    mc_config = write_config(root, "mc.yaml", {"run": {"label": "mc"}, "mut_count": dict(
        mut_count_config()["mut_count"], reaction_groups=None, derived_samples=["%s.sub100" % parent])})
    dry = service.run_task("mut_count", mc_config, project=root, person="ekc", dry_run=True)
    assert dry.plan["units"][0]["detail"]["derived_from"] == parent
    assert any('awk "NR <= 400"' in command for command in dry.plan["commands"])
    counted = service.run_task("mut_count", mc_config, project=root, person="ekc")
    assert counted.status == "completed", counted.summary.failures
    (result,) = query(results_file(root), "SELECT subject_kind, subject_id, status FROM results")
    assert tuple(result) == ("derived_sample", row["id"], "completed")
    assert "Derived  records (R1,R2):  100   100" in (counted.run_dir / "command.log").read_text()


def test_a_derived_sample_may_name_a_sample_imported_by_the_same_config(tmp_path):
    from tests.inputs_helpers import RUN, fastq_dir, sample, standard_lab

    root = new_project(tmp_path)
    folder = fastq_dir(tmp_path, ["s1"])
    config = write_config(root, "create.yaml", {"run": {"label": "c"}, "create": {
        "sequencing_runs": [RUN], "samples": [sample("s1", folder, reaction_group=None)],
        "derived_samples": [{"child_name": "s1.single", "parent_sample": "s1", "kind": "filter_singlehit",
                             "tool": "seqtk", "params": {"max_mutations": 1}}]}})
    lab = standard_lab(tmp_path)
    dry = service.run_task("create", config, project=root, person="ekc", dry_run=True, task_kwargs={"lab": lab})
    assert dry.plan["derived_samples"]["ok"] and not _inputs(root).exists()
    done = service.run_task("create", config, project=root, person="ekc", task_kwargs={"lab": lab})
    assert done.status == "completed", done.summary.failures
    assert query(_inputs(root), "SELECT child_name, kind FROM derived_samples")[0][:] == ("s1.single",
                                                                                          "filter_singlehit")

    bad = write_config(root, "bad.yaml", {"run": {"label": "c"}, "create": {
        "derived_samples": [{"child_name": "s1", "parent_sample": "s1", "tool": "seqtk",
                             "cmd_template": "cp {R1} {OUT_R1}"}]}})
    refused = service.run_task("create", bad, project=root, person="ekc", task_kwargs={"lab": lab})
    assert refused.status == "failed" and refused.summary.failures[0].code == "name_taken"


# ---------------------------------------------------------------------------
# mut_count: task-level QC, remote FASTQs
# ---------------------------------------------------------------------------

def test_rate_ratio_and_samples_skipped_qc(demo):
    root = demo
    # One sample's FASTQs move to the cluster: a local job cannot count it.
    remote = _first_sample(root, "75_3")
    conn = sqlite3.connect(_inputs(root))
    conn.execute("UPDATE samples SET fq_source = 'remote_hpc:quest', fq_dir = '/scratch/ekc/fastq' "
                 "WHERE sample_name = ?", (remote,))
    conn.commit()
    conn.close()
    config = write_config(root, "mc.yaml", mut_count_config(["70_3", "75_3"], qc={
        "untreated_to_treated_rate_ratio": {"warn": 0.5, "fail": 2.0}, "samples_skipped": {"warn": 0, "fail": 3}}))
    outcome = service.run_task("mut_count", config, project=root, person="ekc")
    assert outcome.status == "partial_success"
    checks = {(c.name, c.item): c for c in outcome.summary.checks}
    # The stub gives every sample the same profile, so untreated over treated is 1.
    for group in ("70_3", "75_3"):
        ratio = checks[("untreated_to_treated_rate_ratio", "reaction group %s" % group)]
        assert ratio.observed == pytest.approx(1.0) and ratio.status == "warn"
    skipped = checks[("samples_skipped", "task")]
    assert skipped.observed == 1 and skipped.status == "warn"
    failed = query(results_file(root), "SELECT r.message FROM results r WHERE r.status = 'failed'")
    assert len(failed) == 1 and "must run there" in failed[0][0]


def test_remote_fastqs_are_read_in_place_on_their_cluster(demo, tmp_path):
    root = demo
    remote = _first_sample(root)
    conn = sqlite3.connect(_inputs(root))
    conn.execute("UPDATE samples SET fq_source = 'remote_hpc:quest', fq_dir = '/scratch/ekc/fastq' "
                 "WHERE sample_name = ?", (remote,))
    conn.commit()
    conn.close()
    cfg = mut_count_config(["70_3"])
    cfg["run"]["executor"] = "quest"
    cfg["executors"] = {"quest": {"type": "ssh_slurm", "host": "fakehpc", "remote_base_dir": str(tmp_path / "r")}}
    plan = service.run_task("mut_count", write_config(root, "mc.yaml", cfg), project=root, person="ekc",
                            dry_run=True).plan
    assert not plan["unprepared"]
    assert any("/scratch/ekc/fastq/" in command for command in plan["commands"])
    staged = {Path(item["src"]).name for item in plan["stage_in"]}
    assert len(staged) == 12 and not any(remote.replace("-", "_") in name for name in staged)
    with pytest.raises(NerdUserError, match="only a detached task can use"):
        service.run_task("mut_count", write_config(root, "mc.yaml", cfg), project=root, person="ekc")


# ---------------------------------------------------------------------------
# probe_timecourse: the Arrhenius seed, done_by and rt_protocol, renamed keys
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic(tmp_path):
    """NMR degradation reactions at four temperatures, and two synthetic time courses with counts."""
    project = Project(tmp_path / "proj")
    for temperature in (25, 37, 45, 52):
        project.add_nmr_reaction(float(temperature), 1, NMR_DEG / ("dms_schwalbe_%dC_rep1.csv" % temperature))
    groups = [time_course(project, "g37", 37.0), time_course(project, "g45xrt", 45.0, rt="XRT")]
    ws = project.workspace()
    for group in groups:
        count(ws, group["samples"], group["rates"], tmp_path / "counts")
    ws.close()
    project.close()
    root = new_project(tmp_path, root=project.root, with_uuid=False)
    return root, groups


def _nmr_arrhenius(root: Path) -> str:
    fit = write_config(root, "fit.yaml", {"run": {"label": "nmr"}, "nmr_kinetic_fit": {
        "fit_type": "degradation", "plugin": "lmfit_deg", "species": "dms"}})
    assert service.run_task("nmr_kinetic_fit", fit, project=root, person="ekc").status == "completed"
    series = write_config(root, "tg.yaml", {"run": {"label": "tg"}, "tempgrad_fit": {
        "mode": "arrhenius", "data_source": "nmr", "filters": {"reaction_type": "deg"}}})
    outcome = service.run_task("tempgrad_fit", series, project=root, person="ekc")
    assert outcome.status in ("completed", "completed_with_warnings")
    return outcome.summary.metrics["results"][0]["result_id"]


def test_initialize_kdeg_arrhenius_seeds_each_group_from_the_fit(synthetic):
    root, groups = synthetic
    seed = _nmr_arrhenius(root)
    params = {r["param_name"]: r["param_numeric"] for r in query(
        results_file(root), "SELECT p.param_name, p.param_numeric FROM tempgrad_params p JOIN tempgrad_fits f "
                            "ON f.result_id = p.result_id AND f.fit_index = p.fit_index WHERE p.result_id = ? "
                            "AND f.target_label = 'nmr_k|dms'", (seed,))}
    expected = math.exp(params["slope"] / (37.0 + 273.15) + params["intercept"])
    config = write_config(root, "tc.yaml", {"run": {"label": "tc"}, "probe_timecourse": {
        "reaction_groups": ["g37"], "engine_options": {"initialize_kdeg_arrhenius": "nmr_k|dms"}}})
    plan = service.run_task("probe_timecourse", config, project=root, person="ekc", dry_run=True).plan
    assert plan["units"][0]["detail"]["initial_kdeg"] == pytest.approx(expected)

    fitted = service.run_task("probe_timecourse", config, project=root, person="ekc")
    assert fitted.summary.counts["attempted"] == 1
    result_id = fitted.summary.metrics["results"][0]["result_id"]
    uses = query(results_file(root), "SELECT used_id FROM result_uses WHERE result_id = ? AND role = 'kdeg_seed'",
                 (result_id,))
    assert [r[0] for r in uses] == [seed]

    by_id = write_config(root, "tc2.yaml", {"run": {"label": "tc"}, "probe_timecourse": {
        "reaction_groups": ["g37"], "engine_options": {"initialize_kdeg_arrhenius": "%s:nmr_k|dms" % seed}}})
    assert service.run_task("probe_timecourse", by_id, project=root, person="ekc").status == "cached"
    missing = write_config(root, "tc3.yaml", {"run": {"label": "tc"}, "probe_timecourse": {
        "reaction_groups": ["g37"], "engine_options": {"initialize_kdeg_arrhenius": "nmr_k|atp"}}})
    with pytest.raises(NerdUserError, match="No completed tempgrad result has an Arrhenius fit named"):
        service.run_task("probe_timecourse", missing, project=root, person="ekc")


def test_done_by_and_rt_protocol_exclude_samples(synthetic):
    root, groups = synthetic
    other = groups[0]["samples"][1]
    conn = sqlite3.connect(_inputs(root))
    conn.execute("UPDATE samples SET done_by = 'SMF' WHERE id = ?", (other,))
    conn.commit()
    conn.close()
    config = write_config(root, "tc.yaml", {"run": {"label": "tc"}, "probe_timecourse": {
        "reaction_groups": ["g37", "g45xrt"], "done_by": ["ekc"], "rt_protocol": "MRT"}})
    plan = service.run_task("probe_timecourse", config, project=root, person="ekc", dry_run=True).plan
    assert [u["label"] for u in plan["units"]] == ["g37"]
    assert plan["units"][0]["detail"]["excluded"] == 1
    assert plan["skipped"][0]["label"] == "g45xrt" and "rt_protocol in MRT" in plan["skipped"][0]["reason"]

    fitted = service.run_task("probe_timecourse", config, project=root, person="ekc")
    result_id = fitted.summary.metrics["results"][0]["result_id"]
    excluded = query(results_file(root), "SELECT used_id FROM result_uses WHERE result_id = ? AND role = 'excluded'",
                     (result_id,))
    assert [r[0] for r in excluded] == [other]
    members = query(results_file(root), "SELECT member_id, extra_json FROM core_task_scope_members "
                                        "WHERE task_id = ? ORDER BY member_id", (fitted.task_id,))
    assert {r["member_id"] for r in members} == {groups[0]["id"], groups[1]["id"]}

    # `exclude` does the same by name, and is what 0.2's drop flags become.
    by_name = write_config(root, "tc2.yaml", {"run": {"label": "tc"}, "probe_timecourse": {
        "reaction_groups": ["g37"], "exclude": [other]}})
    assert service.run_task("probe_timecourse", by_name, project=root, person="ekc").status == "cached"


@pytest.mark.parametrize("key, value, message", [
    ("include_dropped_samples", True, "Name the samples to leave out in `exclude`"),
    ("fmod_run_id", 3, "uses"),
    ("overwrite", True, "force"),
])
def test_removed_and_renamed_keys_name_their_replacement(synthetic, key, value, message):
    root, _ = synthetic
    config = write_config(root, "tc.yaml", {"run": {"label": "tc"}, "probe_timecourse": {
        "reaction_groups": ["g37"], key: value}})
    with pytest.raises(ConfigError, match=message):
        service.run_task("probe_timecourse", config, project=root, person="ekc", dry_run=True)
