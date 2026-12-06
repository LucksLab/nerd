"""nerd.services, called directly (no CLI): inputs, runs, results, tasks and status.

Most tests use :func:`tests.helpers_read.fit_project`: one counted
time-axis group (WT_25C_rep1: a control and samples at 30 and 60 s) in a
project owned by ekc.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from nerd.errors import ConfigError, NerdUserError, SelectionError
from nerd.services import inputs, results, runs, status, tasks
from nerd.store.errors import PickError
from tests.helpers_read import GROUP, fit_project


@pytest.fixture
def fit(tmp_path):
    return fit_project(tmp_path)


def _add_defaults(root: Path, text: str) -> None:
    toml = Path(root) / ".nerd" / "experiment.toml"
    toml.write_text(toml.read_text(encoding="utf-8") + "\n" + text, encoding="utf-8")


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def test_create_group_plans_then_imports_a_group_of_imported_samples(fit):
    root = fit["root"]
    plan = inputs.create_group("pair", "time", ["time-30", fit["samples"]["time-60"]], project=root, person="ekc",
                               dry_run=True)
    assert plan.status == "dry_run"
    (group,) = plan.plan["inputs"]["reaction_groups"]
    assert (group["label"], group["varies"], group["members"], group["status"]) == ("pair", "time", 2, "new")
    assert [g["label"] for g in inputs.list_groups(root)] == [GROUP]  # the dry run wrote nothing

    done = inputs.create_group("pair", "time", ["time-30", "time-60"], project=root, person="ekc")
    assert done.status == "completed" and done.task_id.startswith("tsk_")
    groups = {g["label"]: g for g in inputs.list_groups(root)}
    assert set(groups) == {GROUP, "pair"}
    # The samples keep their first group; their counts count for both.
    assert (groups["pair"]["n_samples"], groups["pair"]["counted"], groups["pair"]["state"]) == (2, True, "counted")
    samples = {row["sample_name"]: row for row in inputs.list_samples(root, group="pair")}
    assert set(samples) == {"time-30", "time-60"}
    assert sorted(samples["time-30"]["reaction_groups"].split(";")) == sorted([GROUP, "pair"])
    assert all(row["counted"] for row in samples.values())


def test_create_group_from_a_group_and_its_errors(fit):
    root = fit["root"]
    plan = inputs.create_group("copy", "time", from_group=GROUP, project=root, person="ekc", dry_run=True)
    assert plan.plan["inputs"]["reaction_groups"][0]["members"] == 3

    with pytest.raises(NerdUserError, match="Reaction group %s already exists" % GROUP):
        inputs.create_group(GROUP, "time", ["time-30"], project=root, person="ekc")
    with pytest.raises(NerdUserError, match="has no samples") as empty:
        inputs.create_group("none", "time", project=root, person="ekc")
    assert "--from-group" in empty.value.hint
    with pytest.raises(NerdUserError, match="Did you mean 'temperature'"):
        inputs.create_group("x", "temprature", ["time-30"], project=root, person="ekc")
    with pytest.raises(NerdUserError, match="no reaction group nope"):
        inputs.create_group("x", "time", from_group="nope", project=root, person="ekc")
    # Only the owner imports, a group too.
    with pytest.raises(NerdUserError, match=r"Only the experiment owner \(ekc\) can import inputs; you are smf"):
        inputs.create_group("pair", "time", ["time-30", "time-60"], project=root, person="smf")


def test_a_group_whose_samples_differ_in_two_conditions_fails_its_import(fit):
    root = fit["root"]
    # The control differs from the treated samples in time only, and is exempt; declare the wrong axis.
    outcome = inputs.create_group("wrong", "temperature", ["time-30", "time-60"], project=root, person="ekc")
    assert outcome.status == "failed"
    assert [f.code for f in outcome.summary.failures] == ["group_condition_differs"]
    assert "reaction time also differs" in outcome.summary.failures[0].message
    assert [g["label"] for g in inputs.list_groups(root)] == [GROUP]


def test_prepare_refuses_configs_that_are_not_imports(tmp_path):
    from tests.helpers_cli import cli_project, write

    root = cli_project(tmp_path / "proj")
    step = write(root / "step.yaml", "run:\n  label: x\nmut_count:\n  missing_only: true\n")
    with pytest.raises(ConfigError, match="step.yaml is a mut_count config, not an import") as error:
        inputs.prepare_samples(step, project=root)
    assert error.value.hint == "Run it with `nerd run mut_count step.yaml`."
    meta = write(root / "meta.yaml", "run:\n  label: m\ncreate:\n  buffers: [{name: b}]\n")
    with pytest.raises(ConfigError, match="has no nmr_create: block"):
        inputs.prepare_nmr(meta, project=root)
    with pytest.raises(ConfigError, match="only given for a sample sheet"):
        inputs.prepare_samples(meta, label="x", project=root)
    (root / "fastq").mkdir()
    with pytest.raises(ConfigError, match="fastq is a folder") as folder:
        inputs.prepare_samples(root / "fastq", project=root)
    assert "nerd samples infer" in folder.value.hint
    assert inputs.create_samples(meta, project=root, dry_run=True).status == "dry_run"


def test_counted_lines_name_counted_and_uncounted_groups():
    groups = [
        {"label": "a", "counted": True, "n_counted": 2, "n_samples": 2, "mut_count": "done"},
        {"label": "b", "counted": False, "n_counted": 1, "n_samples": 3, "mut_count": "partial"},
        {"label": "c", "counted": False, "n_counted": 0, "n_samples": 3, "mut_count": "not_run"},
        {"label": "d", "counted": False, "n_counted": 0, "n_samples": 0, "mut_count": "n/a"},
    ]
    assert inputs.counted_lines(groups) == ["counted: a", "uncounted: b (1/3), c"]
    assert inputs.counted_lines([]) == ["counted: none", "uncounted: none"]


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def test_values_parse_as_yaml_but_group_labels_stay_strings():
    assert runs.parse_value("70_3") == "70_3"
    assert runs.parse_value("[70_3, 75_3]") == ["70_3", "75_3"]
    assert runs.parse_value("4") == 4 and runs.parse_value("-2") == -2
    assert runs.parse_value("1e-3") == 0.001 and runs.parse_value("0.5") == 0.5
    assert runs.parse_value("true") is True and runs.parse_value("") is None
    assert runs.parse_value("{a: 1}") == {"a": 1}
    assert runs.parse_set("params.n_proc=4", "mut_count") == ("mut_count", ["params", "n_proc"], 4)
    assert runs.parse_set("mut_count.force=true", "mut_count") == ("mut_count", ["force"], True)
    assert runs.parse_set("run.label=retry", "mut_count") == ("run", ["label"], "retry")
    for bad in ("novalue", "=4", "a..b=1", "run=1"):
        with pytest.raises(NerdUserError):
            runs.parse_set(bad, "mut_count")


def test_create_and_unknown_names_are_not_steps():
    with pytest.raises(ConfigError, match="`nerd run create` was replaced by `nerd create samples`"):
        runs.step_name("create")
    with pytest.raises(ConfigError, match="`nerd run nmr_create` was replaced by `nerd create nmr`"):
        runs.step_name("nmr_create")
    with pytest.raises(ConfigError, match="was renamed `timecourse`"):
        runs.step_name("probe_timecourse")
    assert runs.step_name("TIMECOURSE") == "timecourse"


def test_flags_win_over_the_file_and_the_file_over_defaults(fit, tmp_path):
    root = fit["root"]
    _add_defaults(root, "[defaults.timecourse]\nmin_points = 2\nvaltype = \"modrate\"\n")
    config = tmp_path / "tc.yaml"
    config.write_text(yaml.safe_dump({"run": {"label": "tc"}, "timecourse": {
        "reaction_groups": [GROUP], "min_points": 5, "engine": "python_baseline"}}))
    built = runs.build_step_config(runs.StepRequest(
        "timecourse", config=config, sets=["min_points=4", "engine_options.initial_kdeg=0.002"], force=True),
        project=root)
    block = built.resolved["timecourse"]
    assert (block["min_points"], block["engine"], block["valtype"], block["force"]) == (4, "python_baseline",
                                                                                       "modrate", True)
    assert block["engine_options"] == {"initial_kdeg": 0.002}
    assert built.sources == {
        "run.label": "file", "run.output_dir": "experiment", "run.executor": "experiment",
        "timecourse.reaction_groups": "file", "timecourse.min_points": "flag", "timecourse.engine": "file",
        "timecourse.valtype": "experiment default", "timecourse.engine_options.initial_kdeg": "flag",
        "timecourse.force": "flag",
    }
    assert built.config_path == config.resolve() and built.project_root == Path(root).resolve()
    # The task reads the file plus the flags; the defaults apply when it resolves them.
    assert built.config["timecourse"]["min_points"] == 4 and "valtype" not in built.config["timecourse"]
    assert ("timecourse.min_points", 4, "flag") in built.values()


def test_without_a_config_the_flags_are_the_config(fit, tmp_path):
    root = fit["root"]
    built = runs.build_step_config(runs.StepRequest("timecourse", groups=["%s, other" % GROUP], cwd=tmp_path),
                                   project=root)
    assert built.config_path is None and built.label == "timecourse"
    assert built.resolved["timecourse"] == {"reaction_groups": [GROUP, "other"]}
    assert built.sources["run.label"] == "default"
    assert built.to_dict()["config"]["timecourse"] == {"reaction_groups": [GROUP, "other"]}
    uses = runs.build_step_config(runs.StepRequest("timecourse", missing=True, uses=["s1=res_1", "s2 = res_2"]),
                                  project=root)
    assert uses.resolved["timecourse"] == {"missing_only": True, "uses": {"s1": "res_1", "s2": "res_2"}}


def test_overrides_are_checked_like_yaml(fit):
    root = fit["root"]
    with pytest.raises(ConfigError, match="unknown key 'min_point'. Did you mean 'min_points'") as error:
        runs.build_step_config(runs.StepRequest("timecourse", missing=True, sets=["min_point=3"]), project=root)
    assert "Settings are keys of the timecourse block" in error.value.hint
    with pytest.raises(ConfigError, match="`force_run` was renamed `force`"):
        runs.build_step_config(runs.StepRequest("timecourse", missing=True, sets=["force_run=true"]), project=root)
    with pytest.raises(NerdUserError, match="--samples does not apply to timecourse") as flag:
        runs.build_step_config(runs.StepRequest("timecourse", samples=["a"]), project=root)
    assert "--missing, --groups, --exclude, --uses, --force" in flag.value.hint
    with pytest.raises(NerdUserError, match="--missing does not apply to tempgrad"):
        runs.build_step_config(runs.StepRequest("tempgrad", missing=True), project=root)
    with pytest.raises(NerdUserError, match="A use is SUBJECT=RESULT_ID"):
        runs.build_step_config(runs.StepRequest("timecourse", missing=True, uses=["res_1"]), project=root)


def test_no_config_and_no_selection_stops_with_the_groups_in_the_hint(fit, tmp_path):
    root = fit["root"]
    with pytest.raises(SelectionError, match="needs a config file or a selection") as error:
        runs.build_step_config(runs.StepRequest("mut_count"), project=root)
    lines = error.value.hint.splitlines()
    assert lines[:2] == ["counted: %s" % GROUP, "uncounted: none"]
    assert "nerd run mut_count --missing" in lines[2]
    with pytest.raises(SelectionError) as other:
        runs.build_step_config(runs.StepRequest("timecourse", sets=["min_points=3"]), project=root)
    assert "--groups" in other.value.hint and "--missing" in other.value.hint
    # A config file is a selection of its own, checked by the spec.
    config = tmp_path / "mc.yaml"
    config.write_text("run:\n  label: mc\nmut_count: {}\n")
    with pytest.raises(ConfigError, match="mut_count requires samples"):
        runs.build_step_config(runs.StepRequest("mut_count", config=config), project=root)


def test_a_config_for_another_step_or_an_import_names_its_command(fit, tmp_path):
    root = fit["root"]
    config = tmp_path / "create.yaml"
    config.write_text("run:\n  label: c\ncreate:\n  buffers: [{name: b}]\n")
    with pytest.raises(ConfigError, match="create.yaml imports inputs") as error:
        runs.build_step_config(runs.StepRequest("mut_count", config=config), project=root)
    assert error.value.hint == "Import it with `nerd create samples create.yaml`."
    other = tmp_path / "tc.yaml"
    other.write_text("run:\n  label: t\ntimecourse:\n  missing_only: true\n")
    with pytest.raises(ConfigError, match="tc.yaml is a timecourse config, not a mut_count config"):
        runs.build_step_config(runs.StepRequest("mut_count", config=other), project=root)


def test_a_flags_only_run_plans_runs_and_snapshots_its_config(fit, tmp_path):
    root = fit["root"]
    request = runs.StepRequest("timecourse", groups=[GROUP], sets=["min_points=2", "rounds=[round1_free]"],
                               cwd=tmp_path)
    plan = runs.plan_step(request, project=root, person="ekc")
    assert plan.status == "dry_run"
    assert [unit["label"] for unit in plan.outcome.plan["units"]] == [GROUP]
    assert plan.to_dict()["sources"]["timecourse.min_points"] == "flag"

    done = runs.run_step(request, project=root, person="ekc")
    assert done.status == "completed"
    snapshot = yaml.safe_load((Path(done.outcome.run_dir) / ".nerd-submitted-config.yaml").read_text())
    assert snapshot["timecourse"] == {"min_points": 2, "rounds": ["round1_free"], "reaction_groups": [GROUP]}
    assert snapshot["run"]["label"] == "timecourse"
    again = runs.run_step(request, project=root, person="ekc")
    assert again.status == "cached"


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------

def test_list_and_show_results(fit):
    root = fit["root"]
    rows = results.list_results(root)
    assert [(r["step"], r["subject_label"], r["person"], r["version"]) for r in rows] == [
        ("mut_count", "control", "ekc", 1), ("mut_count", "time-30", "ekc", 1), ("mut_count", "time-60", "ekc", 1)]
    assert set(rows[0]) == set(results.RESULT_KEYS)
    assert len(results.list_results(root, group=GROUP)) == 3
    assert [r["subject_label"] for r in results.list_results(root, sample="time-30")] == ["time-30"]
    assert [r["subject_label"] for r in results.list_results(root, subject=fit["samples"]["time-60"])] == ["time-60"]
    assert results.list_results(root, person="smf") == []
    assert results.list_results(root, step="timecourse") == []
    with pytest.raises(NerdUserError, match="no reaction group nope"):
        results.list_results(root, group="nope")
    with pytest.raises(NerdUserError, match="no sample nope"):
        results.list_results(root, sample="nope")

    shown = results.show_result(root, fit["counts"]["time-30"])
    assert (shown["step"], shown["subject_label"], shown["status"]) == ("mut_count", "time-30", "completed")
    assert {use["used_kind"] for use in shown["uses"]} == {"sample"}
    assert shown["used_by"] == [] and shown["task"] is None
    assert isinstance(shown["settings"], dict)
    with pytest.raises(NerdUserError, match="no result res_nope"):
        results.show_result(root, "res_nope")


def test_versions_and_the_results_that_use_a_result(fit, tmp_path):
    root = fit["root"]
    request = runs.StepRequest("timecourse", groups=[GROUP], sets=["min_points=2", "rounds=[round1_free]"],
                               cwd=tmp_path)
    first = runs.run_step(request, project=root, person="ekc")
    request.force = True
    runs.run_step(request, project=root, person="ekc")
    latest = results.list_results(root, step="timecourse")
    assert [(r["version"], r["latest_version"]) for r in latest] == [(2, 2)]
    every = results.list_results(root, step="timecourse", all_versions=True)
    assert [r["version"] for r in every] == [1, 2]
    # A group's results include its timecourse and its samples' counts.
    assert {r["step"] for r in results.list_results(root, group=GROUP)} == {"mut_count", "timecourse"}
    # A sample's results include the timecourses that used its counts.
    assert {r["step"] for r in results.list_results(root, sample="time-30")} == {"mut_count", "timecourse"}

    shown = results.show_result(root, latest[0]["result_id"])
    assert {use["used_step"] for use in shown["uses"] if use["used_kind"] == "result"} == {"mut_count"}
    assert shown["task"]["run_dir"] and shown["task"]["report_html"].endswith("report.html")
    counted = results.show_result(root, fit["counts"]["time-30"])
    assert {u["step"] for u in counted["used_by"]} == {"timecourse"}
    assert first.outcome.run_dir.is_dir()


def test_picks_are_the_owners_and_all_or_none(fit):
    root = fit["root"]
    mine = fit["counts"]["time-30"]
    (row,) = results.pick([mine], project=root, person="ekc")
    assert (row["result_id"], row["pick"]) == (mine, "picked")
    assert results.reject([mine], project=root, person="ekc")[0]["pick"] == "rejected"
    assert results.unpick([mine], project=root, person="ekc")[0]["pick"] is None

    with pytest.raises(PickError, match="is ekc's result; only ekc can pick, reject or unpick it") as error:
        results.pick([mine], project=root, person="smf")
    assert "nerd results list --person smf" in error.value.hint
    # An unknown ID stops every pick of the call.
    with pytest.raises(NerdUserError, match="no result res_nope"):
        results.pick([fit["counts"]["control"], "res_nope"], project=root, person="ekc")
    assert {r["pick"] for r in results.list_results(root)} == {None}
    with pytest.raises(NerdUserError, match="Name at least one result"):
        results.pick([], project=root, person="ekc")


# ---------------------------------------------------------------------------
# tasks and status
# ---------------------------------------------------------------------------

def test_tasks_list_and_show(fit, tmp_path):
    root = fit["root"]
    done = runs.run_step(runs.StepRequest("timecourse", groups=[GROUP], sets=["min_points=2",
                                                                            "rounds=[round1_free]"],
                                          cwd=tmp_path), project=root, person="ekc")
    (entry,) = tasks.list_tasks(root, person="ekc")
    assert entry["task_id"] == done.outcome.task_id
    assert (entry["workflow"], entry["label"], entry["status"]) == ("timecourse", "timecourse", "completed")
    assert tasks.list_tasks(root, person="smf") == []
    view = tasks.show_task(root, entry["task_id"], person="ekc")
    assert (view.state, view.exit_code) == ("completed", 0)
    assert view.to_dict()["task_id"] == entry["task_id"]
    assert {check.name for check in view.checks}
    with pytest.raises(NerdUserError, match="is not one of ppl_smf's tasks"):
        tasks.show_task(root, entry["task_id"], person="smf")
    with pytest.raises(ValueError, match="Unknown task action"):
        tasks.act(root, entry["task_id"], "explode", person="ekc")


def test_status_and_store_files(fit):
    root = fit["root"]
    report = status.project_status(root)
    data = report.to_dict()
    assert data["experiment_root"] == str(Path(root).resolve())
    assert [row["label"] for row in data["reaction_groups"]] == [GROUP]
    files = status.store_files(root)
    assert [item["role"] for item in files["files"]] == ["inputs", "results"]
    assert status.summary(root)["experiment_root"] == str(Path(root).resolve())
    assert status.check(root).ok
    assert status.schema()["views"]
