"""nerd create samples|nmr|group, nerd run STEP with flags, and nerd results, through the CLI."""

from __future__ import annotations

import json

import pytest
import yaml

from nerd.cli import app
from tests.helpers_cli import cli_project, write, write_create_config
from tests.helpers_read import GROUP, fit_project
from tests.helpers_tasks import as_person


@pytest.fixture
def fit(tmp_path):
    """The fit project (owned by ekc), with the CLI running as ekc."""
    as_person("ekc")
    return fit_project(tmp_path)


def _invoke(cli_runner, root, *args):
    return cli_runner.invoke(app, ["--experiment", str(root), *args])


# ---------------------------------------------------------------------------
# nerd create
# ---------------------------------------------------------------------------

def test_create_group_dry_run_then_import(cli_runner, fit):
    root = fit["root"]
    dry = _invoke(cli_runner, root, "create", "group", "pair", "--varies", "time", "--samples", "time-30,time-60",
                  "--dry-run")
    assert dry.exit_code == 0, dry.output
    assert "create (dry run): nothing was written" in dry.stdout
    assert "group pair: varies time, 2 samples (new)" in dry.stdout

    done = _invoke(cli_runner, root, "create", "group", "pair", "--varies", "time", "--samples", "time-30",
                   "--samples", "time-60", "--json")
    assert done.exit_code == 0, done.output
    summary = json.loads(done.stdout)
    assert (summary["workflow"], summary["status"], summary["label"]) == ("create", "completed", "group_pair")

    again = _invoke(cli_runner, root, "create", "group", "pair", "--varies", "time", "--from-group", GROUP)
    assert again.exit_code == 1
    assert "Create failed: Reaction group pair already exists in this experiment." in again.stderr


def test_create_group_needs_the_owner(cli_runner, fit):
    as_person("smf")
    result = _invoke(cli_runner, fit["root"], "create", "group", "pair", "--varies", "time", "--samples",
                     "time-30,time-60")
    assert result.exit_code == 1
    assert "Create failed: Only the experiment owner (ekc) can import inputs; you are smf." in result.stderr
    assert "hint: Ask ekc to run the create task" in result.stderr


def test_create_group_with_two_varying_conditions_fails(cli_runner, tmp_path):
    root = cli_project(tmp_path / "proj")
    config = write_create_config(root)
    data = yaml.safe_load(config.read_text())
    # rg_1: sample_1 and sample_2 at 42 C (20 and 40 s); rg_2: sample_3 and sample_4 at 40 s (37 and 25 C).
    first = data["create"]["samples"][0]
    data["create"]["samples"] += [dict(first, sample_name="sample_3", reaction_group="rg_2", reaction_time=40,
                                       temperature=37),
                                  dict(first, sample_name="sample_4", reaction_group="rg_2", reaction_time=40,
                                       temperature=25)]
    config.write_text(yaml.safe_dump(data))
    imported = cli_runner.invoke(app, ["create", "samples", str(config)])
    assert imported.exit_code == 0, imported.output

    # sample_1 (20 s, 42 C) and sample_3 (40 s, 37 C) differ in time and temperature.
    result = _invoke(cli_runner, root, "create", "group", "both", "--varies", "time", "--samples",
                     "sample_1,sample_3")
    assert result.exit_code == 1, result.output
    assert "failure [group_condition_differs]" in result.stdout
    assert "it varies reaction time, but temperature also differs" in result.stdout


def test_create_nmr_and_samples_refuse_the_wrong_input(cli_runner, tmp_path):
    root = cli_project(tmp_path / "proj")
    meta = write(root / "meta.yaml", "run:\n  label: m\ncreate:\n  buffers: [{name: b}]\n")
    nmr = _invoke(cli_runner, root, "create", "nmr", str(meta))
    assert nmr.exit_code == 1
    assert "Create failed: meta.yaml has no nmr_create: block" in nmr.stderr
    step = write(root / "step.yaml", "run:\n  label: s\ntimecourse:\n  missing_only: true\n")
    samples = _invoke(cli_runner, root, "create", "samples", str(step))
    assert samples.exit_code == 1
    assert "hint: Run it with `nerd run timecourse step.yaml`." in samples.stderr
    label = _invoke(cli_runner, root, "create", "samples", str(meta), "--label", "x")
    assert label.exit_code == 2 and "--label is only used" in label.stderr
    (root / "fastq").mkdir()
    folder = _invoke(cli_runner, root, "create", "samples", str(root / "fastq"))
    assert folder.exit_code == 2, folder.output
    assert "Error: fastq is a folder; `nerd create samples` takes a sample sheet or a create config." \
        in folder.stderr
    assert "hint: Build a sheet from its FASTQ names with `nerd samples infer" in folder.stderr


# ---------------------------------------------------------------------------
# nerd run STEP
# ---------------------------------------------------------------------------

def test_run_dry_run_shows_each_value_and_its_source(cli_runner, fit):
    root = fit["root"]
    toml = root / ".nerd" / "experiment.toml"
    toml.write_text(toml.read_text() + "\n[defaults.timecourse]\nvaltype = \"modrate\"\n")
    result = _invoke(cli_runner, root, "run", "timecourse", "--groups", GROUP, "--set", "min_points=2",
                     "--dry-run")
    assert result.exit_code == 0, result.output
    lines = [" ".join(line.split()) for line in result.stdout.splitlines()]
    assert lines[0] == "timecourse (dry run, label timecourse, as ppl_ekc): nothing was written"
    assert "run.label: timecourse (default)" in lines
    assert "timecourse.valtype: modrate (experiment default)" in lines
    assert "timecourse.min_points: 2 (flag)" in lines
    assert 'timecourse.reaction_groups: ["%s"] (flag)' % GROUP in lines
    assert "reaction_group %s: would run" % GROUP in " ".join(lines)

    as_json = _invoke(cli_runner, root, "run", "timecourse", "--groups", GROUP, "--dry-run", "--json")
    payload = json.loads(as_json.stdout)
    assert payload["status"] == "dry_run"
    assert payload["config"]["timecourse"]["reaction_groups"] == [GROUP]
    assert payload["sources"]["timecourse.reaction_groups"] == "flag"


def test_run_flags_only_records_a_result(cli_runner, fit):
    root = fit["root"]
    result = _invoke(cli_runner, root, "run", "timecourse", "--groups", GROUP, "--set", "min_points=2",
                     "--set", "rounds=[round1_free]", "--json")
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["status"] == "completed" and summary["label"] == "timecourse"
    assert summary["log_path"].endswith(".log")


def test_a_bad_set_key_is_a_did_you_mean(cli_runner, fit):
    result = _invoke(cli_runner, fit["root"], "run", "mut_count", "--missing", "--set", "paramz.n_proc=2",
                     "--dry-run")
    assert result.exit_code == 1
    assert "Run failed: mut_count: unknown key 'paramz'. Did you mean 'params'?" in result.stderr
    assert "hint: Settings are keys of the mut_count block" in result.stderr


def test_no_config_and_no_selection_lists_the_groups(cli_runner, fit):
    result = _invoke(cli_runner, fit["root"], "run", "mut_count")
    assert result.exit_code == 1
    assert "Run failed: nerd run mut_count needs a config file or a selection" in result.stderr
    assert "hint: counted: %s\n      uncounted: none\n      Run `nerd run mut_count --missing`" % GROUP \
        in result.stderr


def test_run_flag_errors(cli_runner, fit):
    root = fit["root"]
    samples = _invoke(cli_runner, root, "run", "timecourse", "--samples", "time-30")
    assert samples.exit_code == 1 and "--samples does not apply to timecourse" in samples.stderr
    uses = _invoke(cli_runner, root, "run", "timecourse", "--missing", "--uses", "res_1")
    assert uses.exit_code == 1 and "A use is SUBJECT=RESULT_ID" in uses.stderr
    removed = _invoke(cli_runner, root, "run", "probe_timecourse", "--missing")
    assert removed.exit_code == 2 and "was renamed `timecourse`" in removed.stderr
    failed_json = _invoke(cli_runner, root, "run", "timecourse", "--samples", "x", "--json")
    assert json.loads(failed_json.stdout)["status"] == "failed"


# ---------------------------------------------------------------------------
# nerd results
# ---------------------------------------------------------------------------

def test_results_list_show_and_pick(cli_runner, fit):
    root = fit["root"]
    listed = _invoke(cli_runner, root, "results", "list")
    assert listed.exit_code == 0, listed.output
    header, *rows = listed.stdout.splitlines()
    assert header.split() == ["RESULT", "STEP", "SUBJECT", "PERSON", "VERSION", "STATUS", "PICK", "CREATED"]
    assert [row.split()[2] for row in rows] == ["control", "time-30", "time-60"]
    as_json = json.loads(_invoke(cli_runner, root, "results", "list", "--sample", "time-30", "--json").stdout)
    (row,) = as_json["results"]
    result_id = row["result_id"]
    assert row["step"] == "mut_count" and row["person"] == "ekc"
    assert _invoke(cli_runner, root, "results", "list", "--person", "smf").stdout.strip() == "No results match."

    shown = _invoke(cli_runner, root, "results", "show", result_id)
    assert shown.exit_code == 0, shown.output
    assert shown.stdout.startswith("Result %s · mut_count" % result_id)
    assert "Subject   sample time-30" in shown.stdout and "Task       none recorded" in shown.stdout
    assert json.loads(_invoke(cli_runner, root, "results", "show", result_id, "--json").stdout)["uses"]

    picked = _invoke(cli_runner, root, "results", "pick", result_id)
    assert picked.exit_code == 0, picked.output
    assert picked.stdout.strip() == "picked %s (mut_count time-30 v1)" % result_id
    rejected = json.loads(_invoke(cli_runner, root, "results", "reject", result_id, "--json").stdout)
    assert rejected["results"][0]["pick"] == "rejected"
    assert "unpicked" in _invoke(cli_runner, root, "results", "unpick", result_id).stdout


def test_results_pick_of_someone_elses_result_fails(cli_runner, fit):
    as_person("smf")
    result_id = fit["counts"]["time-30"]
    result = _invoke(cli_runner, fit["root"], "results", "pick", result_id)
    assert result.exit_code == 1
    assert ("Pick failed: %s is ekc's result; only ekc can pick, reject or unpick it (you are smf)." % result_id
            in result.stderr)
    assert "hint: Pick your own results; `nerd results list --person smf` lists them." in result.stderr


def test_results_ids_are_checked(cli_runner, fit):
    bad = _invoke(cli_runner, fit["root"], "results", "pick", "tsk_123")
    assert bad.exit_code == 2 and "'tsk_123' is not a result ID" in bad.stderr
    missing = _invoke(cli_runner, fit["root"], "results", "show", "res_nope")
    assert missing.exit_code == 1 and "Show failed: There is no result res_nope in this experiment." in missing.stderr
