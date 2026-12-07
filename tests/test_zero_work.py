"""A run that selects nothing fails before it records a task, and a cache hit runs nothing.

In 0.3 an empty selection is a :class:`~nerd.errors.SelectionError` raised
by the task's ``select``, before any task row exists, so there is nothing
that could later be mistaken for a cache hit.
"""

import pytest

from nerd.cli import app
from nerd.errors import ConfigError, SelectionError
from nerd.tasks import service
from tests.helpers_tasks import add_nmr_reaction, as_person, nmr_fit_config, nmr_project, timecourse_project
from tests.tasks_store_helpers import query, results_file, write_config


def _states(root):
    path = results_file(root)
    if not path.exists():
        return []
    return [row["state"] for row in query(path, "SELECT state FROM core_tasks ORDER BY rowid")]


def test_an_empty_selection_fails_before_any_task_is_recorded(cli_runner, tmp_path):
    root, config = nmr_project(tmp_path, temperatures=())

    with pytest.raises(SelectionError, match="No deg NMR reactions in the inputs") as excinfo:
        service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")

    assert "nerd create nmr" in excinfo.value.hint
    assert _states(root) == []
    as_person("ekc")
    result = cli_runner.invoke(app, ["--experiment", str(root), "run", "nmr_kinetic_fit", str(config)])
    assert result.exit_code == 1
    assert "No deg NMR reactions in the inputs" in result.output
    assert _states(root) == []


def test_the_same_config_runs_once_its_inputs_exist(tmp_path):
    root, config = nmr_project(tmp_path, temperatures=())
    with pytest.raises(SelectionError):
        service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")

    add_nmr_reaction(root, 25)
    outcome = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")

    assert outcome.status == "completed"
    assert outcome.summary.counts["attempted"] == 1
    assert _states(root) == ["completed"]


def test_a_submit_with_an_empty_selection_fails_without_a_task(tmp_path):
    root, config = nmr_project(tmp_path, temperatures=())

    with pytest.raises(SelectionError, match="No deg NMR reactions in the inputs"):
        service.submit_task("nmr_kinetic_fit", config, project=root, person="ekc", executor="local")

    assert _states(root) == []


def test_a_cache_hit_runs_nothing_and_force_makes_a_new_version(tmp_path):
    root, config = nmr_project(tmp_path, temperatures=(25,))
    first = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")
    assert first.status == "completed"
    assert first.summary.started_at.endswith("Z") and first.summary.ended_at.endswith("Z")  # UTC

    cached = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")

    assert cached.status == "cached"
    assert cached.task_id != first.task_id
    counts = cached.summary.counts
    assert (counts["attempted"], counts["cached"]) == (0, 1)
    assert cached.summary.checks == []
    (result,) = cached.summary.metrics["results"]
    assert result["cached"] is True
    # The summary says nothing ran, how to rerun, and which task recorded the result.
    (hint,) = [w for w in cached.summary.warnings if w.code == "cached"]
    assert "Nothing ran" in hint.message and "`force: true` in the nmr_kinetic_fit block" in hint.message
    assert cached.summary.source_task_id == first.task_id

    # A dry run shows the cache hit, unless force is set.
    (unit,) = service.run_task("nmr_kinetic_fit", config, project=root, person="ekc", dry_run=True).plan["units"]
    assert unit["existing_result"] is not None
    force_config = write_config(root, "force.yaml", nmr_fit_config(force=True))
    planned = service.run_task("nmr_kinetic_fit", force_config, project=root, person="ekc", dry_run=True).plan
    assert planned["force"] is True and planned["units"][0]["existing_result"] is None

    forced = service.run_task("nmr_kinetic_fit", force_config, project=root, person="ekc")

    assert forced.status == "completed"
    assert forced.summary.counts["attempted"] == 1
    versions = query(results_file(root), "SELECT version, task_id FROM results ORDER BY version")
    assert [(row["version"], row["task_id"]) for row in versions] == [(1, first.task_id), (2, forced.task_id)]
    assert _states(root) == ["completed", "cached", "completed"]


def test_missing_only_with_every_reaction_fitted_is_an_empty_selection(tmp_path):
    root, config = nmr_project(tmp_path, temperatures=(25,))
    service.run_task("nmr_kinetic_fit", config, project=root, person="ekc")

    with pytest.raises(SelectionError, match="already has an nmr_kinetic_fit result") as excinfo:
        service.run_task("nmr_kinetic_fit", write_config(root, "missing.yaml", nmr_fit_config(missing_only=True)),
                         project=root, person="ekc")

    assert "missing_only" in excinfo.value.hint
    assert _states(root) == ["completed"]


def test_ode_fit_engine_is_refused_before_any_work(cli_runner, tmp_path):
    root, _ = timecourse_project(tmp_path)
    config = write_config(root, "ode.yaml", {"run": {"label": "tc"},
                                             "timecourse": {"engine": "ode_fit", "reaction_groups": ["warm"]}})

    with pytest.raises(ConfigError, match="'ode_fit' is not implemented yet"):
        service.run_task("timecourse", config, project=root, person="ekc")

    as_person("ekc")
    result = cli_runner.invoke(app, ["--experiment", str(root), "run", "timecourse", str(config)])
    assert result.exit_code == 1
    line = next(text for text in result.output.splitlines() if "not implemented yet" in text)
    available = line.split("available: ", 1)[1].rstrip(".").split(", ")
    assert {"python_baseline", "r_integration"} <= set(available)
    assert "ode_fit" not in available
    assert _states(root) == []
