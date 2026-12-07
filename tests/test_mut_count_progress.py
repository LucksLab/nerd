"""A submitted mut_count job's progress per sample, and metrics from a ShapeMapper 2.3 log.

``tests/data/shapemapper/HIV_A22G_rep2_tp1_p_shapemapper_2.3_log.txt`` is a
real log from a mut_count run on Quest (ShapeMapper 2.3.0, amplicon, a
modified sample only). ShapeMapper 2.3 indents the output boxes printed
inside a process group by two spaces, which 0.3.8 did not read: read pairs,
merging and alignment were left out of those results.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from nerd.pipeline.plugins.mutcount import outputs
from nerd.scheduler import progress
from nerd.scheduler.executors import LocalProcessExecutor, SSHSlurmExecutor
from nerd.scheduler.models import JobSpec
from nerd.scheduler.profiles import ExecutorProfile

LOG = Path(__file__).parent / "data" / "shapemapper" / "HIV_A22G_rep2_tp1_p_shapemapper_2.3_log.txt"


def test_metrics_come_from_an_indented_shapemapper_2_3_log():
    metrics = outputs.alignment_metrics(LOG.read_text())
    # BBMerge: Pairs 594579, Joined 573904 (96.523%), Ambiguous 20151, No Solution 524, Avg Insert 100.0.
    assert metrics["read_pairs"] == (594579.0, "pairs")
    assert metrics["merged_pct"] == (96.523, "%")
    assert metrics["merged_mean_len"] == (100.0, "nt")
    assert metrics["not_merged"] == (20151.0 + 524.0, "pairs")
    assert metrics["aligned_pct"] == (98.40, "%")
    assert metrics["aligned_once_pct"][0] + metrics["aligned_multi_pct"][0] == pytest.approx(98.40, abs=0.01)


@pytest.mark.parametrize("line, stage", [
    (None, "started"),
    ("Started ShapeMapper v2.3.0 at 2026-12-07 16:34:45", "started"),
    ("Running PrimerLocator at 2026-12-07 16:34:45 . . .", "started"),
    ("Running BowtieIndexBuilder at 2026-12-07 16:34:45 . . .", "started"),
    ("Running process group 4 at 2026-12-07 16:34:46 . . .", "aligning"),
    ("Running CalcProfile at 2026-12-07 16:35:09 . . .", "counting"),
    ("Running RenderMappedDepths at 2026-12-07 16:35:14 . . .", "counting"),
    ("ShapeMapper run successfully completed at 2026-12-07 16:35:16.", "counted"),
    ("ShapeMapper run failed at 2026-12-07 16:35:16.", "failed"),
])
def test_stage_from_the_last_stage_line(line, stage):
    assert outputs.shapemapper_stage(line) == stage


def test_the_stage_pattern_finds_the_last_line_of_a_real_log(tmp_path):
    executor = LocalProcessExecutor(ExecutorProfile("laptop", "local"))
    (tmp_path / "s1_shapemapper_log.txt").write_text(LOG.read_text())
    lines = executor.last_lines(JobSpec("true", tmp_path), ["s1_shapemapper_log.txt", "s2_shapemapper_log.txt"],
                                outputs.STAGE_PATTERN)
    assert set(lines) == {"s1_shapemapper_log.txt"}
    assert outputs.shapemapper_stage(lines["s1_shapemapper_log.txt"]) == "counted"


def _units(workdir: Path, labels):
    (workdir / progress.UNITS_FILE).write_text(json.dumps({"units": [
        {"label": label, "subject_id": "smp_%d" % i, "subject_kind": "sample"} for i, label in enumerate(labels)]}))


def _log_until(path: Path, marker: str) -> None:
    text = LOG.read_text()
    path.write_text(text[:text.index(marker)])


ROW = {"task_id": "tsk_1", "task_name": "mut_count", "executor_type": "ssh_slurm", "executor_profile": "quest"}


def test_each_sample_has_its_stage_while_the_job_runs(tmp_path):
    _units(tmp_path, ["s1", "s2", "s3", "s4"])
    executor = LocalProcessExecutor(ExecutorProfile("laptop", "local"))
    spec = JobSpec("true", tmp_path)
    assert progress.update(executor, spec, ROW, "queued") == "On quest: 4 queued"

    (tmp_path / "s1_shapemapper_log.txt").write_text(LOG.read_text())
    _log_until(tmp_path / "s2_shapemapper_log.txt", "Running NormProfile")
    _log_until(tmp_path / "s3_shapemapper_log.txt", "Running CalcProfile")
    message = progress.update(executor, spec, ROW, "running")
    assert message == "On quest: 1 counted, 1 counting, 1 aligning, 1 waiting"
    found = progress.read(tmp_path)
    assert [(u["label"], u["subject"], u["stage"]) for u in found["units"]] == [
        ("s1", "smp_0", "counted"), ("s2", "smp_1", "counting"), ("s3", "smp_2", "aligning"), ("s4", "smp_3", "waiting")]

    # Within MIN_INTERVAL the logs are not read again (``nerd task wait`` polls every second) ...
    (tmp_path / "s3_shapemapper_log.txt").write_text(LOG.read_text())
    assert progress.update(executor, spec, ROW, "running") == message
    # ... unless forced; and a stage never moves back.
    (tmp_path / "s2_shapemapper_log.txt").write_text("Started ShapeMapper v2.3.0 at x\n")
    progress.update(executor, spec, ROW, "running", force=True)
    stages = {u["label"]: u["stage"] for u in progress.read(tmp_path)["units"]}
    assert stages == {"s1": "counted", "s2": "counting", "s3": "counted", "s4": "waiting"}

    progress.mark(tmp_path, "fetching")
    assert {u["stage"] for u in progress.read(tmp_path)["units"]} == {"fetching"}
    progress.mark(tmp_path, "done")
    assert {u["stage"] for u in progress.read(tmp_path)["units"]} == {"done"}


def test_only_mut_count_jobs_with_units_report_progress(tmp_path):
    executor = LocalProcessExecutor(ExecutorProfile("laptop", "local"))
    spec = JobSpec("true", tmp_path)
    assert progress.update(executor, spec, ROW, "running") is None  # no .nerd-units.json
    _units(tmp_path, ["s1"])
    assert progress.update(executor, spec, {**ROW, "task_name": "timecourse"}, "running") is None
    assert progress.read(tmp_path) is None


def test_a_failed_read_keeps_the_last_progress(tmp_path):
    _units(tmp_path, ["s1"])
    executor = Mock()
    executor.last_lines.side_effect = RuntimeError("ssh: connect to host quest: timed out")
    assert progress.update(executor, JobSpec("true", tmp_path), ROW, "running") is None
    progress.update(LocalProcessExecutor(ExecutorProfile("laptop", "local")), JobSpec("true", tmp_path), ROW, "queued")
    assert progress.update(executor, JobSpec("true", tmp_path), ROW, "running", force=True) == "On quest: 1 queued"


def test_ssh_reads_every_log_in_one_call(tmp_path, monkeypatch):
    """The remote script, run here with bash in place of ssh, prints each log's last stage line."""
    executor = SSHSlurmExecutor(ExecutorProfile("quest", "ssh_slurm", {"host": "quest"}))
    run_dir = tmp_path / "remote run"
    run_dir.mkdir()
    (run_dir / "s1_shapemapper_log.txt").write_text(LOG.read_text())
    _log_until(run_dir / "s2_shapemapper_log.txt", "Running CalcProfile")
    calls = []

    def fake_remote(args):
        calls.append(args)
        return subprocess.run(list(args), text=True, capture_output=True)

    monkeypatch.setattr(executor, "_remote", fake_remote)
    spec = JobSpec("true", tmp_path / "local", remote_workdir=str(run_dir))
    files = ["s1_shapemapper_log.txt", "s2_shapemapper_log.txt", "s3_shapemapper_log.txt"]
    lines = executor.last_lines(spec, files, outputs.STAGE_PATTERN)
    assert len(calls) == 1 and calls[0][:2] == ["bash", "-c"]
    assert {name: outputs.shapemapper_stage(line) for name, line in lines.items()} == {
        "s1_shapemapper_log.txt": "counted", "s2_shapemapper_log.txt": "aligning"}


def test_a_remote_jobs_log_is_copied_while_it_runs(tmp_path):
    _units(tmp_path, ["s1"])
    executor = Mock()
    executor.last_lines.return_value = {"s1_shapemapper_log.txt": "Running process group 4 at x . . ."}
    executor.logs.return_value = "# 6 - Run shapemapper\nRunning process group 4\n"
    row = {**ROW, "scheduler_id": "5429313"}
    assert progress.update(executor, JobSpec("true", tmp_path), row, "running") == "On quest: 1 aligning"
    assert (tmp_path / progress.LOG_FILE).read_text() == "# 6 - Run shapemapper\nRunning process group 4\n"
    # Once collected, the job's own command.log is the log.
    (tmp_path / "command.log").write_text("all of it\n")
    executor.logs.return_value = "later\n"
    progress.update(executor, JobSpec("true", tmp_path), row, "running", force=True)
    assert (tmp_path / progress.LOG_FILE).read_text().startswith("# 6")


def test_a_task_lists_the_stages_from_its_run_directory(tmp_path):
    """The task's output_dir is the experiment's outputs folder; the progress is in its run_dir artifact."""
    import sqlite3

    from nerd.services import live

    run_dir = tmp_path / "outputs" / "mut_count" / "run1"
    run_dir.mkdir(parents=True)
    _units(run_dir, ["s1", "s2"])
    progress.mark(run_dir, "fetching")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE core_artifacts (task_id TEXT, kind TEXT, path TEXT)")
    conn.execute("INSERT INTO core_artifacts VALUES ('tsk_1', 'run_dir', ?)", (str(run_dir),))
    stages = live._stages(conn, ["tsk_1"], "running")
    assert [(s["label"], s["subject"], s["stage"]) for s in stages] == [("s1", "smp_0", "fetching"), ("s2", "smp_1", "fetching")]
    assert {s["stage"] for s in live._stages(conn, ["tsk_1"], "completed")} == {"done"}
    assert live._stages(conn, ["tsk_2"], "running") is None


def test_the_web_server_follows_submitted_jobs_nothing_follows(tmp_path, monkeypatch):
    """A server started after a run (or a run submitted with --detach) picks the job up again."""
    import sqlite3

    from nerd.services import launch

    store = tmp_path / "ekc.sqlite"
    conn = sqlite3.connect(store)
    conn.executescript("""
        CREATE TABLE core_tasks (id TEXT, parent_task_id TEXT, state TEXT);
        CREATE TABLE core_scheduler_attempts (task_id TEXT, executor_type TEXT);
        INSERT INTO core_tasks VALUES ('tsk_run', NULL, 'running'), ('tsk_done', NULL, 'completed'),
            ('tsk_sync', NULL, 'running'), ('tsk_child', 'tsk_run', 'running');
        INSERT INTO core_scheduler_attempts VALUES ('tsk_run', 'ssh_slurm'), ('tsk_done', 'ssh_slurm'),
            ('tsk_sync', 'synchronous'), ('tsk_child', 'ssh_slurm');
    """)
    conn.commit()
    conn.close()
    monkeypatch.setattr("nerd.steps.stores.results_path", lambda root, person: store)
    followed = []
    monkeypatch.setattr(launch, "_resume_one", lambda root, person, task_id: followed.append(task_id))
    monkeypatch.setattr(launch, "_FOLLOWED", {})
    assert launch.resume(tmp_path, "ekc") == ["tsk_run"]
    launch._FOLLOWED["tsk_run"].join(5)
    assert followed == ["tsk_run"]
