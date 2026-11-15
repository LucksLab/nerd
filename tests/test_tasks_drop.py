"""drop changes only the listed samples unless replace_selection is set."""

import pytest

from nerd.db import api as db_api
from nerd.pipeline.tasks.drop import DropTask


@pytest.fixture
def conn(tmp_path):
    connection = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(connection)
    connection.execute(
        "INSERT INTO sequencing_runs (id, run_name, date, sequencer, run_manager) "
        "VALUES (1, 'run', '2026-01-01', 'miseq', 'me')"
    )
    for name, flag in (("s1", 0), ("s2", 0), ("s3", 1), ("s4", 1)):
        connection.execute(
            "INSERT INTO sequencing_samples (seqrun_id, sample_name, fq_dir, r1_file, r2_file, to_drop) "
            "VALUES (1, ?, '/fq', 'r1.fq', 'r2.fq', ?)", (name, flag),
        )
    connection.commit()
    yield connection
    connection.close()


def _cfg(tmp_path, **drop):
    return {
        "run": {"label": "drop", "output_dir": str(tmp_path / "output"), "backend": "local"},
        "drop": drop,
    }


def _flags(conn):
    return {row["sample_name"]: row["to_drop"] for row in conn.execute(
        "SELECT sample_name, to_drop FROM sequencing_samples ORDER BY sample_name"
    )}


def test_drop_changes_only_listed_samples_by_default(conn, tmp_path):
    summary = DropTask().exec(conn, _cfg(tmp_path, samples=["s1"]))

    # s3 and s4 were dropped earlier and stay dropped.
    assert _flags(conn) == {"s1": 1, "s2": 0, "s3": 1, "s4": 1}
    assert summary.counts["changed"] == 1
    assert summary.counts["reset"] == 0
    assert summary.metrics["replacement_mode"] is False


def test_drop_undrop_listed_sample_leaves_others(conn, tmp_path):
    DropTask().exec(conn, _cfg(tmp_path, samples=["s3"], to_drop=0))

    assert _flags(conn) == {"s1": 0, "s2": 0, "s3": 0, "s4": 1}


def test_drop_replace_selection_resets_unlisted_samples(conn, tmp_path):
    summary = DropTask().exec(conn, _cfg(tmp_path, samples=["s1"], replace_selection=True))

    assert _flags(conn) == {"s1": 1, "s2": 0, "s3": 0, "s4": 0}
    assert summary.counts["reset"] == 2
    assert summary.metrics["replacement_mode"] is True
    run_dir = next((tmp_path / "output").rglob("drop_summary.txt")).parent
    assert "Samples changed to to_drop=0 (not listed): 2" in (run_dir / "drop_summary.txt").read_text()
    assert (run_dir / "samples_marked_to_keep.txt").read_text().split() == ["s3", "s4"]


@pytest.mark.parametrize("policy", ["warn", "ignore"])
def test_drop_missing_samples_are_reported_not_fatal(conn, tmp_path, policy):
    summary = DropTask().exec(conn, _cfg(tmp_path, samples=["s1", "ghost"], on_missing=policy))

    assert _flags(conn)["s1"] == 1
    assert summary.counts["missing"] == 1
    run_dir = next((tmp_path / "output").rglob("samples_not_found.txt")).parent
    assert (run_dir / "samples_not_found.txt").read_text().split() == ["ghost"]


def test_drop_missing_samples_error_policy_fails_task(conn, tmp_path):
    with pytest.raises(RuntimeError, match="1 sample\\(s\\) not found"):
        DropTask().exec(conn, _cfg(tmp_path, samples=["s1", "ghost"], on_missing="error"))

    state = conn.execute("SELECT state FROM core_tasks WHERE task_name='drop'").fetchone()["state"]
    assert state == "failed"
    # The sample that was found is not changed either.
    assert _flags(conn) == {"s1": 0, "s2": 0, "s3": 1, "s4": 1}


def test_drop_error_policy_with_replace_selection_writes_nothing(conn, tmp_path):
    with pytest.raises(RuntimeError, match="No samples were changed"):
        DropTask().exec(conn, _cfg(
            tmp_path, samples=["s1", "ghost"], on_missing="error", replace_selection=True,
        ))
    assert _flags(conn) == {"s1": 0, "s2": 0, "s3": 1, "s4": 1}


def test_drop_rejects_unknown_missing_policy(tmp_path):
    with pytest.raises(ValueError, match="on_missing"):
        DropTask().prepare(_cfg(tmp_path, samples=["s1"], on_missing="explode"))
