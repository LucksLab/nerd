"""S6: a mut_count result's read and alignment metrics, from the counting tool's log.

``tests/data/shapemapper`` holds a real ShapeMapper 2.2.0 log (DMS mode,
amplicon, a modified sample only) from a fourU A8C run, kept from nerd 0.1's
test data. Its BBMerge and bowtie2 boxes are the text the parser reads.
"""

from __future__ import annotations

import shutil
import sqlite3
import statistics
from pathlib import Path

import pytest

from nerd.pipeline.plugins.mutcount import outputs
from nerd.steps import mut_count as mc
from nerd.store import dictionary, schema
from nerd.store.connect import open_store

from tests.steps_helpers import Project, write_profile

LOG = Path(__file__).parent / "data" / "shapemapper" / "035-EKC-A8C-75c-b-5-p_shapemapper_log.txt"
#: ShapeMapper 2 reports these in its log; the profile gives the two medians; counted_reads is never reported.
FROM_LOG = {"read_pairs", "merged_pct", "merged_mean_len", "too_short", "not_merged", "aligned_pct",
            "aligned_once_pct", "aligned_multi_pct", "not_aligned_pct"}


def test_metrics_come_from_the_real_shapemapper_log():
    metrics = outputs.alignment_metrics(LOG.read_text())
    assert set(metrics) == FROM_LOG
    # BBMerge: Pairs 233024, Joined 36252 (15.557%), Ambiguous 196772, No Solution 0, Too Short 0, Avg Insert 106.0.
    assert metrics["read_pairs"] == (233024.0, "pairs")
    assert metrics["merged_pct"] == (15.557, "%")
    assert metrics["merged_mean_len"] == (106.0, "nt")
    assert metrics["too_short"] == (0.0, "pairs")
    assert metrics["not_merged"] == (196772.0, "pairs")
    # bowtie2: the printed overall rate, and the same reads (2 x 196772 mates + 36252 merged) split by outcome.
    assert metrics["aligned_pct"] == (57.03, "%")
    total = 2 * 196772 + 36252
    assert metrics["aligned_once_pct"][0] == pytest.approx(100.0 * (2 * 16061 + 176897 + 36106) / total)
    assert metrics["aligned_multi_pct"][0] == pytest.approx(100.0 * (2 * 1 + 6) / total)
    assert metrics["not_aligned_pct"][0] == pytest.approx(100.0 * (184517 + 146) / total)
    assert metrics["aligned_once_pct"][0] + metrics["aligned_multi_pct"][0] == pytest.approx(57.03, abs=0.01)
    # Every name and unit is the store's vocabulary.
    for name, (_, units) in metrics.items():
        assert dictionary.MUT_COUNT_METRICS[name][0] == units


def test_the_last_run_of_an_appended_log_wins():
    text = LOG.read_text()
    earlier = text.replace("Pairs:               \t233024", "Pairs:               \t1000")
    metrics = outputs.alignment_metrics(earlier + "\n" + text)
    assert metrics["read_pairs"][0] == 233024.0
    assert outputs.alignment_metrics(text + "\n" + earlier)["read_pairs"][0] == 1000.0


def test_summaries_outside_shapemapper_boxes_are_read_too():
    # The same BBMerge and bowtie2 lines, as the tools print them without ShapeMapper's boxes.
    boxed = outputs.shapemapper_messages(outputs.last_run_lines(LOG.read_text()))
    plain = "\n".join(line for component, _, body in boxed if component in ("Merger", "BowtieAligner")
                      for line in body)
    assert outputs.alignment_metrics(plain) == outputs.alignment_metrics(LOG.read_text())


def test_a_log_without_summaries_gives_no_metrics():
    assert outputs.alignment_metrics("Started ShapeMapper v2.2.0 at 2023-06-21 10:18:27\nnothing else\n") == {}
    assert outputs.alignment_metrics("") == {}


def test_profile_medians():
    metrics = outputs.profile_metrics([10, 30, 20], [0.1, None, float("nan"), 0.3])
    assert metrics == {"median_depth": (20.0, "reads"), "median_mutation_rate": (pytest.approx(0.2), "dimensionless")}
    assert outputs.profile_metrics([], []) == {}


def _recorded_metrics(project: Project, tmp_path: Path, *, with_log: bool):
    fq_dir = project.root / "fastq"
    fq_dir.mkdir(parents=True, exist_ok=True)
    project.add_sample("sm_t600", construct=project.tiny, time_s=600.0, fq_dir=fq_dir)
    with project.workspace() as ws:
        (unit,) = mc.select_mut_count(ws, samples=["sm_t600"])
        sample_dir = tmp_path / "run" / "artifacts" / "sm_t600"
        bases = [nt["base"] for nt in unit.data.nucleotides]
        rates = [0.01 * (i + 1) for i in range(len(bases))]
        rates[2] = None
        write_profile(sample_dir, "sm_t600", bases, rates, depth=4000)
        if with_log:
            # ShapeMapper writes its log in the job's working directory, the run directory.
            shutil.copy(LOG, tmp_path / "run" / "sm_t600_shapemapper_log.txt")
        rec = mc.record_mut_count(ws, unit, sample_dir, run_dir=tmp_path / "run")
        conn = ws.results.connection_of("ekc")
        rows = {r[0]: (r[1], r[2]) for r in conn.execute(
            "SELECT name, value, units FROM mut_count_metrics WHERE result_id = ?", (rec.result_id,))}
    return rec, rows, rates


def test_recording_a_result_stores_its_metrics(tmp_path):
    project = Project(tmp_path / "proj")
    try:
        rec, rows, rates = _recorded_metrics(project, tmp_path, with_log=True)
    finally:
        project.close()
    assert rec.status == "completed"
    assert set(rows) == FROM_LOG | {"median_depth", "median_mutation_rate"}
    assert "counted_reads" not in rows
    assert rows["read_pairs"] == (233024.0, "pairs")
    assert rows["median_depth"] == (4000.0, "reads")
    assert rows["median_mutation_rate"] == (pytest.approx(statistics.median(r for r in rates if r is not None)),
                                            "dimensionless")


def test_without_a_log_only_the_profile_metrics_are_stored(tmp_path):
    project = Project(tmp_path / "proj")
    try:
        _, rows, _ = _recorded_metrics(project, tmp_path, with_log=False)
    finally:
        project.close()
    assert set(rows) == {"median_depth", "median_mutation_rate"}


@pytest.mark.parametrize("role", ["results", "inputs"])
def test_a_store_made_before_the_table_gets_it_on_its_next_write(tmp_path, role):
    path = tmp_path / ("%s.sqlite" % role)
    open_store(path, role, create=True, owner="ekc", project_uuid="exp_" + "1" * 32).close()
    # An earlier 0.3 development build: no mut_count_metrics, no guards on it, an older fingerprint.
    raw = sqlite3.connect(path)
    with raw:
        for (name,) in raw.execute("SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = "
                                   "'mut_count_metrics'").fetchall():
            raw.execute("DROP TRIGGER %s" % name)
        raw.execute("DROP TABLE mut_count_metrics")
        raw.execute("UPDATE nerd_meta SET value = 'old' WHERE key = 'derived_fingerprint'")
    raw.close()

    reader = open_store(path, role, read_only=True)
    assert schema.missing_tables(reader) == ("mut_count_metrics",)  # a reader changes nothing
    reader.close()
    writer = open_store(path, role, owner="ekc")
    try:
        assert schema.missing_tables(writer) == ()
        if role == "inputs":  # the guards cover the new table too
            with pytest.raises(sqlite3.IntegrityError, match="mut_count_metrics cannot be written"):
                with writer:
                    writer.execute("INSERT INTO mut_count_metrics VALUES ('res_x', 'read_pairs', 1, 'pairs')")
    finally:
        writer.close()
