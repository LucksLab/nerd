"""tempgrad probe_tc inputs default to the stored best fit per site."""

from __future__ import annotations

import math

import pytest

from nerd.pipeline.tasks.base import TaskContext
from nerd.pipeline.tasks.tempgrad_fit import TempgradFitTask
from tests.probe_seed import CONSTRAINED, FREE, fit, fresh, rates, task


@pytest.fixture
def ctx(tmp_path):
    conn = fresh(tmp_path)
    with conn:
        conn.execute("INSERT INTO probe_reaction_groups (rg_id, rg_label) VALUES (8, 'rg-eight')")
        conn.execute(
            "INSERT INTO probe_reactions "
            "(id, rg_id, s_id, construct_id, buffer_id, temperature, replicate, "
            "reaction_time, probe_concentration, probe, rt_protocol, done_by, treated) "
            "VALUES (3, 8, 2, 1, 1, 45.0, 2, 30.0, 0.1, 'DMS', 'rt', 'person', 1)"
        )
    first = task(conn)
    fit(conn, first, CONSTRAINED, 1, rates(0.4, 0.2), rg_id=7)
    fit(conn, first, CONSTRAINED, 1, rates(0.8, 0.2), rg_id=8)
    second = task(conn)  # a newer, free-only rerun of rg 7
    fit(conn, second, FREE, 1, rates(0.1, 0.1), rg_id=7)
    yield TaskContext(
        db=conn, backend="local", workdir=tmp_path, threads=1, mem_gb=1,
        time="00:10:00", label="tempgrad", output_dir=str(tmp_path),
    )
    conn.close()


def _series(ctx, filters):
    series = TempgradFitTask()._series_from_db_probe_tc(
        ctx, {"data_source": "probe_tc", "mode": "arrhenius", "filters": filters}
    )
    assert len(series) == 1
    return series[0]


def _ln_k(series):
    return sorted(round(value, 6) for value in series.y_values)


def test_default_reads_one_best_fit_per_site(ctx):
    series = _series(ctx, {})
    assert len(series.x_values) == 2
    assert _ln_k(series) == sorted(round(math.log(value), 6) for value in (0.1, 0.8))


def test_explicit_round_still_selects_that_round(ctx):
    series = _series(ctx, {"fit_kind": "round3_constrained"})
    assert _ln_k(series) == sorted(round(math.log(value), 6) for value in (0.4, 0.8))
