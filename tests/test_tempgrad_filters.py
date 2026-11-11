"""A tempgrad filter naming something absent must fail, not widen the fit."""

import pytest

from nerd.db import api as db_api
from nerd.pipeline.tasks.base import TaskContext
from nerd.pipeline.tasks.tempgrad_fit import TempgradFitTask


@pytest.fixture
def ctx(tmp_path):
    conn = db_api.connect(tmp_path / "nerd.sqlite")
    db_api.init_schema(conn)
    conn.execute(
        "INSERT INTO meta_buffers (name, pH, composition, disp_name) VALUES (?, ?, ?, ?)",
        ("Schwalbe_bistris", 6.5, "150 mM bis-tris", "pH6.5_A"),
    )
    conn.execute(
        "INSERT INTO meta_constructs (family, name, version, sequence, disp_name) "
        "VALUES (?, ?, ?, ?, ?)",
        ("Salm_4U_thermometer", "WT", "2", "ACGU", "4U_wt"),
    )
    conn.commit()
    yield TaskContext(
        db=conn, backend="local", workdir=tmp_path, threads=1, mem_gb=1,
        time="00:10:00", label="tempgrad", output_dir=str(tmp_path),
    )
    conn.close()


def test_known_names_resolve_by_name_or_display_name(ctx):
    assert TempgradFitTask._resolve_buffer_ids(ctx.db, "schwalbe_bistris") == [1]
    assert TempgradFitTask._resolve_buffer_ids(ctx.db, ["pH6.5_A"]) == [1]
    assert TempgradFitTask._resolve_construct_ids(ctx.db, "4u_WT") == [1]
    assert TempgradFitTask._resolve_buffer_ids(ctx.db, None) is None


@pytest.mark.parametrize("resolver, kind, known", [
    (TempgradFitTask._resolve_buffer_ids, "buffer", "pH6.5_A"),
    (TempgradFitTask._resolve_construct_ids, "construct", "4U_wt"),
])
def test_unknown_probe_filter_name_is_rejected(ctx, resolver, kind, known):
    with pytest.raises(ValueError) as excinfo:
        resolver(ctx.db, ["NOPE"])

    message = str(excinfo.value)
    assert "filter '%s'" % kind in message
    assert "'NOPE'" in message
    assert known in message


def test_one_unknown_name_in_a_list_is_rejected(ctx):
    with pytest.raises(ValueError, match="'NOPE'"):
        TempgradFitTask._resolve_buffer_ids(ctx.db, ["pH6.5_A", "NOPE"])


def test_unknown_buffer_in_nmr_arrhenius_filters_is_rejected(ctx):
    inputs = {
        "data_source": "nmr",
        "filters": {"reaction_type": "deg", "buffer": "NOPE", "species": "dms"},
    }

    with pytest.raises(ValueError) as excinfo:
        TempgradFitTask()._series_from_db_arrhenius(ctx, inputs)

    message = str(excinfo.value)
    assert "filter 'buffer'" in message
    assert "'NOPE'" in message
    assert "Schwalbe_bistris" in message
