from pathlib import Path

import pytest
import yaml

from nerd.db import api as db_api
from nerd.utils.config import ConfigPathError, load_config
from nerd.pipeline.tasks.base import TaskContext
from nerd.pipeline.tasks.nmr_create import NmrCreateTask


def make_ctx(tmp_path: Path, label: str = "NMR_Create") -> tuple[TaskContext, Path]:
    db_file = tmp_path / "nmr.sqlite"
    conn = db_api.connect(db_file)
    db_api.init_schema(conn)

    output_dir = tmp_path / "out"
    label_dir = output_dir / label
    label_dir.mkdir(parents=True, exist_ok=True)

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = TaskContext(
        db=conn,
        backend="local",
        workdir=run_dir,
        threads=1,
        mem_gb=1,
        time="00:10:00",
        label=label,
        output_dir=str(output_dir),
    )
    return ctx, label_dir


def seed_buffer(ctx: TaskContext) -> int:
    buffer_id = db_api.upsert_buffer(
        ctx.db,
        {
            "name": "Schwalbe_bistris",
            "pH": 6.5,
            "composition": "150 mM bis-tris, 15 mM phosphate, 25 mM KCl",
            "disp_name": "Schwalbe_bistris_pH6.5",
        },
    )
    assert buffer_id is not None
    return buffer_id


def write_config(directory: Path, cfg: dict) -> dict:
    """Write cfg as YAML in ``directory`` and load it, as ``nerd run`` would."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "nmr_create.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return load_config(path)


def test_nmr_create_ingests_reaction(tmp_path):
    ctx, label_dir = make_ctx(tmp_path)
    seed_buffer(ctx)

    # The trace path resolves against the config file's directory, not the
    # output or label directory.
    config_dir = tmp_path / "configs"
    trace_path = config_dir / "traces" / "deg_trace.csv"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text("time,peak_integral\n0,1.0\n10,0.8\n")

    task = NmrCreateTask()
    cfg = {
        "run": {
            "label": ctx.label,
            "output_dir": ctx.output_dir,
        },
        "nmr_create": {
            "reactions": [
                {
                    "reaction_type": "deg",
                    "temperature": 25,
                    "replicate": 1,
                    "num_scans": 16,
                    "time_per_read": 2.0,
                    "total_kinetic_reads": 64,
                    "total_kinetic_time": 1280,
                    "probe": "dms",
                    "probe_conc": 0.015,
                    "probe_solvent": "etoh",
                    "substrate": "none",
                    "substrate_conc": 0.0,
                    "buffer": "Schwalbe_bistris_pH6.5",
                    "nmr_machine": "Ascend600",
                    "kinetic_data_dir": "runs/deg_25C_rep1",
                    "trace_files": {
                        "decay_trace": "traces/deg_trace.csv",
                    },
                }
            ]
        },
    }

    inputs, _ = task.prepare(write_config(config_dir, cfg))
    task.consume_outputs(ctx, inputs, {}, ctx.workdir, task_id=None)

    row = ctx.db.execute(
        "SELECT reaction_type, buffer_id, kinetic_data_dir FROM nmr_reactions"
    ).fetchone()
    assert row is not None
    assert row["reaction_type"] == "deg"
    assert row["kinetic_data_dir"] == str((config_dir / "runs/deg_25C_rep1").resolve())

    trace_row = ctx.db.execute(
        "SELECT role, path FROM nmr_trace_files"
    ).fetchone()
    assert trace_row is not None
    assert trace_row["role"] == "decay_trace"
    # The database stores the resolved absolute path.
    assert trace_row["path"] == str(trace_path.resolve())


@pytest.mark.parametrize("form", ["string", "mapping"])
def test_nmr_create_resolves_both_trace_forms_against_config(tmp_path, form):
    ctx, _ = make_ctx(tmp_path)
    seed_buffer(ctx)
    config_dir = tmp_path / "project" / "configs"
    data = tmp_path / "project" / "data" / "trace.csv"
    data.parent.mkdir(parents=True)
    data.write_text("time,peak_integral\n0,1.0\n10,0.8\n")
    written = "../data/trace.csv"
    trace = written if form == "string" else {"path": written, "species": "dms"}
    reaction = _reaction("runs/one", "unused")
    reaction["trace_files"] = {"decay_trace": trace}
    cfg = {"run": {"label": ctx.label, "output_dir": ctx.output_dir},
           "nmr_create": {"reactions": [reaction]}}

    task = NmrCreateTask()
    inputs, _ = task.prepare(write_config(config_dir, cfg))
    task.consume_outputs(ctx, inputs, {}, ctx.workdir, task_id=None)

    stored = ctx.db.execute("SELECT path, species FROM nmr_trace_files").fetchone()
    assert stored["path"] == str(data.resolve())
    assert stored["species"] == (None if form == "string" else "dms")


def test_nmr_create_missing_trace_names_written_value_origin_and_absolute(tmp_path):
    ctx, _ = make_ctx(tmp_path)
    seed_buffer(ctx)
    config_dir = tmp_path / "configs"
    cfg = {"run": {"label": ctx.label, "output_dir": ctx.output_dir},
           "nmr_create": {"reactions": [_reaction("runs/x", "traces/absent.csv")]}}
    loaded = write_config(config_dir, cfg)
    task = NmrCreateTask()
    inputs, _ = task.prepare(loaded)

    with pytest.raises(ValueError) as excinfo:
        task.consume_outputs(ctx, inputs, {}, ctx.workdir, task_id=None)

    message = str(excinfo.value)
    assert "'traces/absent.csv'" in message
    assert str(loaded.source_path) in message
    assert str((config_dir / "traces" / "absent.csv").resolve()) in message


def test_search_roots_config_is_rejected(tmp_path):
    config = tmp_path / "old.yaml"
    config.write_text(
        "run:\n  label: old\nnmr_create:\n  search_roots:\n    - ../demo_data\n"
        "  reactions: []\n"
    )
    with pytest.raises(ConfigPathError, match="search_roots is no longer supported") as excinfo:
        load_config(config)
    assert "nmr_create.search_roots" in str(excinfo.value)
    assert str(config.resolve()) in str(excinfo.value)


def test_nmr_create_missing_buffer_raises(tmp_path):
    ctx, _ = make_ctx(tmp_path)

    task = NmrCreateTask()
    cfg = {
        "run": {"label": ctx.label, "output_dir": ctx.output_dir},
        "nmr_create": {
            "reactions": [
                {
                    "reaction_type": "deg",
                    "temperature": 25,
                    "replicate": 1,
                    "num_scans": 16,
                    "time_per_read": 2.0,
                    "total_kinetic_reads": 64,
                    "total_kinetic_time": 1280,
                    "probe": "dms",
                    "probe_conc": 0.015,
                    "probe_solvent": "etoh",
                    "substrate": "none",
                    "substrate_conc": 0.0,
                    "buffer": "UnknownBuffer",
                    "nmr_machine": "Ascend600",
                    "kinetic_data_dir": "runs/deg_missing_buffer",
                }
            ]
        },
    }

    inputs, _ = task.prepare(cfg)

    with pytest.raises(ValueError, match="Buffer 'UnknownBuffer' not found"):
        task.consume_outputs(ctx, inputs, {}, ctx.workdir, task_id=None)


def _reaction(kinetic_dir: str, trace: str, buffer: str = "Schwalbe_bistris_pH6.5") -> dict:
    return {
        "reaction_type": "deg",
        "temperature": 25,
        "replicate": 1,
        "num_scans": 16,
        "time_per_read": 2.0,
        "total_kinetic_reads": 64,
        "total_kinetic_time": 1280,
        "probe": "dms",
        "probe_conc": 0.015,
        "probe_solvent": "etoh",
        "substrate": "none",
        "substrate_conc": 0.0,
        "buffer": buffer,
        "nmr_machine": "Ascend600",
        "kinetic_data_dir": kinetic_dir,
        "trace_files": {"decay_trace": trace},
    }


def test_nmr_create_writes_nothing_when_any_reaction_is_invalid(tmp_path):
    ctx, label_dir = make_ctx(tmp_path)
    seed_buffer(ctx)
    good_trace = label_dir / "traces" / "good.csv"
    good_trace.parent.mkdir(parents=True, exist_ok=True)
    good_trace.write_text("time,peak_integral\n0,1.0\n10,0.8\n")

    task = NmrCreateTask()
    cfg = {
        "run": {"label": ctx.label, "output_dir": ctx.output_dir},
        "nmr_create": {
            "reactions": [
                _reaction("runs/good", "traces/good.csv"),
                _reaction("runs/missing_trace", "traces/absent.csv"),
                _reaction("runs/missing_buffer", "traces/good.csv", buffer="UnknownBuffer"),
            ]
        },
    }
    inputs, _ = task.prepare(write_config(label_dir, cfg))

    with pytest.raises(ValueError) as excinfo:
        task.consume_outputs(ctx, inputs, {}, ctx.workdir, task_id=None)

    message = str(excinfo.value)
    assert "imported nothing because 2 problem(s)" in message
    assert "runs/missing_trace" in message and "traces/absent.csv" in message
    assert "Buffer 'UnknownBuffer' not found" in message
    assert ctx.db.execute("SELECT COUNT(*) FROM nmr_reactions").fetchone()[0] == 0
    assert ctx.db.execute("SELECT COUNT(*) FROM nmr_trace_files").fetchone()[0] == 0
