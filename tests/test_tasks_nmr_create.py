"""nmr_create: blocks of a create config, imported by the create task (whole, or not at all).

Reactions, their trace forms, buffers and the path rule are covered in
tests/test_inputs_nmr.py; these run a YAML config through the task.
"""

from __future__ import annotations

import pytest

from nerd.utils.config import ConfigPathError, load_config
from tests.helpers_workflows import config, inputs_store, new_project, query, run

BUFFER = {"name": "Schwalbe_bistris", "pH": 6.5, "composition": "150 mM bis-tris", "disp_name": "pH6.5_A"}


def _reaction(kinetic_dir: str, trace: str, buffer: str = "pH6.5_A") -> dict:
    return {
        "reaction_type": "deg", "temperature": 25, "replicate": 1, "num_scans": 16, "time_per_read": 2.0,
        "total_kinetic_reads": 64, "total_kinetic_time": 1280, "probe": "dms", "probe_conc": 0.015,
        "probe_solvent": "etoh", "substrate": "none", "substrate_conc": 0.0, "buffer": buffer,
        "nmr_machine": "Ascend600", "kinetic_data_dir": kinetic_dir, "trace_files": {"decay_trace": trace},
    }


@pytest.fixture
def project(tmp_path):
    root = new_project(tmp_path)
    trace = root / "configs" / "traces" / "good.csv"
    trace.parent.mkdir(parents=True)
    trace.write_text("time,peak_integral\n0,1.0\n10,0.8\n")
    return root


def _cfg(*reactions):
    return config("create", {"buffers": [BUFFER]}, nmr_create={"reactions": list(reactions)})


def test_nmr_create_imports_through_the_create_task(project):
    outcome = run(project, "create", _cfg(_reaction("runs/deg_25C_rep1", "traces/good.csv")))
    assert outcome.status == "completed", outcome.summary.failures
    (row,) = query(inputs_store(project), "SELECT r.reaction_type, r.kinetic_data_dir, t.role, t.path "
                                          "FROM nmr_reactions r JOIN nmr_trace_files t ON t.nmr_reaction_id = r.id")
    # Paths resolve against the YAML (configs/) and are stored relative to the project.
    assert tuple(row) == ("deg", "experiment:configs/runs/deg_25C_rep1", "decay_trace", "experiment:configs/traces/good.csv")


def test_a_missing_trace_names_the_value_the_config_and_the_absolute_path(project):
    outcome = run(project, "create", _cfg(_reaction("runs/x", "traces/absent.csv")), dry_run=True)
    (missing,) = [item for item in outcome.plan["inputs"]["issues"] if item["code"] == "missing_file"]
    assert missing["field"] == "trace_files.decay_trace"
    assert missing["file"] == str((project / "configs" / "create.yaml").resolve())
    assert "traces/absent.csv" in missing["message"]
    assert str((project / "configs" / "traces" / "absent.csv").resolve()) in missing["message"]


def test_nmr_create_writes_nothing_when_any_reaction_is_invalid(project):
    outcome = run(project, "create", _cfg(
        _reaction("runs/good", "traces/good.csv"),
        _reaction("runs/missing_trace", "traces/absent.csv"),
        _reaction("runs/missing_buffer", "traces/good.csv", buffer="UnknownBuffer"),
    ))
    assert outcome.status == "failed"
    codes = sorted(failure.code for failure in outcome.summary.failures)
    assert codes == ["missing_file", "not_in_registry"]
    messages = " ".join(failure.message for failure in outcome.summary.failures)
    assert "traces/absent.csv" in messages and "'UnknownBuffer'" in messages
    for table in ("nmr_reactions", "nmr_trace_files", "buffers"):
        assert query(inputs_store(project), "SELECT COUNT(*) FROM %s" % table)[0][0] == 0


def test_search_roots_config_is_rejected(tmp_path):
    config_path = tmp_path / "old.yaml"
    config_path.write_text(
        "run:\n  label: old\nnmr_create:\n  search_roots:\n    - ../demo_data\n"
        "  reactions: []\n"
    )
    with pytest.raises(ConfigPathError, match="search_roots is no longer supported") as excinfo:
        load_config(config_path)
    assert "nmr_create.search_roots" in str(excinfo.value)
    assert str(config_path.resolve()) in str(excinfo.value)
