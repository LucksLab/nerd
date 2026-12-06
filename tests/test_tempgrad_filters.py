"""A tempgrad filter naming something absent must fail, not widen the fit.

The demo's inputs: construct WT (disp_name 4U_wt), buffer Schwalbe_bistris
(pH6.5_A), probe dms, eleven time-axis groups and the NMR deg reactions.
"""

import pytest

from nerd.errors import SelectionError
from tests.helpers_workflows import config, demo_project, run, unit_labels


@pytest.fixture
def project(tmp_path, monkeypatch):
    return demo_project(tmp_path, monkeypatch, nmr=True)


def _dry(root, data_source="timecourse", **filters):
    cfg = config("tempgrad", {"data_source": data_source, "mode": "arrhenius", "filters": filters})
    return run(root, "tempgrad", cfg, dry_run=True)


def test_known_names_resolve_by_name_display_name_or_id(tmp_path, monkeypatch):
    root = demo_project(tmp_path, monkeypatch, counted=["70_3", "75_3"])
    fitted = run(root, "timecourse", config("timecourse", {"reaction_groups": ["70_3", "75_3"]}), name="fitted.yaml")
    assert fitted.status == "completed", fitted.summary.failures

    for filters in ({"construct": "4U_wt", "buffer": "pH6.5_A", "probe": "dms"},
                    {"construct": ["WT"], "buffer": "Schwalbe_bistris", "probe": "prb_dms"},
                    {"construct": "wt", "buffer": "schwalbe_bistris", "probe": "DMS"}):  # case ignored
        (label,) = unit_labels(_dry(root, **filters))
        assert label.startswith("timecourse|4U_wt=con_") and label.endswith("|70,75C")
    # A known name that matches no group narrows the selection to nothing.
    with pytest.raises(SelectionError, match="tempgrad selected no series"):
        _dry(root, probe="etoh")


@pytest.mark.parametrize("kind", ["buffer", "construct", "probe"])
def test_an_unknown_filter_name_is_rejected(project, kind):
    with pytest.raises(SelectionError, match="No %s 'NOPE' in the inputs" % kind) as excinfo:
        _dry(project, **{kind: "NOPE"})
    assert excinfo.value.hint.startswith("Known %ss: " % kind)


def test_a_misspelt_buffer_names_the_closest(project):
    with pytest.raises(SelectionError, match="Did you mean 'Schwalbe_bistris'") as excinfo:
        _dry(project, buffer="Schwalbe_bistro")
    assert excinfo.value.hint == "Known buffers: Schwalbe_bistris."


def test_one_unknown_name_in_a_list_is_rejected(project):
    with pytest.raises(SelectionError, match="No construct 'NOPE'"):
        _dry(project, construct=["4U_wt", "NOPE"])


def test_an_unknown_buffer_in_nmr_filters_is_rejected(project):
    with pytest.raises(SelectionError, match="No buffer 'NOPE'"):
        _dry(project, data_source="nmr", reaction_type="deg", buffer="NOPE")
