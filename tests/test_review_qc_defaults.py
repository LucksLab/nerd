"""The review checks' packaged thresholds (D4): lab init writes them, resolution names the source."""

import tomllib

from nerd import qc
from nerd.settings.lab import init_lab, load_lab
from nerd.settings.resolve import Layer, Settings


def test_review_checks_are_in_the_catalog_with_defaults():
    for workflow, checks in qc.REVIEW_CHECKS.items():
        for check in checks:
            assert check in qc.CHECKS[workflow]
            assert qc.default_levels(workflow, check)
    assert qc.default_levels("timecourse", "residual_outlier_sd") == {"warn": 3.0}
    assert qc.default_levels("timecourse", "r2_median") == {}


def test_lab_init_writes_the_defaults_with_a_placeholder_comment(tmp_path):
    lab = init_lab(tmp_path / "lab", name="Lucks Lab", created_by="ppl_ekc")
    text = lab.path.read_text()
    assert tomllib.loads(text)["qc"] == qc.DEFAULTS
    assert lab.qc == qc.DEFAULTS
    placeholder = text.index("Placeholder: 3 residual SDs")
    assert placeholder < text.index("[qc.timecourse.residual_outlier_sd]")
    assert load_lab(lab.path).qc["timecourse"]["global_chi2_red"] == {"warn": 1.5}


def test_threshold_source_is_default_lab_or_experiment(tmp_path):
    bare = Settings(project=Layer("experiment", "experiment.toml", {}))
    assert bare.qc_levels("timecourse", "kdeg_ci95_rel") == ({"warn": 0.3}, "default", "nerd")
    where = bare.where("qc.timecourse.kdeg_ci95_rel.warn")
    assert (where.value, where.source) == (0.3, "default")

    lab = init_lab(tmp_path / "lab", name="Lucks Lab")
    lab_path = lab.path
    edited = lab_path.read_text().replace("[qc.timecourse.kdeg_ci95_rel]\nwarn = 0.3",
                                          "[qc.timecourse.kdeg_ci95_rel]\nwarn = 0.25")
    lab_path.write_text(edited)
    with_lab = Settings(project=Layer("experiment", "experiment.toml", {}), lab=load_lab(lab_path))
    levels, source, origin = with_lab.qc_levels("timecourse", "kdeg_ci95_rel")
    assert (levels, source, origin) == ({"warn": 0.25}, "lab", str(lab_path))

    project = Layer("experiment", "experiment.toml",
                    {"qc": {"timecourse": {"kdeg_ci95_rel": {"warn": 0.5, "fail": 1.0}}}})
    both = Settings(project=project, lab=load_lab(lab_path))
    assert both.qc_levels("timecourse", "kdeg_ci95_rel") == ({"warn": 0.5, "fail": 1.0}, "experiment",
                                                             "experiment.toml")
    assert both.qc_levels("timecourse", "global_chi2_red")[1] == "lab"
