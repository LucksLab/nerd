"""The defaults a timecourse or tempgrad block gets from its options model (0.2's task.prepare).

Removed and renamed keys (group_by among them) are covered in
tests/test_specs.py::test_old_spellings_are_errors_that_name_the_replacement.
"""

from nerd.specs.workflows import parse_options
from nerd.steps import tempgrad as tg
from nerd.steps import timecourse as tc


def test_timecourse_defaults():
    options = parse_options("timecourse", {"timecourse": {
        "reaction_groups": ["11", "12"], "outliers": ["11:sample_a:15_A:modrate"]}})

    assert options.engine == tc.DEFAULT_ENGINE == "python_baseline"
    assert options.rounds is None  # the step then runs DEFAULT_ROUNDS
    assert list(tc.DEFAULT_ROUNDS) == ["round1_free", "round2_global", "round3_constrained"]
    assert options.reaction_groups == ["11", "12"]
    assert options.valtype == "modrate"
    assert (options.min_points, options.missing_only, options.force) == (3, False, False)
    # An outlier may name its reaction group first.
    assert tc._parse_outlier(options.outliers[0]) == ("11", "sample_a", 15, "A", "modrate")


def test_tempgrad_defaults():
    options = parse_options("tempgrad", {"tempgrad": {
        "mode": "arrhenius", "filters": {"construct": "test"}, "data_source": "probe_tc"}})

    assert options.source == "timecourse"  # probe_tc is 0.2's name for timecourse fits
    assert options.fit_specs() == [{"mode": "arrhenius"}]
    assert tg.DEFAULT_ENGINES["arrhenius"] == "arrhenius_python"  # what a fit without engine uses
    assert options.force is False
