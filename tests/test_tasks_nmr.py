"""The nmr_kinetic_fit task on imported NMR reactions: what an adduction plugin is given, and what it records.

Degradation fits run end to end in tests/test_steps_nmr_kinetic_fit.py and
tests/test_tasks_store_e2e.py; here the plugin is a stub, so the test can
see the request it receives.
"""

from __future__ import annotations

import pytest

from nerd.errors import ConfigError, SelectionError
from nerd.pipeline.plugins.nmr_fit_kinetics import FitResult
from nerd.tasks import service
from tests.helpers_workflows import config, new_project, query, run
from tests.tasks_store_helpers import DEMO_CONFIGS, results_file


@pytest.fixture
def adduction(tmp_path):
    """The demo's buffer and its NTP adduction reactions, imported without a lab.

    Of its 7 ATP reactions, 6 have a peak trace of species ATP_C8 (one is ATP_C6); 4 are GTP, none GTP_C9.
    """
    root = new_project(tmp_path)
    for name in ("create_meta.yaml", "create_nmr_add_samples.yaml"):
        outcome = service.run_task("create", DEMO_CONFIGS / name, project=root, person="ekc")
        assert outcome.status in ("completed", "completed_with_warnings"), outcome.summary.failures[:3]
    return root


def test_an_adduction_fit_is_given_the_substrate_and_peak_species(adduction, monkeypatch):
    requests = []

    class StubPlugin:
        def fit(self, request):
            requests.append(request)
            return FitResult(k_value=1.1, k_error=0.1, r2=0.99, chisq=0.01)

    monkeypatch.setattr("nerd.steps.nmr_kinetic_fit.load_nmr_fit_plugin", lambda name, **options: StubPlugin())

    outcome = run(adduction, "nmr_kinetic_fit", config("nmr_kinetic_fit", {
        "fit_type": "adduction", "species": ["ATP_C8"]}))

    assert outcome.status in ("completed", "completed_with_warnings"), outcome.summary.failures
    assert len(requests) == 6
    for request in requests:
        meta = request.metadata
        assert (meta["substrate"], meta["species"], meta["probe"]) == ("ATP", "ATP_C8", "dms")
        assert meta["ntp_conc"] == pytest.approx(0.0080045) and meta["dms_conc"] == pytest.approx(0.01585)
        assert meta["trace_species"] == {"peak_trace": "ATP_C8", "dms_trace": "ATP_DMS"}
        assert sorted(request.files) == ["dms_trace", "peak_trace"]
        assert all(path.is_file() for path in request.files.values())  # copied into the run folder
    fits = query(results_file(adduction), "SELECT f.plugin, f.species, p.param_numeric FROM nmr_fits f "
                                          "JOIN nmr_params p ON p.result_id = f.result_id "
                                          "AND p.fit_index = f.fit_index WHERE p.param_name = 'k_value'")
    # Without plugin:, adduction uses ode_lsq_ntp_add (degradation uses lmfit_deg).
    assert sorted(tuple(row) for row in fits) == [("ode_lsq_ntp_add", "ATP_C8", 1.1)] * 6


def test_species_and_substrate_filters_choose_the_reactions(adduction):
    dry = run(adduction, "nmr_kinetic_fit", config("nmr_kinetic_fit", {
        "fit_type": "adduction", "substrates": ["ATP"]}), dry_run=True)
    assert len(dry.plan["units"]) == 7
    dry = run(adduction, "nmr_kinetic_fit", config("nmr_kinetic_fit", {
        "fit_type": "adduction", "substrates": ["ATP", "GTP"], "species": ["ATP_C6", "GTP_C8"]}), dry_run=True)
    assert len(dry.plan["units"]) == 5
    with pytest.raises(SelectionError, match="No add NMR reactions matched the species and substrate filters"):
        run(adduction, "nmr_kinetic_fit", config("nmr_kinetic_fit", {
            "fit_type": "adduction", "species": ["GTP_C9"]}), dry_run=True)


def test_fit_type_must_be_degradation_or_adduction(adduction):
    with pytest.raises(ConfigError, match="fit_type"):
        run(adduction, "nmr_kinetic_fit", config("nmr_kinetic_fit", {"fit_type": "other"}), dry_run=True)
