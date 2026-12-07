"""The who-and-where services behind the web API (B3c), without HTTP.

Each test reads the demo experiment of tests/helpers_api_runs.py: ekc owns
it; ekc, smf and abc have results; abc has a running task.
"""

from __future__ import annotations

import subprocess
import threading

import pytest

from nerd.errors import ConfigError
from nerd.services import who

from tests.helpers_api_runs import EXP, make_api_experiment
from tests.prompt_helpers import FakeCluster


@pytest.fixture
def experiment(tmp_path_factory, tmp_path):
    pytest.importorskip("fastapi")
    return make_api_experiment(tmp_path_factory, tmp_path)


def test_me_names_the_person_and_their_lab(experiment):
    found = who.me()
    assert found["person"] == {"id": "ppl_ekc", "netid": "ekc", "name": "E. K. C."}
    assert found["lab"] == {"name": "Test Lab", "path": str(experiment.project.lab)}
    assert found["setup_needed"] is False
    assert found["now"].endswith("Z")


def test_me_before_setup(tmp_path):
    found = who.me()
    assert found["setup_needed"] is True and found["lab"] is None and found["people"] == []
    assert found["person"]["id"].startswith("ppl_")


def test_experiments_lists_the_opened_experiment_with_counts(experiment):
    (item,) = who.experiments()["experiments"]
    assert item["id"] == EXP and item["loaded"] is True and item["problem"] is None
    assert item["owner"] == "ppl_ekc" and item["role"] == "owner" and item["kind"] == "both"
    assert item["counts"]["samples"] == len(experiment.project.samples)
    assert item["counts"]["reaction_groups"] == len(experiment.project.groups)
    assert item["counts"]["nmr_reactions"] > 0
    assert item["running_tasks"] == 1  # abc's
    assert item["last_activity"]


def test_a_missing_folder_is_listed_unloaded(experiment):
    import shutil

    shutil.rmtree(experiment.root)
    (item,) = who.experiments()["experiments"]
    assert item["loaded"] is False and "not here" in item["problem"]


def test_header_says_role_and_executors(experiment, monkeypatch):
    header = who.experiment_header(experiment.root)
    assert header["role"] == "owner" and header["default_executor"] == "local"
    assert "local" in header["executors"]
    from nerd.settings.user import update_identity

    update_identity(name="S. M. F.", netid="smf")
    assert who.experiment_header(experiment.root)["role"] == "collaborator"


def test_inputs_have_the_fixture_shapes_and_their_registry_entries(experiment):
    inputs = who.experiment_inputs(experiment.root)
    assert inputs["experiment"] == EXP and inputs["owner"] == "ppl_ekc"
    group = next(g for g in inputs["reaction_groups"] if g["label"] == "25_4")
    assert group["id"] == experiment.project.groups["25_4"] and group["varies"] == "time"
    assert set(group["fixed"]) >= {"temperature_c", "construct", "buffer", "probe"}
    sample = next(s for s in inputs["samples"] if s["id"] == group["sample_ids"][0])
    assert sample["reaction_group"] in sample["reaction_groups"]
    assert {"name", "construct", "buffer", "probe", "reaction_time_s", "treated", "r1", "r2",
            "sequencing_run", "done_by"} <= set(sample)
    assert {r["id"] for r in inputs["sequencing_runs"]} >= {s["sequencing_run"] for s in inputs["samples"]}
    registry = inputs["registry"]
    assert {c["id"] for c in registry["constructs"]} == {s["construct"] for s in inputs["samples"]}
    construct = registry["constructs"][0]
    assert construct["length_nt"] == len(construct["nucleotides"]) > 0
    assert {b["id"] for b in registry["buffers"]} >= {r["buffer"] for r in inputs["nmr_reactions"]}
    assert {p["id"] for p in registry["probes"]} >= {s["probe"] for s in inputs["samples"]}
    reaction = inputs["nmr_reactions"][0]
    assert {"id", "reaction_type", "temperature_c", "replicate", "substrate", "probe", "probe_concentration_m",
            "buffer", "nmr_machine"} <= set(reaction)


def test_step_spec_gives_defaults_and_their_sources(experiment):
    spec = who.step_spec("timecourse", root=experiment.root)
    assert spec["step"] == "timecourse" and spec["type"] == "object" and spec["experiment"] == EXP
    assert spec["schema"]["title"] == "timecourse"
    assert spec["properties"]
    assert {prop["x-source"] for prop in spec["properties"].values()} == {"nerd"}
    with pytest.raises(ConfigError):
        who.step_spec("create")


def test_step_spec_says_which_layer_set_a_default(experiment):
    path = experiment.root / ".nerd" / "experiment.toml"
    path.write_text(path.read_text() + "\n[defaults.timecourse]\nmin_points = 5\n", encoding="utf-8")
    spec = who.step_spec("timecourse", root=experiment.root)
    assert spec["properties"]["min_points"]["default"] == 5
    assert spec["properties"]["min_points"]["x-source"] == "experiment"
    assert spec["properties"]["min_points"]["x-origin"].endswith("experiment.toml")
    assert who.step_spec("timecourse")["properties"]["min_points"]["x-source"] == "nerd"


def test_lab_registry_lists_the_labs_entries_as_the_inputs_do(experiment):
    from nerd.settings import registry

    registry.add_entry(experiment.project.lab, registry.person_entry(name="S. M. F.", netid="smf"), added_by="smf")
    lab = who.lab_registry()
    assert set(lab) == {"constructs", "buffers", "additives", "probes", "people", "sequencing_runs"}
    inputs = who.experiment_inputs(experiment.root)["registry"]
    for kind in ("constructs", "buffers", "probes"):
        for item in inputs[kind]:
            assert item in lab[kind], (kind, item["id"])
    assert {p["id"] for p in lab["probes"]} == {"prb_dms", "prb_etoh"}
    assert lab["people"] == [{"id": "ppl_smf", "netid": "smf", "name": "S. M. F."}]


def test_lab_registry_without_a_lab_has_the_builtin_probes(tmp_path):
    lab = who.lab_registry()
    assert [p["id"] for p in lab["probes"]] == ["prb_dms", "prb_etoh"]
    assert lab["probes"][0] == {"id": "prb_dms", "name": "dms", "disp_name": "DMS", "solvent": "etoh"}
    assert lab["constructs"] == lab["buffers"] == lab["additives"] == lab["people"] == []


def _row(found, section, key):
    rows = next(s["rows"] for s in found["sections"] if s["section"] == section)
    return next(r for r in rows if r["key"] == key)


def test_settings_levels_say_where_each_value_comes_from(experiment):
    lab_toml = experiment.project.lab / "lab.toml"
    lab_toml.write_text(lab_toml.read_text() + "\n[defaults.timecourse]\nmin_points = 4\nvaltype = \"modrate\"\n",
                        encoding="utf-8")
    path = experiment.root / ".nerd" / "experiment.toml"
    path.write_text(path.read_text() + "\n[defaults.timecourse]\nmin_points = 5\n", encoding="utf-8")
    _quest(experiment)
    found = who.settings_levels(experiment.root)
    assert found["experiment"] == EXP and found["lab"] == str(lab_toml) and found["lab_warning"] is None
    sections = [s["section"] for s in found["sections"]]
    assert sections[:4] == ["mut_count defaults", "timecourse defaults", "tempgrad defaults",
                            "nmr_kinetic_fit defaults"]
    assert "executor quest" in sections
    assert _row(found, "timecourse defaults", "min_points") == {
        "key": "min_points", "value": 5, "source": "experiment", "origin": str(path), "overrides": "lab: 4"}
    assert _row(found, "timecourse defaults", "valtype") == {
        "key": "valtype", "value": "modrate", "source": "lab", "origin": str(lab_toml),
        "overrides": "nerd: modrate"}
    assert _row(found, "timecourse defaults", "engine") == {
        "key": "engine", "value": "python_baseline", "source": "nerd", "origin": "", "overrides": ""}
    host = _row(found, "executor quest", "host")
    assert (host["value"], host["source"], host["overrides"]) == ("quest", "experiment", "")
    lab_only = who.settings_levels()
    assert lab_only["experiment"] is None
    assert _row(lab_only, "timecourse defaults", "min_points")["source"] == "lab"


def _quest(experiment) -> None:
    path = experiment.root / ".nerd" / "experiment.toml"
    path.write_text(path.read_text() + '\n[executors.quest]\ntype = "ssh_slurm"\nhost = "quest"\n'
                    'user = "ekc"\nremote_base_dir = "/projects/b1234/ekc/nerd"\n', encoding="utf-8")


class ListingCluster(FakeCluster):
    """B2's fake cluster, which also lists the remote base folder."""

    def __init__(self, listing: str = "run_a\nrun_b\n", code: int = 0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.listing, self.code = listing, code

    def answer(self, command: str) -> subprocess.CompletedProcess:
        if command.startswith("ls -1A -- "):
            if not self.ssh_ok:
                return subprocess.CompletedProcess([], 255, "", "ekc@quest: Permission denied (publickey).")
            return subprocess.CompletedProcess([], self.code, self.listing if self.code == 0 else "",
                                               "" if self.code == 0 else "ls: cannot access: No such file")
        return super().answer(command)


def test_executor_check_connects_and_lists_the_base_folder(experiment):
    _quest(experiment)
    cluster = ListingCluster()
    found = who.check_executor("quest", root=experiment.root, runner_factory=cluster.factory)
    assert found["ok"] is True and found["host"] == "quest" and found["user"] == "ekc"
    assert found["entries"] == 2 and "/projects/b1234/ekc/nerd" in found["message"]
    assert cluster.commands() == ["ls -1A -- /projects/b1234/ekc/nerd"]
    assert found["checked_at"].endswith("Z")


def test_executor_check_reports_a_refused_connection_and_a_missing_folder(experiment):
    _quest(experiment)
    refused = who.check_executor("quest", root=experiment.root, runner_factory=ListingCluster(ssh_ok=False).factory)
    assert refused["ok"] is False and "without a prompt" in refused["message"] and "ssh quest" in refused["hint"]
    missing = who.check_executor("quest", root=experiment.root, runner_factory=ListingCluster(code=2).factory)
    assert missing["ok"] is False and "cannot list" in missing["message"]


def test_executor_check_gives_up_at_its_timeout(experiment):
    _quest(experiment)
    release = threading.Event()

    class Hanging:
        def run(self, command, timeout=60):
            release.wait(5)
            return subprocess.CompletedProcess([], 0, "", "")

    try:
        found = who.check_executor("quest", root=experiment.root, runner_factory=lambda profile: Hanging(),
                                   timeout=0.2)
    finally:
        release.set()
    assert found["ok"] is False and "within 0.2 s" in found["message"]
    # The SSH runner's own timeout (exit 124) reads the same way.
    timed_out = who.check_executor(
        "quest", root=experiment.root,
        runner_factory=lambda profile: type("R", (), {"run": lambda self, c, timeout=60: subprocess.CompletedProcess(
            [], 124, "", "timed out after 10s")})())
    assert timed_out["ok"] is False and "could not reach quest" in timed_out["message"]


def test_executor_check_of_local_needs_no_connection(experiment):
    found = who.check_executor("local", root=experiment.root, runner_factory=None)
    assert found["ok"] is True and found["host"] == "localhost"
    # nerd's own local executor, with no experiment to define it.
    assert who.check_executor("local")["ok"] is True


def test_an_undefined_executor_is_an_error_naming_the_defined_ones(experiment):
    from nerd.settings.errors import SettingsError

    with pytest.raises(SettingsError, match="not defined") as caught:
        who.check_executor("nowhere", root=experiment.root)
    assert "local" in caught.value.hint


def test_an_empty_experiment_was_last_active_when_opened(tmp_path):
    from nerd.settings.services import project_new

    project_new(tmp_path / "empty")
    (item,) = who.experiments()["experiments"]
    assert item["loaded"] is True and item["counts"]["samples"] == 0
    assert item["last_activity"] == item["opened_at"] is not None
