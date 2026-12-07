"""nerd doctor: project-wide readiness with faked host commands."""

import json
import shutil
from pathlib import Path
import subprocess

import pytest

from nerd import doctor as doctor_mod
from nerd import ids
from nerd.cli import app
from nerd.doctor import FAIL, OK, SKIP, WARN, resolve_rscript, run_doctor
from nerd.inputs import create_inputs
from nerd.project import ProjectContext
from nerd.store.connect import open_store
from tests.inputs_helpers import RUN, sample, standard_lab

LEGACY_FIXTURE = Path(__file__).parent / "data" / "legacy_v0.sqlite"


class FakeHost:
    """Answers the shell commands doctor sends; records them per profile."""

    def __init__(self, *, ssh_ok=True, rscript=True, missing_packages=(), slurm=True,
                 shapemapper=True):
        self.ssh_ok = ssh_ok
        self.rscript = rscript
        self.missing_packages = list(missing_packages)
        self.slurm = slurm
        self.shapemapper = shapemapper
        self.calls = []

    def factory(self, profile):
        host = self

        class Runner:
            def run(self, command, timeout=60):
                host.calls.append((profile.name, profile.executor_type, command))
                return host.answer(profile, command)

        return Runner()

    def answer(self, profile, command):
        done = lambda code, out="", err="": subprocess.CompletedProcess([], code, out, err)  # noqa: E731
        if command == "true":
            return done(0) if self.ssh_ok else done(255, "", "ssh: connect to host: timed out")
        if "sbatch squeue sacct scancel" in command:
            return done(0) if self.slurm else done(1, "sbatch\n")
        if command.startswith("command -v") and "Rscript" in command:
            return done(0, "/usr/local/bin/Rscript\n") if self.rscript else done(1)
        if "requireNamespace" in command:
            return done(0, "".join("%s \n" % p for p in self.missing_packages))
        if command.startswith("command -v"):
            return done(0, "/opt/bin/shapemapper\n") if self.shapemapper else done(1)
        if command.endswith("--version"):
            return done(0, "ShapeMapper v2.3\n")
        raise AssertionError("unexpected command: %s" % command)


def _project(root: Path, executors: str = "", inputs: bool = True, uuid: str = None) -> Path:
    """A 0.3 project owned by ekc; ``inputs`` creates its (empty) inputs store."""
    uuid = uuid or ids.new_id("experiment")
    (root / ".nerd").mkdir(parents=True)
    (root / ".nerd" / "experiment.toml").write_text(
        '[experiment]\nname = "doc"\nowner = "ekc"\nexperiment_id = "%s"\ndefault_executor = "local"\n\n'
        '[paths]\noutput = "outputs"\n\n'
        '[executors.local]\ntype = "local"\n' % uuid + executors
    )
    if inputs:
        open_store(root / ".nerd" / "inputs.sqlite", "inputs", create=True, owner="ekc", project_uuid=uuid).close()
    return root


def _uuid(root: Path) -> str:
    from nerd.project import load_project

    return load_project(root).project_uuid


QUEST = '\n[executors.quest]\ntype = "ssh_slurm"\nhost = "login.example.edu"\nremote_base_dir = "/scratch/x"\n'


def _by(report, section, name=None):
    return [c for c in report.checks if c.section == section and (name is None or c.name == name)]


def _mutcount(root: Path, name="mc.yaml", extra="") -> Path:
    path = root / name
    path.write_text(
        "run:\n  label: mc\n%smut_count:\n  plugin: shapemapper\n"
        "  tool:\n    bin: shapemapper\n    execution: native\n"
        "  reaction_groups: ['1']\n" % extra
    )
    return path


def _timecourse(root: Path, engine="r_integration", options="") -> Path:
    path = root / ("tc_%s.yaml" % engine)
    path.write_text("run:\n  label: tc\ntimecourse:\n  engine: %s\n  reaction_groups: ['1']\n%s"
                    % (engine, options))
    return path


def test_clean_project_is_ok(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    monkeypatch.chdir(root)
    report = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    statuses = {c.section: c.status for c in report.checks}
    assert statuses["experiment"] == OK and statuses["executors"] == OK
    (inputs,) = _by(report, "stores", "inputs")
    assert inputs.status == OK and "owner ppl_ekc" in inputs.message
    (results,) = _by(report, "stores", "results")
    assert results.status == SKIP and "no results file yet" in results.message
    assert report.inputs_store == str(root.resolve() / ".nerd" / "inputs.sqlite")
    assert statuses["shapemapper"] == SKIP and statuses["r"] == SKIP and statuses["fastqs"] == SKIP
    assert report.exit_code in (0, 3)  # 3 only if the webui extra is missing here


def test_results_files_are_listed_and_a_sync_copy_warns(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    uuid = _uuid(root)
    results = root / ".nerd" / "results"
    open_store(results / "ekc.sqlite", "results", create=True, owner="ekc", project_uuid=uuid).close()
    open_store(results / "ekc (conflicted copy).sqlite", "results", create=True, owner="ekc",
               project_uuid=uuid).close()
    monkeypatch.chdir(root)
    report = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    checks = _by(report, "stores", "results")
    assert [c.status for c in checks] == [OK, WARN]
    assert "ekc.sqlite (owner ppl_ekc)" in checks[0].message
    assert "conflicted copy" in checks[1].message and "probably a sync copy" in checks[1].message
    assert checks[1].hint and report.counts[FAIL] == 0 and report.exit_code == 3


def test_a_0_2_project_is_reported_not_read(tmp_path, monkeypatch):
    root = _project(tmp_path / "p", inputs=False)
    shutil.copy(LEGACY_FIXTURE, root / ".nerd" / "nerd.sqlite")
    before = (root / ".nerd" / "nerd.sqlite").read_bytes()
    monkeypatch.chdir(root)
    report = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    (inputs,) = _by(report, "stores", "inputs")
    assert inputs.status == FAIL
    assert "is a nerd 0.2 database, which this nerd does not read or migrate" in inputs.message
    assert "nerd experiment new" in inputs.hint and "nerd create samples" in inputs.hint
    assert report.exit_code == 1
    assert (root / ".nerd" / "nerd.sqlite").read_bytes() == before
    assert not (root / ".nerd" / "inputs.sqlite").exists()


def test_missing_inputs_store_fails(tmp_path, monkeypatch):
    root = _project(tmp_path / "p", inputs=False)
    monkeypatch.chdir(root)
    report = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    (inputs,) = _by(report, "stores", "inputs")
    assert inputs.status == FAIL and "No inputs store at" in inputs.message
    assert "nerd experiment new" in inputs.hint
    assert report.exit_code == 1


def test_an_inputs_store_from_another_project_fails(tmp_path, monkeypatch):
    root = _project(tmp_path / "p", inputs=False)
    open_store(root / ".nerd" / "inputs.sqlite", "inputs", create=True, owner="ekc",
               project_uuid=ids.new_id("experiment")).close()
    monkeypatch.chdir(root)
    report = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    (inputs,) = _by(report, "stores", "inputs")
    assert inputs.status == FAIL and "belongs to experiment" in inputs.message
    assert "copied from another experiment" in inputs.hint


def test_no_project_fails(tmp_path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NERD_EXPERIMENT", raising=False)
    result = cli_runner.invoke(app, ["doctor", "--offline"])
    assert result.exit_code == 1, result.output
    assert "FAIL  experiment: No NERD experiment found" in result.output


def test_ssh_checked_by_default_and_skipped_offline(tmp_path, monkeypatch):
    root = _project(tmp_path / "p", QUEST)
    monkeypatch.chdir(root)

    host = FakeHost(ssh_ok=False)
    report = run_doctor(ProjectContext(), runner_factory=host.factory)
    quest = [c for c in _by(report, "executors") if c.name.startswith("quest")][0]
    assert quest.status == FAIL and "cannot connect to login.example.edu" in quest.message
    assert ("quest", "ssh_slurm", "true") in host.calls

    offline_host = FakeHost(ssh_ok=False)
    offline = run_doctor(ProjectContext(), offline=True, runner_factory=offline_host.factory)
    quest = [c for c in _by(offline, "executors") if c.name.startswith("quest")][0]
    assert quest.status == SKIP and "--offline" in quest.message
    assert not [c for c in offline_host.calls if c[1] == "ssh_slurm"]

    reachable = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    quest = [c for c in _by(reachable, "executors") if c.name.startswith("quest")][0]
    assert quest.status == OK and "sbatch" in quest.message


def test_profile_option_limits_executor_checks(tmp_path, monkeypatch):
    root = _project(tmp_path / "p", QUEST)
    monkeypatch.chdir(root)
    report = run_doctor(ProjectContext(), profile="local", runner_factory=FakeHost().factory)
    assert [c.name for c in _by(report, "executors")] == ["local (local)"]


def test_shapemapper_native_found_and_missing(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    _mutcount(root)
    _mutcount(root, "mc2.yaml")
    monkeypatch.chdir(root)

    host = FakeHost()
    report = run_doctor(ProjectContext(), runner_factory=host.factory)
    checks = _by(report, "shapemapper")
    assert [c.status for c in checks] == [OK, OK]
    assert "same as mc.yaml" in checks[1].message  # inspected once
    assert sum("command -v shapemapper" in c[2] for c in host.calls) == 1

    missing = run_doctor(ProjectContext(), runner_factory=FakeHost(shapemapper=False).factory)
    assert _by(missing, "shapemapper")[0].status == FAIL
    assert missing.exit_code == 1


def test_r_present_and_missing(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    _timecourse(root)
    monkeypatch.chdir(root)
    monkeypatch.delenv("NERD_RSCRIPT_BIN", raising=False)
    monkeypatch.delenv("NERD_RSCRIPT", raising=False)

    host = FakeHost()
    report = run_doctor(ProjectContext(), runner_factory=host.factory)
    r = _by(report, "r")[0]
    assert r.status == OK and "jsonlite, nlme" in r.message
    probe = [c[2] for c in host.calls if "requireNamespace" in c[2]][0]
    assert "brms" not in probe

    no_r = run_doctor(ProjectContext(), runner_factory=FakeHost(rscript=False).factory)
    assert _by(no_r, "r")[0].status == FAIL and "Rscript not found" in _by(no_r, "r")[0].message

    no_pkg = run_doctor(ProjectContext(), runner_factory=FakeHost(missing_packages=["nlme"]).factory)
    check = _by(no_pkg, "r")[0]
    assert check.status == FAIL and "missing R package(s) nlme" in check.message


def test_bayesian_engine_needs_brms(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    (root / "tg.yaml").write_text(
        "run:\n  label: tg\ntempgrad:\n  mode: arrhenius\n  engine: arrhenius_r_bayesian\n"
        "  engine_options:\n    rscript_bin: /opt/R/bin/Rscript\n"
    )
    monkeypatch.chdir(root)
    host = FakeHost(missing_packages=["brms"])
    report = run_doctor(ProjectContext(), runner_factory=host.factory)
    check = _by(report, "r")[0]
    assert check.name == "/opt/R/bin/Rscript"
    assert check.status == FAIL and "brms" in check.message


def test_configs_under_old_block_names_are_not_read_as_r_configs(tmp_path, monkeypatch):
    # 0.2's probe_timecourse and tempgrad_fit blocks are errors now, so they select no R engine.
    root = _project(tmp_path / "p")
    (root / "old.yaml").write_text("run:\n  label: tc\nprobe_timecourse:\n  engine: r_integration\n")
    monkeypatch.chdir(root)
    report = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    assert _by(report, "r")[0].status == SKIP


def test_rscript_resolution_order():
    env = {"NERD_RSCRIPT_BIN": "/env/bin", "NERD_RSCRIPT": "/other"}
    assert resolve_rscript({"rscript_bin": "/cfg"}, env) == "/cfg"
    assert resolve_rscript({}, env) == "/env/bin"
    assert resolve_rscript({}, {"NERD_RSCRIPT": "/other"}) == "/other"
    assert resolve_rscript(None, {}) == "Rscript"


def _add_samples(root: Path, tmp_path: Path, rows, executors=None):
    """Import samples (FASTQs unchecked) into the project's inputs store."""
    report = create_inputs(
        root / ".nerd" / "inputs.sqlite", {"sequencing_runs": [RUN], "samples": rows},
        owner="ekc", project_uuid=_uuid(root), lab=standard_lab(tmp_path), project_root=root,
        check_files=False, executors=executors or {})
    assert report.ok and report.written, [issue.line() for issue in report.errors]


def test_fastqs_local_missing_and_remote_offline(tmp_path, monkeypatch):
    root = _project(tmp_path / "p", QUEST)
    fastq = root / "fastq"
    fastq.mkdir()
    (fastq / "a_R1.fastq.gz").write_text("")
    (fastq / "a_R2.fastq.gz").write_text("")
    _add_samples(root, tmp_path, [
        sample("a", fastq, reaction_group=None),
        sample("b", fastq, reaction_group=None),
        sample("c", fastq, reaction_group=None, fq_source="remote_hpc:quest", fq_dir="/scratch/fq"),
    ])
    monkeypatch.chdir(root)

    report = run_doctor(ProjectContext(), offline=True, runner_factory=FakeHost().factory)
    local, remote = sorted(_by(report, "fastqs"), key=lambda c: c.name)
    assert local.status == FAIL and "2 of 4 file(s) missing" in local.message
    assert "b_R1.fastq.gz" in local.message
    assert remote.status == SKIP and "--offline" in remote.message

    calls = []
    monkeypatch.setattr(doctor_mod, "_ssh_reachable", lambda *a, **k: (True, "ok"))

    def fake_check(directory, names, profile, known=None):
        calls.append((directory, list(names)))
        raise FileNotFoundError("Remote FASTQ file(s) not found via quest: /scratch/fq/c_R2.fastq.gz")

    monkeypatch.setattr("nerd.fastq_sources.check_remote_fastqs", fake_check)
    online = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    remote = [c for c in _by(online, "fastqs") if c.name.startswith("remote")][0]
    assert remote.status == FAIL and "c_R2.fastq.gz" in remote.message
    assert calls == [("/scratch/fq", ["c_R1.fastq.gz", "c_R2.fastq.gz"])]


def test_cli_json_and_explicit_config(cli_runner, tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    bad = root / "bad.yaml"
    bad.write_text("run:\n  label: x\ntimecourse:\n  engine: python_baseline\n  reaction_groupz: ['1']\n")
    monkeypatch.chdir(root)
    result = cli_runner.invoke(app, ["doctor", str(bad), "--offline", "--json"])
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["schema_version"] == "2.0"
    assert payload["inputs_store"] == str(root.resolve() / ".nerd" / "inputs.sqlite")
    configs = [c for c in payload["checks"] if c["section"] == "configs"]
    assert configs[0]["status"] == FAIL and "reaction_groupz" in configs[0]["message"]
    assert payload["status"] == "failed"


@pytest.mark.parametrize("old, new", [("probe_timecourse", "timecourse"), ("tempgrad_fit", "tempgrad")])
def test_cli_config_with_a_0_2_block_name_fails_naming_the_new_one(cli_runner, tmp_path, monkeypatch, old, new):
    root = _project(tmp_path / "p")
    bad = root / "old.yaml"
    bad.write_text("run:\n  label: x\n%s:\n  engine: python_baseline\n" % old)
    monkeypatch.chdir(root)
    result = cli_runner.invoke(app, ["doctor", str(bad), "--offline", "--json"])
    assert result.exit_code == 1, result.output
    configs = [c for c in json.loads(result.stdout)["checks"] if c["section"] == "configs"]
    assert configs[0]["status"] == FAIL
    assert old in configs[0]["message"] and new in configs[0]["message"]
