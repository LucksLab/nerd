"""nerd doctor: project-wide readiness with faked host commands."""

import json
from pathlib import Path
import subprocess

import pytest

from nerd import doctor as doctor_mod
from nerd.cli import app
from nerd.db import api as db_api
from nerd.doctor import FAIL, OK, SKIP, WARN, resolve_rscript, run_doctor
from nerd.project import ProjectContext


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


def _project(root: Path, executors: str = "", db: bool = True) -> Path:
    (root / ".nerd").mkdir(parents=True)
    (root / ".nerd" / "project.toml").write_text(
        '[project]\nname = "doc"\ndefault_executor = "local"\n\n'
        '[paths]\ndatabase = ".nerd/nerd.sqlite"\noutput = "outputs"\n\n'
        '[executors.local]\ntype = "local"\n' + executors
    )
    if db:
        conn = db_api.connect(root / ".nerd" / "nerd.sqlite")
        db_api.init_schema(conn)
        conn.close()
    return root


QUEST = '\n[executors.quest]\ntype = "ssh_slurm"\nhost = "login.example.edu"\nremote_base_dir = "/scratch/x"\n'


def _by(report, section):
    return [c for c in report.checks if c.section == section]


def _mutcount(root: Path, name="mc.yaml", extra="") -> Path:
    path = root / name
    path.write_text(
        "run:\n  label: mc\n%smut_count:\n  plugin: shapemapper\n"
        "  tool:\n    bin: shapemapper\n    execution: native\n"
        "  reaction_group: ['1']\n" % extra
    )
    return path


def _timecourse(root: Path, engine="r_integration", options="") -> Path:
    path = root / ("tc_%s.yaml" % engine)
    path.write_text("run:\n  label: tc\nprobe_timecourse:\n  engine: %s\n  rg_ids: [1]\n%s"
                    % (engine, options))
    return path


def test_clean_project_is_ok(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    monkeypatch.chdir(root)
    report = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    statuses = {c.section: c.status for c in report.checks}
    assert statuses["project"] == OK and statuses["database"] == OK
    assert statuses["executors"] == OK
    assert statuses["shapemapper"] == SKIP and statuses["r"] == SKIP and statuses["fastqs"] == SKIP
    assert report.exit_code in (0, 3)  # 3 only if the webui extra is missing here


def test_no_project_fails(tmp_path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NERD_PROJECT", raising=False)
    monkeypatch.delenv("NERD_DB", raising=False)
    result = cli_runner.invoke(app, ["doctor", "--offline"])
    assert result.exit_code == 1, result.output
    assert "FAIL  project: No NERD project found" in result.output


def test_database_needing_migration_warns(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    monkeypatch.setattr("nerd.db.migrations.schema_version", lambda conn: 1)
    monkeypatch.chdir(root)
    report = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    schema = [c for c in _by(report, "database") if c.name == "schema"][0]
    assert schema.status == WARN
    assert "needs_migration" in schema.message and "nerd db migrate" in schema.hint
    assert report.counts[FAIL] == 0 and report.exit_code == 3


def test_missing_database_fails(tmp_path, monkeypatch):
    root = _project(tmp_path / "p", db=False)
    monkeypatch.chdir(root)
    report = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    assert _by(report, "database")[0].status == FAIL
    assert report.exit_code == 1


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
        "run:\n  label: tg\ntempgrad_fit:\n  mode: arrhenius\n  engine: arrhenius_r_bayesian\n"
        "  engine_options:\n    rscript_bin: /opt/R/bin/Rscript\n"
    )
    monkeypatch.chdir(root)
    host = FakeHost(missing_packages=["brms"])
    report = run_doctor(ProjectContext(), runner_factory=host.factory)
    check = _by(report, "r")[0]
    assert check.name == "/opt/R/bin/Rscript"
    assert check.status == FAIL and "brms" in check.message


def test_rscript_resolution_order():
    env = {"NERD_RSCRIPT_BIN": "/env/bin", "NERD_RSCRIPT": "/other"}
    assert resolve_rscript({"rscript_bin": "/cfg"}, env) == "/cfg"
    assert resolve_rscript({}, env) == "/env/bin"
    assert resolve_rscript({}, {"NERD_RSCRIPT": "/other"}) == "/other"
    assert resolve_rscript(None, {}) == "Rscript"


def _add_samples(root: Path, rows):
    conn = db_api.connect(root / ".nerd" / "nerd.sqlite")
    conn.execute("INSERT INTO sequencing_runs (run_name, date, sequencer, run_manager) "
                 "VALUES ('r', '240101', 'MiSeq', 'EKC')")
    for name, source, fq_dir, r1, r2 in rows:
        conn.execute(
            "INSERT INTO sequencing_samples (seqrun_id, sample_name, fq_source, fq_dir, r1_file, r2_file) "
            "VALUES (1, ?, ?, ?, ?, ?)", (name, source, fq_dir, r1, r2))
    conn.commit()
    conn.close()


def test_fastqs_local_missing_and_remote_offline(tmp_path, monkeypatch):
    root = _project(tmp_path / "p", QUEST)
    fastq = root / "fastq"
    fastq.mkdir()
    (fastq / "a_R1.fq").write_text("")
    (fastq / "a_R2.fq").write_text("")
    _add_samples(root, [
        ("a", "local", str(fastq), "a_R1.fq", "a_R2.fq"),
        ("b", "local", str(fastq), "b_R1.fq", "b_R2.fq"),
        ("c", "remote_hpc:quest", "/scratch/fq", "c_R1.fq", "c_R2.fq"),
    ])
    monkeypatch.chdir(root)

    report = run_doctor(ProjectContext(), offline=True, runner_factory=FakeHost().factory)
    local, remote = sorted(_by(report, "fastqs"), key=lambda c: c.name)
    assert local.status == FAIL and "2 of 4 file(s) missing" in local.message
    assert remote.status == SKIP and "--offline" in remote.message

    calls = []
    monkeypatch.setattr(doctor_mod, "_ssh_reachable", lambda *a, **k: (True, "ok"))

    def fake_check(directory, names, profile, known=None):
        calls.append((directory, list(names)))
        raise FileNotFoundError("Remote FASTQ file(s) not found via quest: /scratch/fq/c_R2.fq")

    monkeypatch.setattr("nerd.fastq_sources.check_remote_fastqs", fake_check)
    online = run_doctor(ProjectContext(), runner_factory=FakeHost().factory)
    remote = [c for c in _by(online, "fastqs") if c.name.startswith("remote")][0]
    assert remote.status == FAIL and "c_R2.fq" in remote.message
    assert calls == [("/scratch/fq", ["c_R1.fq", "c_R2.fq"])]


def test_cli_json_and_explicit_config(cli_runner, tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    bad = root / "bad.yaml"
    bad.write_text("run:\n  label: x\nprobe_timecourse:\n  engine: python_baseline\n  rgids: [1]\n")
    monkeypatch.chdir(root)
    result = cli_runner.invoke(app, ["doctor", str(bad), "--offline", "--json"])
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    configs = [c for c in payload["checks"] if c["section"] == "configs"]
    assert configs[0]["status"] == FAIL and "rgids" in configs[0]["message"]
    assert payload["status"] == "failed"
