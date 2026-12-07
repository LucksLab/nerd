import json
from pathlib import Path
import subprocess

import pytest

from nerd.containers import (
    ContainerError,
    ContainerReadiness,
    ContainerSpec,
    HostCommands,
    RuntimeInfo,
    SHAPEMAPPER_DEFAULT_IMAGE,
    SHAPEMAPPER_IMAGE_PLACEHOLDER,
    inspect_container,
    prepare_container,
    render_container_exec,
    shapemapper_container_spec,
)
from nerd.cli import app
from nerd.pipeline.plugins.mutcount.shapemapper import ShapeMapperPlugin
from nerd.scheduler.profiles import ExecutorProfile
from nerd.tasks import service
from tests.helpers_tasks import store_records
from tests.tasks_store_helpers import import_demo, mut_count_config, new_project, query, results_file, write_config


DIGEST = "sha256:" + "a" * 64


class FakeHost:
    def __init__(self, *, runtime=True, scheduler=True, arch="x86_64", sif=False,
                 cache=True, preparation_error=None):
        self.runtime = runtime
        self.scheduler = scheduler
        self.arch = arch
        self.sif = sif
        self.cache = cache
        self.preparation_error = preparation_error
        self.calls = []

    def run(self, command, timeout=60):
        self.calls.append((command, timeout))
        if "sbatch squeue sacct scancel" in command:
            return subprocess.CompletedProcess([], 0 if self.scheduler else 1, "", "")
        if command == "uname -m":
            return subprocess.CompletedProcess([], 0, self.arch + "\n", "")
        if "--version" in command and "command -v" in command:
            if self.runtime:
                return subprocess.CompletedProcess([], 0, "apptainer version 1.3.6\n", "")
            return subprocess.CompletedProcess([], 1, "", "not found")
        if command.startswith("mkdir -p"):
            return subprocess.CompletedProcess([], 0 if self.cache else 1, "", "permission denied")
        if command.startswith("test -r"):
            return subprocess.CompletedProcess([], 0 if self.sif else 1,
                                               "b" * 64 + "  /opt/tool.sif\n" if self.sif else "", "")
        if " pull " in command:
            if self.preparation_error:
                return subprocess.CompletedProcess([], 1, "", self.preparation_error)
            return subprocess.CompletedProcess([], 0, "c" * 64 + "  cached.sif\n", "")
        if " exec " in command:
            return subprocess.CompletedProcess([], 0, "ShapeMapper v2.3\n", "")
        raise AssertionError("unexpected host command: %s" % command)


def _spec():
    return ContainerSpec("ghcr.io/luckslab/nerd-shapemapper:v2.3", "shapemapper", DIGEST)


def test_shapemapper_default_metadata_uses_published_immutable_identity():
    spec = shapemapper_container_spec({})
    assert spec.oci_reference == SHAPEMAPPER_DEFAULT_IMAGE
    assert spec.digest == "sha256:192732b14071da3f0e23979b2018d071ca2731639178b5f31c032eedbfbdea7e"
    spec.validate()


def test_invalid_or_mutable_image_metadata_is_rejected():
    with pytest.raises(ContainerError, match="64 hexadecimal"):
        shapemapper_container_spec({"container": {
            "image": "ghcr.io/luckslab/nerd-shapemapper:v2.3", "digest": "sha256:nope"
        }}).validate()
    with pytest.raises(ContainerError, match="mutable"):
        shapemapper_container_spec({"container": {
            "image": "ghcr.io/luckslab/nerd-shapemapper:v2.3"
        }}).validate()


def test_doctor_reports_placeholder_and_missing_runtime_without_network():
    fake = FakeHost(runtime=False)
    tool = {"container": {"image": SHAPEMAPPER_IMAGE_PLACEHOLDER}}
    result = inspect_container(shapemapper_container_spec(tool), ExecutorProfile("local", "local"), tool, fake)
    assert not result.ready
    assert {c["name"] for c in result.checks if not c["ok"]} == {"runtime", "image"}
    assert not any(" pull " in command for command, _ in fake.calls)


def test_plugin_doctor_inherits_requested_executor_from_project_toml(
    cli_runner, tmp_path, monkeypatch
):
    project = tmp_path / "project"
    config_dir = project / "configs"
    nerd_dir = project / ".nerd"
    config_dir.mkdir(parents=True)
    nerd_dir.mkdir()
    (nerd_dir / "experiment.toml").write_text(
        "[experiment]\n"
        "name = 'test'\n"
        "default_executor = 'local'\n"
        "[paths]\n"
        "output = 'outputs'\n"
        "[executors.local]\n"
        "type = 'local'\n"
        "[executors.quest]\n"
        "type = 'ssh_slurm'\n"
        "host = 'quest'\n"
        "remote_base_dir = '/scratch/test/nerd-runs'\n"
    )
    config = config_dir / "mut_count.yaml"
    config.write_text(
        "mut_count:\n"
        "  plugin: shapemapper\n"
        "  tool:\n"
        "    execution: container\n"
    )
    observed = {}

    def fake_inspect(spec, profile, tool_cfg):
        observed["profile"] = profile
        return ContainerReadiness(
            True, profile.name, profile.executor_type, profile.options["host"]
        )

    monkeypatch.chdir(project)
    monkeypatch.setattr("nerd.containers.inspect_container", fake_inspect)
    result = cli_runner.invoke(
        app,
        ["plugin", "doctor", "shapemapper", str(config), "--profile", "quest"],
    )

    assert result.exit_code == 0, result.output
    assert observed["profile"].name == "quest"
    assert observed["profile"].executor_type == "ssh_slurm"
    assert observed["profile"].options["remote_base_dir"] == "/scratch/test/nerd-runs"
    assert "executor: quest (ssh_slurm)" in result.output


def _placeholder_config(root, **tool):
    settings = mut_count_config(["70_3"])
    settings["mut_count"]["tool"] = dict(
        {"execution": "container", "container": {"image": SHAPEMAPPER_IMAGE_PLACEHOLDER}}, **tool)
    return write_config(root, "mc.yaml", settings)


def test_submit_rejects_placeholder_before_creating_task_or_run_directory(tmp_path):
    root = new_project(tmp_path, executors={"linux": {"type": "local"}})
    import_demo(root, tmp_path)
    config = _placeholder_config(root)
    with pytest.raises(ContainerError, match="not configured/ready"):
        service.submit_task("mut_count", config, project=root, person="ekc", executor="linux")
    # Nothing was claimed or recorded, and no run directory was made.
    assert not results_file(root).exists()
    assert not any(root.rglob("mut_count_*"))


def test_local_linux_like_preinstalled_sif_is_ready_and_smoke_tested():
    fake = FakeHost(sif=True)
    tool = {"container": {"sif": "/opt/tool.sif"}}
    ready = prepare_container(shapemapper_container_spec(tool),
                              ExecutorProfile("linux", "local"), tool, fake)
    assert ready.sif_path == "/opt/tool.sif"
    assert ready.sif_checksum == "b" * 64
    assert ready.smoke_test_output == "ShapeMapper v2.3"
    assert not any(" pull " in command for command, _ in fake.calls)


@pytest.mark.parametrize("sif, digest_recorded", [
    ("/projects/lab/nerd-containers/shapemapper2/sha256-%s.sif" % ("a" * 64), True),
    ("/projects/lab/shapemapper.sif", False),
    ("/projects/lab/sha256-%s.sif" % ("f" * 64), False),
])
def test_preinstalled_sif_vouches_for_a_digest_only_by_naming_it(sif, digest_recorded):
    from nerd.containers import provenance_payload
    fake = FakeHost(sif=True)
    spec = _spec()
    tool = {"container": {"sif": sif}}
    profile = ExecutorProfile("linux", "local")
    ready = prepare_container(spec, profile, tool, fake)
    assert ready.preinstalled
    payload = provenance_payload(spec, ready, "", profile)
    assert payload["image_source"] == "preinstalled_sif"
    assert payload["sif_checksum"] == "b" * 64
    assert payload["oci_digest"] == (DIGEST if digest_recorded else None)
    assert payload["immutable_reference"] == (spec.immutable_reference if digest_recorded else None)
    assert payload["oci_reference"] == (spec.oci_reference if digest_recorded else None)


def test_pulled_sif_records_its_digest():
    from nerd.containers import provenance_payload
    profile = ExecutorProfile("linux", "local")
    ready = prepare_container(_spec(), profile, {}, FakeHost())
    assert not ready.preinstalled
    payload = provenance_payload(_spec(), ready, "", profile)
    assert payload["image_source"] == "pulled" and payload["oci_digest"] == DIGEST


def test_profile_level_preinstalled_sif_allows_placeholder_configuration(tmp_path):
    root = new_project(tmp_path)
    task = service.load_task("mut_count", _placeholder_config(root), project=root, person="ekc")
    options = {"host": "quest", "remote_base_dir": "/scratch/u/nerd"}
    with pytest.raises(ContainerError, match="not configured/ready"):
        task.validate_execution(ExecutorProfile("quest", "ssh_slurm", options))
    task.validate_execution(ExecutorProfile("quest", "ssh_slurm", dict(
        options, container_sif="/projects/software/tool.sif")))


def test_quest_local_slurm_uses_preamble_runtime_override_and_scheduler_check():
    fake = FakeHost()
    profile = ExecutorProfile("quest-login", "slurm", {
        "preamble": ["module load singularityce"], "container_runtime": "singularity"
    })
    result = inspect_container(_spec(), profile, {}, fake)
    assert result.ready
    assert result.runtime.command == "singularity"
    assert any("sbatch squeue sacct scancel" in command for command, _ in fake.calls)
    assert any("command -v singularity" in command for command, _ in fake.calls)


def test_ssh_host_commands_put_all_container_checks_behind_openssh(monkeypatch):
    profile = ExecutorProfile("quest", "ssh_slurm", {
        "host": "quest", "remote_base_dir": "/scratch/u/nerd",
        "ssh_options": "-o BatchMode=yes", "preamble": "module load apptainer",
    })
    runner = HostCommands(profile)
    calls = []

    def fake_local(args, timeout=60):
        calls.append(list(args))
        remote = args[-1]
        if "uname -m" in remote:
            out = "x86_64\n"
        elif "--version" in remote:
            out = "apptainer version 1.3.6\n"
        else:
            out = ""
        return subprocess.CompletedProcess(args, 0, out, "")

    monkeypatch.setattr(runner, "_local", fake_local)
    result = inspect_container(_spec(), profile, {}, runner)
    assert result.ready
    assert calls and all(call[0] == "ssh" for call in calls)
    assert all("quest" in call for call in calls)
    assert all("BatchMode=yes" in call for call in calls)
    assert all("RemoteCommand=none" in call for call in calls)
    assert all("-T" in call for call in calls)
    assert any("module load apptainer" in call[-1] for call in calls)


def test_ssh_prerequisites_fail_before_remote_commands(monkeypatch):
    monkeypatch.setattr("nerd.containers.shutil.which", lambda name: None)
    profile = ExecutorProfile("quest", "ssh_slurm", {
        "host": "quest", "remote_base_dir": "/scratch/u/nerd",
    })
    result = inspect_container(_spec(), profile, {})
    assert not result.ready
    check = next(c for c in result.checks if c["name"] == "ssh_prerequisites")
    assert "ssh" in check["message"] and "rsync" in check["message"]


def test_unsupported_architecture_and_missing_scheduler_are_clear():
    result = inspect_container(_spec(), ExecutorProfile("quest", "slurm"), {},
                               FakeHost(scheduler=False, arch="aarch64"))
    failures = {c["name"] for c in result.checks if not c["ok"]}
    assert failures == {"scheduler", "architecture"}


def test_inaccessible_cache_directory_is_not_ready():
    result = inspect_container(_spec(), ExecutorProfile("linux", "local"),
                               {"container": {"cache_dir": "/read-only/cache"}},
                               FakeHost(cache=False))
    assert not result.ready
    assert next(c for c in result.checks if c["name"] == "cache")["ok"] is False


def test_immutable_cache_preparation_uses_temp_lock_and_atomic_rename():
    fake = FakeHost()
    result = prepare_container(_spec(), ExecutorProfile("linux", "local"), {}, fake)
    prep = next(command for command, _ in fake.calls if " pull " in command)
    syntax_check = subprocess.run(
        ["bash", "-n"], input=prep, text=True, capture_output=True, check=False
    )
    assert syntax_check.returncode == 0, syntax_check.stderr
    assert "sha256-%s.sif" % ("a" * 64) in prep
    assert '.tmp.$$' in prep
    assert 'set -o noclobber' in prep
    assert 'mv "$tmp" "$target"' in prep
    assert prep.index('if test -s "$target"') < prep.index(" pull ")
    assert result.sif_checksum == "c" * 64


def test_preparation_failure_has_registry_authentication_boundary():
    fake = FakeHost(preparation_error="unauthorized: authentication required")
    with pytest.raises(ContainerError, match="Registry authentication failed"):
        prepare_container(_spec(), ExecutorProfile("linux", "local"), {}, fake)


def test_container_command_quotes_arguments_and_maps_binds():
    command = render_container_exec(
        RuntimeInfo("apptainer", "1.3.6"), "/cache/image.sif",
        ["shapemapper", "--R1", "/data/a read.fastq", "--name", "x; touch nope"],
        ["/work dir", "/data", "/data"], "/work dir",
    )
    assert command.count("--bind") == 2
    assert "'/data/a read.fastq'" in command
    assert "'x; touch nope'" in command
    assert "--cleanenv" in command
    assert "TMPDIR=/work dir/.nerd-tmp" in command


def test_shapemapper_remote_command_uses_remote_workdir_and_relative_staged_paths():
    plugin = ShapeMapperPlugin(container_execution={
        "runtime": {"command": "singularity", "version": "4.3.1"},
        "sif_path": "/scratch/cache/tool.sif",
        "workdir": "/scratch/runs/attempt-1",
        "executable": "shapemapper",
    })
    command = plugin.command(
        sample_name="sample-1", r1_path=Path("artifacts/sample-1/r1.fastq"),
        r2_path=Path("artifacts/sample-1/r2.fastq"),
        fasta_path=Path("artifacts/sample-1/target.fa"),
        out_dir=Path("artifacts/sample-1"), options={"amplicon": True},
    )
    assert "--pwd /scratch/runs/attempt-1" in command
    assert "--bind /scratch/runs/attempt-1:/scratch/runs/attempt-1" in command
    assert "artifacts/sample-1/r1.fastq" in command
    assert command.startswith("singularity exec")


def test_container_provenance_is_persisted_on_controller(tmp_path):
    records = store_records(tmp_path)
    task_id = records.begin_task(task_name="mut_count", scope_kind="sample", output_dir=tmp_path, label="run",
                                 backend="quest", tool="shapemapper")
    payload = {
        "oci_reference": "ghcr.io/luckslab/nerd-shapemapper:v2.3",
        "oci_digest": DIGEST, "sif_path": "/cache/tool.sif", "sif_checksum": "b" * 64,
        "runtime": {"command": "apptainer", "version": "apptainer 1.3.6"},
        "shapemapper_version": "ShapeMapper v2.3", "command": "apptainer exec ...",
        "execution_host": "quest", "executor_profile": "quest", "executor_type": "ssh_slurm",
        "recorded_at": "2026-08-18T00:00:00+00:00",
    }
    records.record_container_provenance(task_id, payload)
    records.close()
    row, = query(records.path, "SELECT * FROM core_container_provenance WHERE task_id = ?", (task_id,))
    assert row["runtime_version"] == "apptainer 1.3.6"
    assert row["executor_type"] == "ssh_slurm"
    assert json.loads(row["provenance_json"])["oci_digest"] == DIGEST


def _native_config(tmp_path, tool_yaml):
    config = tmp_path / "mut_count.yaml"
    config.write_text(
        "run:\n  label: native\n  output_dir: %s\n"
        "mut_count:\n  plugin: shapemapper\n  tool:\n%s" % (tmp_path / "out", tool_yaml)
    )
    return config


def _fake_native_subprocess(monkeypatch, *, present):
    calls = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        script = args[-1]
        if script.startswith("command -v"):
            if present:
                return subprocess.CompletedProcess(args, 0, "/opt/sm/bin/shapemapper\n", "")
            return subprocess.CompletedProcess(args, 1, "", "")
        if script.endswith("--version"):
            return subprocess.CompletedProcess(args, 0, "ShapeMapper v2.3\n", "")
        raise AssertionError("unexpected host command: %s" % script)

    monkeypatch.setattr("nerd.containers.subprocess.run", fake_run)
    return calls


def test_plugin_doctor_native_binary_present_is_ready(cli_runner, tmp_path, monkeypatch):
    config = _native_config(tmp_path, "    bin: /opt/sm/bin/shapemapper\n")
    calls = _fake_native_subprocess(monkeypatch, present=True)
    result = cli_runner.invoke(app, ["plugin", "doctor", "shapemapper", str(config)])
    assert result.exit_code == 0, result.output
    assert "execution: native (/opt/sm/bin/shapemapper)" in result.output
    assert "OK  binary: /opt/sm/bin/shapemapper" in result.output
    assert "OK  version: ShapeMapper v2.3" in result.output
    assert "ready: yes" in result.output
    assert [c[:2] for c in calls] == [["bash", "-lc"], ["bash", "-lc"]]
    assert calls[0][-1] == "command -v /opt/sm/bin/shapemapper"


def test_plugin_doctor_native_binary_missing_fails_with_hint(cli_runner, tmp_path, monkeypatch):
    config = _native_config(tmp_path, "    execution: native\n")
    calls = _fake_native_subprocess(monkeypatch, present=False)
    result = cli_runner.invoke(app, ["plugin", "doctor", "shapemapper", str(config)])
    assert result.exit_code == 1, result.output
    # default_binary() is used when tool.bin is not set
    assert calls[0][-1] == "command -v shapemapper"
    assert "NOT READY  binary: shapemapper was not found on PATH" in result.output
    assert "ready: no" in result.output
    assert "hint: Install ShapeMapper on the execution host" in result.output
    assert "Inspection failed" not in result.output


def test_plugin_doctor_native_json_reports_failure(cli_runner, tmp_path, monkeypatch):
    config = _native_config(tmp_path, "    execution: native\n")
    _fake_native_subprocess(monkeypatch, present=False)
    result = cli_runner.invoke(app, ["plugin", "doctor", "shapemapper", str(config), "--json"])
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "failed"
    assert payload["failures"][0]["code"] == "native_binary"
    assert payload["metrics"]["execution"] == "native"


def test_image_inspect_still_rejects_native_config(cli_runner, tmp_path, monkeypatch):
    config = _native_config(tmp_path, "    execution: native\n")
    result = cli_runner.invoke(app, ["image", "inspect", "shapemapper", str(config)])
    assert result.exit_code == 1
    assert "no image is required" in result.output


def test_provenance_of_a_sif_with_no_image_reference_is_persisted(tmp_path):
    records = store_records(tmp_path)
    task_id = records.begin_task(task_name="mut_count", scope_kind="sample", output_dir=tmp_path, label="run",
                                 backend="quest", tool="shapemapper")
    records.record_container_provenance(task_id, {
        "image_source": "preinstalled_sif", "oci_reference": None, "oci_digest": None,
        "sif_path": "/projects/lab/shapemapper2-v2.3-release.sif", "sif_checksum": "b" * 64,
        "runtime": {"command": "singularity", "version": "singularity-ce version 4.3.1"},
        "command": "singularity exec ...", "executor_profile": "quest", "executor_type": "ssh_slurm",
    })
    records.close()
    row, = query(records.path, "SELECT * FROM core_container_provenance WHERE task_id = ?", (task_id,))
    assert row["oci_reference"] == "" and row["oci_digest"] is None
    assert row["sif_checksum"] == "b" * 64
