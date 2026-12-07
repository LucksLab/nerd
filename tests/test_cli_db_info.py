"""`nerd db info` describes the project's store files, read-only; `nerd db migrate` is gone."""

import json
import shutil
from pathlib import Path

import nerd
from nerd.cli import app
from nerd.project import load_project
from nerd.store.connect import open_store
from nerd.store.schema import SCHEMA_VERSION

LEGACY_FIXTURE = Path(__file__).parent / "data" / "legacy_v0.sqlite"
META = (
    "run:\n  label: meta\ncreate:\n"
    "  buffers:\n    - {name: bis, pH: 6.5, composition: x, disp_name: buf}\n"
)
FILE_KEYS = {"path", "role", "owner", "experiment_id", "schema_version", "nerd_version", "created_at",
             "size_bytes", "rows"}


def _snapshot(folder: Path):
    return {str(p): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_info_json_describes_the_inputs_store_and_each_results_file(cli_runner, tmp_path):
    root = tmp_path / "proj"
    assert cli_runner.invoke(app, ["init", str(root)]).exit_code == 0
    (root / "meta.yaml").write_text(META)
    assert cli_runner.invoke(app, ["create", "samples", str(root / "meta.yaml")]).exit_code == 0
    project = load_project(root)
    results = root / ".nerd" / "results"
    open_store(results / "smf.sqlite", "results", create=True, owner="smf",
               project_uuid=project.project_uuid).close()
    open_store(results / "smf (1).sqlite", "results", create=True, owner="smf",
               project_uuid=project.project_uuid).close()
    before = _snapshot(root / ".nerd")

    result = cli_runner.invoke(app, ["db", "info", "--experiment", str(root), "--json"])

    assert result.exit_code == 0, result.output
    info = json.loads(result.stdout)
    assert info["schema_version"] == "2.0" and info["experiment_root"] == str(root.resolve())
    inputs, smf = info["files"]
    assert set(inputs) == FILE_KEYS
    assert inputs["role"] == "inputs" and inputs["owner"] == "ppl_%s" % project.owner
    assert inputs["experiment_id"] == project.project_uuid
    assert int(inputs["schema_version"]) == SCHEMA_VERSION
    assert inputs["nerd_version"] == nerd.__version__
    assert inputs["rows"]["buffers"] == 1 and inputs["rows"]["core_tasks"] == 1
    assert (smf["role"], smf["owner"]) == ("results", "ppl_smf")
    # A second copy of a person's file is skipped, with the reason.
    (skipped,) = info["skipped"]
    assert skipped["path"].endswith("smf (1).sqlite") and "sync copy" in skipped["reason"]
    assert _snapshot(root / ".nerd") == before  # read-only

    human = cli_runner.invoke(app, ["db", "info", "--experiment", str(root)])
    assert human.exit_code == 0, human.output
    assert "experiment_root: %s" % root.resolve() in human.output
    assert "inputs" in human.output and "results" in human.output
    assert "skipped:" in human.output and "smf (1).sqlite" in human.output


def test_info_on_a_0_2_project_is_refused_without_touching_it(cli_runner, tmp_path):
    root = tmp_path / "old"
    (root / ".nerd").mkdir(parents=True)
    (root / ".nerd" / "project.toml").write_text('[project]\nname = "old"\n')
    shutil.copy(LEGACY_FIXTURE, root / ".nerd" / "nerd.sqlite")
    before = _snapshot(root)

    result = cli_runner.invoke(app, ["db", "info", "--experiment", str(root), "--json"])

    assert result.exit_code == 1
    assert "is a nerd 0.2 database, which this nerd does not read or migrate" in result.output
    assert "nerd experiment new" in result.output
    assert _snapshot(root) == before


def test_db_migrate_is_removed_with_the_0_2_hint(cli_runner, tmp_path):
    for argv in (["db", "migrate"], ["db", "migrate", "--db", str(tmp_path / "nerd.sqlite"), "--yes"]):
        result = cli_runner.invoke(app, argv)
        assert result.exit_code == 1, result.output
        assert "`nerd db migrate` was removed: nerd 0.3 does not read or migrate 0.2 databases." in result.output
        assert "hint: Create an experiment with `nerd experiment new`" in result.output
    help_text = cli_runner.invoke(app, ["db", "--help"]).output
    assert "migrate" not in help_text
    assert not list(tmp_path.iterdir())
