"""The uv install: how nerd knows it was installed, and what `nerd upgrade` runs."""

import fnmatch
import json
import tomllib
from pathlib import Path

import pytest

from nerd import install as nerd_install
from nerd.cli import app
from nerd.errors import NerdUserError

ROOT = Path(__file__).resolve().parents[1]


def _receipt(prefix: Path, git: str) -> Path:
    prefix.mkdir(parents=True, exist_ok=True)
    (prefix / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "nerd", git = "%s" }]\npython = "3.12"\n' % git)
    return prefix


@pytest.fixture
def not_a_checkout(monkeypatch):
    monkeypatch.setattr(nerd_install, "_checkout_root", lambda: None)


def test_uv_install_follows_the_default_branch(tmp_path, not_a_checkout):
    here = nerd_install.detect(_receipt(tmp_path / "nerd", nerd_install.REPO))
    assert (here.kind, here.source, here.ref) == ("uv", nerd_install.REPO, None)
    assert nerd_install.upgrade_command(here, uv="/bin/uv") == ["/bin/uv", "tool", "upgrade", "nerd"]


def test_uv_install_pinned_to_a_tag(tmp_path, not_a_checkout):
    here = nerd_install.detect(_receipt(tmp_path / "nerd", nerd_install.REPO + "?rev=v0.3.1"))
    assert (here.source, here.ref) == (nerd_install.REPO, "v0.3.1")
    assert nerd_install.upgrade_command(here, "latest", uv="/bin/uv") == [
        "/bin/uv", "tool", "install", "--python", nerd_install.PYTHON, "nerd @ git+%s" % nerd_install.REPO]
    assert nerd_install.upgrade_command(here, "v0.3.0", uv="/bin/uv")[-1] == "nerd @ git+%s@v0.3.0" % nerd_install.REPO


def test_a_checkout_or_pip_install_is_not_upgraded(tmp_path, monkeypatch):
    checkout = nerd_install.detect(tmp_path)
    assert checkout.kind == "checkout"  # the tests run from a checkout
    with pytest.raises(NerdUserError, match="git checkout"):
        nerd_install.upgrade_command(checkout, uv="/bin/uv")
    monkeypatch.setattr(nerd_install, "_checkout_root", lambda: None)
    plain = nerd_install.detect(tmp_path)
    assert plain.kind == "pip"
    with pytest.raises(NerdUserError) as err:
        nerd_install.upgrade_command(plain, uv="/bin/uv")
    assert nerd_install.INSTALL_LINE in err.value.hint


def test_newest_version_is_asked_only_of_the_lab_repository():
    assert nerd_install.latest_version(source="file:///somewhere/nerd") is None
    assert nerd_install.version_tuple("0.3.10") > nerd_install.version_tuple("0.3.9")


def test_upgrade_dry_run_json(cli_runner, tmp_path, monkeypatch, not_a_checkout):
    here = nerd_install.detect(_receipt(tmp_path / "nerd", nerd_install.REPO))
    monkeypatch.setattr(nerd_install, "detect", lambda: here)
    monkeypatch.setattr(nerd_install, "find_uv", lambda: "/bin/uv")
    result = cli_runner.invoke(app, ["upgrade", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["kind"] == "uv" and payload["command"] == ["/bin/uv", "tool", "upgrade", "nerd"]


def test_every_data_file_in_the_package_ships_in_the_wheel():
    """A non-editable install (uv tool install) gets only what package-data names."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
    missing = []
    for path in (ROOT / "nerd").rglob("*"):
        if not path.is_file() or path.suffix in (".py", ".pyc") or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(ROOT)
        covered = False
        for package, patterns in data.items():
            pkg_dir = ROOT / package.replace(".", "/")
            if pkg_dir in path.parents:
                inner = path.relative_to(pkg_dir).as_posix()
                covered |= any(fnmatch.fnmatch(inner, p) or fnmatch.fnmatch(inner, p.replace("**/", ""))
                               for p in patterns)
        if not covered:
            missing.append(str(rel))
    assert not missing, "add these to [tool.setuptools.package-data]: %s" % missing


def test_web_app_dependencies_are_not_optional():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    names = {dep.split(">")[0].split("=")[0].strip() for dep in project["dependencies"]}
    assert {"fastapi", "uvicorn"} <= names


def test_the_lab_folder_is_found_in_a_team_dropbox(tmp_path):
    from nerd.settings.lab import LUCKSLAB_IN_DROPBOX, find_lab_folder

    home = tmp_path / "home"
    member = home / "LucksLab Dropbox" / "Ada Lovelace"
    member.mkdir(parents=True)
    (home / ".dropbox").mkdir()
    (home / ".dropbox" / "info.json").write_text(json.dumps({"business": {"path": str(member)}}))
    assert find_lab_folder(home) is None
    lab = home / "LucksLab Dropbox" / LUCKSLAB_IN_DROPBOX
    lab.mkdir(parents=True)
    (lab / "lab.toml").write_text('[lab]\nname = "Lucks Lab"\n')
    assert find_lab_folder(home) == lab


def test_the_lab_folder_is_found_in_cloud_storage(tmp_path):
    from nerd.settings.lab import LUCKSLAB_IN_DROPBOX, find_lab_folder

    lab = tmp_path / "Library" / "CloudStorage" / "Dropbox-LucksLab" / LUCKSLAB_IN_DROPBOX
    lab.mkdir(parents=True)
    (lab / "lab.toml").write_text('[lab]\nname = "Lucks Lab"\n')
    assert find_lab_folder(tmp_path) == lab
