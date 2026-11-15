import pytest

from nerd.pipeline.runners import local as local_mod
from nerd.pipeline.runners.local import LocalRunner


def test_local_runner_honours_pipefail(tmp_path):
    # Under dash (/bin/sh on Debian/Ubuntu) `set -o pipefail` is an error or a
    # no-op; under bash it makes the failing pipeline stage visible.
    rc = LocalRunner().run("set -o pipefail; false | true", tmp_path)
    assert rc != 0


def test_local_runner_uses_bash_not_posix_sh(tmp_path):
    # Process substitution is a bash-only feature that /bin/sh rejects
    # (dash, and bash in POSIX mode as on macOS).
    rc = LocalRunner().run("cat <(echo hello)", tmp_path)
    assert rc == 0
    assert (tmp_path / "command.log").read_text().strip() == "hello"


def test_local_runner_falls_back_to_bash_on_path(monkeypatch):
    monkeypatch.setattr(local_mod.os.path, "exists", lambda p: False)
    monkeypatch.setattr(local_mod.shutil, "which", lambda name: "/opt/bin/bash")
    assert local_mod._resolve_bash() == "/opt/bin/bash"


def test_local_runner_errors_without_bash(monkeypatch, tmp_path):
    monkeypatch.setattr(local_mod.os.path, "exists", lambda p: False)
    monkeypatch.setattr(local_mod.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="requires bash"):
        LocalRunner().run("true", tmp_path)
