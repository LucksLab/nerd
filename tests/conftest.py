import pytest
from typer.testing import CliRunner


@pytest.fixture
def cli_runner():
    """Reusable Typer CLI runner with stderr merged into stdout for assertions."""
    return CliRunner()


@pytest.fixture(autouse=True)
def _isolated_user_settings(tmp_path_factory, monkeypatch):
    """Keep every test away from the developer's real user config and lab.

    nerd reads the user config (and the lab it names) whenever it loads a
    project, so without this a developer's ``~/.config/nerd/config.toml``
    could change test results, and ``nerd init`` would add test projects to
    their recent list. HOME moves too, for anything else under ``~``. The
    ``ssh -G`` lookup behind ``{user}`` is replaced, because ssh reads the
    real ``~/.ssh/config`` whatever HOME says; tests that need it pass
    their own.
    """
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("NERD_CONFIG", str(home / ".config" / "nerd" / "config.toml"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr("nerd.settings.resolve.ssh_config_user", lambda host: None)
    return home


@pytest.fixture
def settings_home(tmp_path, monkeypatch):
    """HOME and NERD_CONFIG inside this test's tmp_path; returns the config path."""
    home = tmp_path / "home"
    home.mkdir()
    config = home / ".config" / "nerd" / "config.toml"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("NERD_CONFIG", str(config))
    return config
