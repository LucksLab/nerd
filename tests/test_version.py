"""nerd.__version__ has a single source: pyproject.toml."""

import tomllib
from importlib import metadata
from pathlib import Path

import nerd

ROOT = Path(__file__).resolve().parent.parent


def test_version_matches_pyproject():
    with (ROOT / "pyproject.toml").open("rb") as handle:
        expected = tomllib.load(handle)["project"]["version"]
    assert nerd.__version__ == expected


def test_version_falls_back_without_package_metadata(monkeypatch):
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(nerd._metadata, "version", missing)
    assert nerd._read_version() == nerd.__version__


def test_no_other_module_defines_a_version():
    offenders = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "nerd").rglob("*.py")
        if path != ROOT / "nerd" / "__init__.py" and "__version__ =" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []
