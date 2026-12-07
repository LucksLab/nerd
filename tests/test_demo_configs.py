"""The shipped demo configs parse, validate and point at files that exist."""

from pathlib import Path

import pytest

from nerd.configuration import resolve_config, validate_config
from nerd.project import load_project

DEMO = Path(__file__).resolve().parents[1] / "demo_folder"
CONFIGS = sorted(
    path for path in DEMO.rglob("*.yaml")
    if "demo_data" not in path.parts and "outputs" not in path.parts
)


def test_demo_is_a_project():
    assert load_project(DEMO).name == "nerd-demo"


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: str(p.relative_to(DEMO)))
def test_demo_config_validates_with_existing_inputs(config, monkeypatch):
    monkeypatch.chdir(config.parent)  # cwd is irrelevant, but keep it inside the demo
    cfg, project = resolve_config(config)
    assert project is not None and project.root == DEMO.resolve()
    assert "output_dir" not in (cfg.authored.get("run") or {})
    validate_config(cfg, check_inputs=True)
    text = config.read_text()
    assert "search_roots" not in text
