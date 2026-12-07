"""A temp demo experiment the web API can reach, for the who and runs API tests.

:func:`api_experiment` copies the read tests' demo project (tests/read_helpers.py:
the demo inputs, ekc's, smf's and abc's results, abc's running task) and
makes it an experiment opened on this computer: ``.nerd/experiment.toml``
(owner ekc, the stores' experiment ID), ekc as the person running the
server (``nerd setup``), the lab joined, and the folder first in
``[[recent_experiments]]``. conftest's autouse fixture has already moved
HOME and NERD_CONFIG into the test's temp folder, so nothing touches the
real user config.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from nerd.project import render_project_toml
from nerd.settings.user import remember_project, update_identity

from tests.read_helpers import PROJECT_UUID, DemoProject, copy_project, demo_project

EXP = PROJECT_UUID


@dataclass
class ApiExperiment:
    project: DemoProject
    client: Any

    @property
    def root(self) -> Path:
        return self.project.root

    @property
    def base(self) -> str:
        return "/api/experiments/%s" % EXP


def open_experiment(root: Path, *, owner: str = "ekc", name: str = "demo") -> None:
    """Write experiment.toml for the copied stores, and list the folder in the recent experiments."""
    path = root / ".nerd" / "experiment.toml"
    path.write_text(render_project_toml(name, owner=owner, project_uuid=PROJECT_UUID), encoding="utf-8")
    remember_project(root, name=name, project_uuid=PROJECT_UUID)


def make_api_experiment(tmp_path_factory, tmp_path: Path, *, me: str = "ekc") -> ApiExperiment:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from nerd.api import create_app

    project = copy_project(demo_project(tmp_path_factory), tmp_path)
    update_identity(name="E. K. C." if me == "ekc" else me.upper(), netid=me, lab_path=project.lab)
    open_experiment(project.root)
    return ApiExperiment(project, TestClient(create_app(dist=tmp_path / "no-ui")))


@pytest.fixture
def api_experiment(tmp_path_factory, tmp_path) -> ApiExperiment:
    """The demo experiment, opened by ekc (its owner), and a TestClient on the API."""
    return make_api_experiment(tmp_path_factory, tmp_path)


__all__ = ["EXP", "ApiExperiment", "api_experiment", "make_api_experiment", "open_experiment"]
