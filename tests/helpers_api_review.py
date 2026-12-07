"""A demo experiment for the review services and routes (B3b).

:func:`review_project` copies the read layer's demo experiment
(:mod:`tests.read_helpers`: ekc, smf and abc's results on the demo inputs)
into a test's folder and gives it the ``.nerd/experiment.toml`` the services
need, owned by ekc. :func:`review_client` serves it through the API, with
the experiment registered under its ID and the person chosen per test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from nerd.project import render_project_toml

from tests.read_helpers import PROJECT_UUID, DemoProject, copy_project, demo_project


def review_project(tmp_path_factory, tmp_path: Path) -> DemoProject:
    """A copy of the demo experiment that a test may change, with its experiment.toml."""
    project = copy_project(demo_project(tmp_path_factory), tmp_path)
    toml = project.root / ".nerd" / "experiment.toml"
    toml.write_text(render_project_toml("review-demo", owner="ekc", project_uuid=PROJECT_UUID), encoding="utf-8")
    return project


class Client:
    """A FastAPI TestClient on the review routes, and who it acts as."""

    def __init__(self, project: DemoProject, monkeypatch, person: str = "ekc") -> None:
        from fastapi.testclient import TestClient

        from nerd.api import app as api_app
        from nerd.api import deps

        self.project = project
        self.person = person
        monkeypatch.setattr(deps, "known_experiments", lambda: {PROJECT_UUID: project.root})
        monkeypatch.setattr(deps, "current_person", lambda: self.person)
        self.http = TestClient(api_app.create_app())
        self.e = PROJECT_UUID

    def as_person(self, person: str) -> "Client":
        self.person = person
        return self

    def get(self, path: str, **kwargs):
        return self.http.get("/api" + path, **kwargs)

    def post(self, path: str, json: Optional[dict] = None, **kwargs):
        return self.http.post("/api" + path, json=json, **kwargs)

    def delete(self, path: str, **kwargs):
        return self.http.delete("/api" + path, **kwargs)


def review_client(project: DemoProject, monkeypatch, person: str = "ekc") -> Client:
    return Client(project, monkeypatch, person)


__all__ = ["review_project", "review_client", "Client", "PROJECT_UUID"]
