"""A temp experiment for the sample-draft tests, and the web API in front of it.

``draft_experiment`` makes an experiment owned by :data:`OWNER` (whose user
config it writes), with a FASTQ folder of six pairs named in two styles, so
two patterns are needed to read every name. ``api_experiment`` adds a
``TestClient`` over :func:`nerd.api.app.create_app` and the experiment's
``exp_`` ID.

``fill_details`` gives the draft everything an import needs (a staged
construct, buffer and sequencing run, and the probe columns), and
``ready_draft`` runs every step up to the import.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from nerd.services import draft as draft_service

OWNER = "abc123"
OTHER = "xyz789"

#: Three time points of one group, in each of two naming styles.
DASH_NAMES = ["01-wt-25c-a-1-p", "02-wt-25c-a-2-p", "03-wt-25c-a-3-m"]
UNDERSCORE_NAMES = ["04_wt_37C_rep2_tp1_p", "05_wt_37C_rep2_tp2_p", "06_wt_37C_rep2_tp3_m"]
NAMES = DASH_NAMES + UNDERSCORE_NAMES
DASH = "[id]-[construct]-[temp]c-[replicate]-[tp_num]-[treated]"
UNDERSCORE = "[id]_[construct]_[temp]C_rep[replicate]_tp[tp_num]_[treated]"

QUEST_DIR = "/projects/b1044/Sequencing/run1"
QUEST_EXECUTOR = (
    '\n[executors.quest]\ntype = "ssh_slurm"\nhost = "quest-nerd"\n'
    'remote_base_dir = "/scratch/abc123/nerd-runs"\n'
)


def fastq_names(names: List[str] = NAMES) -> List[str]:
    return ["%s_%s.fastq.gz" % (name, read) for name in names for read in ("R1", "R2")]


def write_user_config(netid: str = OWNER, *, lab: Optional[Path] = None) -> Path:
    """The test's user config (NERD_CONFIG, which conftest points into a temp HOME), keeping its other tables."""
    from nerd.settings.user import load_user_config, save_user_config

    config = load_user_config()
    config.name, config.netid = "Test Person", netid
    if lab is not None:
        config.lab_path = Path(lab)
    save_user_config(config)
    return Path(os.environ["NERD_CONFIG"])


def join_lab(tmp_path: Path) -> Path:
    """A new lab (as `nerd lab init` makes it), joined in the user config; returns its folder."""
    from nerd.settings.lab import init_lab

    root = init_lab(tmp_path / "lab", name="Test Lab").root
    write_user_config(load_netid(), lab=root)
    return Path(root)


def load_netid() -> str:
    from nerd.settings.user import load_user_config

    return load_user_config().netid or OWNER


def draft_experiment(tmp_path: Path, *, quest: bool = False) -> Path:
    """A new experiment (yours) with a fastq/ folder; returns its root."""
    from nerd.services.projects import project_new

    write_user_config()
    made = project_new(tmp_path / "EKC.07.00.000")
    root = Path(made["experiment_root"])
    if quest:
        toml = root / ".nerd" / "experiment.toml"
        toml.write_text(toml.read_text(encoding="utf-8") + QUEST_EXECUTOR, encoding="utf-8")
    fastq = root / "fastq"
    fastq.mkdir()
    for name in fastq_names():
        (fastq / name).write_text("@r\nA\n+\nI\n", encoding="utf-8")
    return root


#: Its numbering: a 5' primer base, two target bases and a 3' primer base.
CONSTRUCT = {"family": "fam", "name": "WT", "version": "1", "sequence": "aCGu", "disp_name": "wt",
             "nt_rows": [{"site": i, "base": b, "base_region": r}
                         for i, (b, r) in enumerate(zip("ACGU", "0112"), start=1)]}
BUFFER = {"name": "hepes", "disp_name": "HEPES_7.5", "pH": 7.5, "composition": "50 mM HEPES"}
RUN = {"run_name": "run1", "date": "260101", "sequencer": "MiSeq", "run_manager": "EKC"}
DETAILS = {"buffer": "HEPES_7.5", "probe": "dms", "probe_concentration": 0.0158, "RT": "MRT",
           "done_by": "EKC", "sequencing_run_name": "run1"}
LADDER = [0.0, 30.0, 60.0]


def fill_details(root: Path, *, construct: Optional[Dict[str, Any]] = None) -> None:
    """Stage the construct, buffer and run, and fill the columns no name holds."""
    staged = {"construct": [dict(construct or CONSTRUCT)], "buffer": [dict(BUFFER)], "sequencing_run": [dict(RUN)]}
    draft_service.update(root, revision=None, staged=staged)
    for column, value in DETAILS.items():
        draft_service.fill(root, column=column, value=value, revision=None)


def spoil_construct(root: Path, **changes: Any) -> None:
    """Change the staged construct in the draft file without the checks staging makes
    (as a draft saved before them, or a lab that changed since, would hold)."""
    with draft_service.editing(root) as draft:
        draft.catalog.staged["construct"][0].update(changes)


def ready_draft(root: Path, *, construct: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """List, read the names, fill the details, find the groups and give each its times."""
    draft_service.list_fastqs(root, revision=None, source="local", dir="fastq")
    draft_service.apply_patterns(root, [DASH, UNDERSCORE], revision=None)
    fill_details(root, construct=construct)
    found = draft_service.find_groups(root, revision=None)
    for group in found["draft"]["groups"]:
        draft_service.set_ladder(root, group["label"], revision=None, points=LADDER)
    return draft_service.get(root)


@dataclass
class ApiExperiment:
    client: Any
    root: Path
    exp: str

    def url(self, path: str = "") -> str:
        return "/api/experiments/%s/draft%s" % (self.exp, path)

    def draft(self) -> Dict[str, Any]:
        response = self.client.get(self.url())
        assert response.status_code == 200, response.text
        return response.json()

    def revision(self) -> int:
        return self.draft()["revision"]

    def post(self, path: str, body: Optional[Dict[str, Any]] = None, *, status: int = 200) -> Dict[str, Any]:
        """POST to a draft route, with the current revision unless the body names one."""
        payload = dict(body or {})
        payload.setdefault("revision", self.revision())
        response = self.client.post(self.url(path), json=payload)
        assert response.status_code == status, response.text
        return response.json()


def api_experiment(tmp_path: Path, *, quest: bool = False) -> ApiExperiment:
    from fastapi.testclient import TestClient

    from nerd.api.app import create_app
    from nerd.project import load_project

    root = draft_experiment(tmp_path, quest=quest)
    return ApiExperiment(client=TestClient(create_app()), root=root, exp=load_project(root).project_uuid)
