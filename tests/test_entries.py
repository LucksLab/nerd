"""Entry files: export constructs, buffers and sequencing runs, then import them in bulk."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import yaml

from nerd.errors import NerdUserError
from nerd.inputs import entries
from tests import helpers_api_create as h

#: A 0.2 construct numbered -2..-1 (5' primer), 1..3 and 5 (target: site 4 deleted), 6..7 (3' primer).
SEQ = "ggACGUcc"
SITES = [-2, -1, 1, 2, 3, 5, 6, 7]
REGIONS = "00111122"


def legacy_db(path: Path) -> Path:
    """A 0.2 nerd.sqlite with one construct (and its numbering), one buffer and one sequencing run."""
    conn = sqlite3.connect(str(path))
    conn.executescript("""
        CREATE TABLE meta_constructs (id INTEGER PRIMARY KEY, family TEXT, name TEXT, version TEXT,
                                      sequence TEXT, disp_name TEXT);
        CREATE TABLE meta_nucleotides (id INTEGER PRIMARY KEY, construct_id INTEGER, site INTEGER,
                                       base TEXT, base_region TEXT);
        CREATE TABLE meta_buffers (id INTEGER PRIMARY KEY, name TEXT, pH REAL, composition TEXT, disp_name TEXT);
        CREATE TABLE sequencing_runs (id INTEGER PRIMARY KEY, run_name TEXT, date TEXT, sequencer TEXT,
                                      run_manager TEXT);
    """)
    conn.execute("INSERT INTO meta_constructs VALUES (1, 'HIV-1_TAR', 'DEL4', '1', ?, 'del4')", (SEQ,))
    conn.executemany("INSERT INTO meta_nucleotides (construct_id, site, base, base_region) VALUES (1, ?, ?, ?)",
                     [(site, base.upper(), region) for site, base, region in zip(SITES, SEQ, REGIONS)])
    conn.execute("INSERT INTO meta_constructs VALUES (2, 'HIV-1_TAR', 'BAD', '1', 'ggACGUcc', 'bad')")
    conn.executemany("INSERT INTO meta_nucleotides (construct_id, site, base, base_region) VALUES (2, ?, ?, ?)",
                     [(i, "A", "1") for i in range(1, 9)])  # bases that are not the sequence's
    conn.execute("INSERT INTO meta_buffers VALUES (1, 'HIV_pH6.4', 6.4, '150 mM bis-tris, 25 mM NaCl', 'HIV_pH6.4')")
    conn.execute("INSERT INTO sequencing_runs VALUES (1, '260904_VH01990', '260904', 'NextSeq', 'EKC')")
    conn.commit()
    conn.close()
    return path


def test_export_from_a_02_database_keeps_the_numbering(tmp_path):
    skipped = []
    records = entries.from_database(legacy_db(tmp_path / "nerd.sqlite"), ["construct", "buffer", "sequencing_run"],
                                    skipped)
    assert skipped == ["construct bad: nt_info base 1 is A but the sequence has G there."]
    report = entries.export_entries(records, tmp_path / "out", source="nerd.sqlite")
    assert report.counts == {"construct": 1, "buffer": 1, "sequencing_run": 1}
    construct = yaml.safe_load((tmp_path / "out" / "del4.construct").read_text())
    assert construct == {"name": "DEL4", "disp_name": "del4", "family": "HIV-1_TAR", "version": "1",
                         "sequence": SEQ, "sites": "-2..-1,1..3,5..7", "regions": REGIONS}
    assert yaml.safe_load((tmp_path / "out" / "HIV_pH6.4.buffer").read_text())["ph"] == 6.4
    assert yaml.safe_load((tmp_path / "out" / "260904_VH01990.seqrun").read_text())["date"] == "260904"
    again = entries.export_entries(records, tmp_path / "out")
    assert again.written == [] and len(again.skipped) == 3


def test_files_and_folders_become_import_sections(tmp_path):
    (tmp_path / "a.construct").write_text("name: A\nsequence: ggACGUcc\nversion: 2\nnt_info: a.csv\n")
    (tmp_path / "b.buffer").write_text("name: b\nph: 7\ncomposition: 50 mM HEPES\n")
    (tmp_path / "notes.txt").write_text("not an entry")
    sections = entries.read_entry_files([tmp_path])
    construct = sections["constructs"][0]
    assert construct["version"] == "2" and construct["nt_info"] == str((tmp_path / "a.csv").resolve())
    assert construct["file"] == str((tmp_path / "a.construct").resolve()) and construct["row"] == 1
    assert sections["buffers"][0]["name"] == "b"
    with pytest.raises(NerdUserError, match="not an entry file"):
        entries.read_entry_files([tmp_path / "notes.txt"])
    (tmp_path / "c.construct").write_text("kind: buffer\nname: c\n")
    with pytest.raises(NerdUserError, match="its extension makes it a construct"):
        entries.read_entry_files([tmp_path / "c.construct"])


def _store_rows(root: Path, sql: str):
    conn = sqlite3.connect(str(root / ".nerd" / "inputs.sqlite"))
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def test_create_entries_imports_them_and_adds_constructs_and_buffers_to_the_lab(tmp_path):
    from nerd.services import inputs

    root = h.draft_experiment(tmp_path)
    lab = h.join_lab(tmp_path)
    skipped = []
    records = entries.from_database(legacy_db(tmp_path / "nerd.sqlite"), ["construct", "buffer", "sequencing_run"],
                                    skipped)
    entries.export_entries(records, tmp_path / "out")

    planned = inputs.create_entries([tmp_path / "out"], project=root, dry_run=True)
    assert planned.status == "dry_run"
    assert not [i for i in planned.plan["inputs"]["issues"] if i["severity"] == "error"]
    done = inputs.create_entries([tmp_path / "out"], project=root)
    assert done.status == "completed", done.summary
    assert _store_rows(root, "SELECT site, base_region FROM nucleotides ORDER BY site") == list(
        zip(SITES, REGIONS))
    assert _store_rows(root, "SELECT run_name FROM sequencing_runs") == [("260904_VH01990",)]
    construct = yaml.safe_load(next((lab / "registry" / "constructs").glob("con_*.yaml")).read_text())
    assert (construct["name"], construct["sites"], construct["regions"]) == ("DEL4", "-2..-1,1..3,5..7", REGIONS)
    assert list((lab / "registry" / "buffers").glob("buf_*.yaml"))


def test_create_entries_refuses_a_construct_the_lab_registered_differently(tmp_path):
    from nerd.services import inputs
    from nerd.settings.services import lab_add

    root = h.draft_experiment(tmp_path)
    h.join_lab(tmp_path)
    lab_add("construct", name="Other", sequence=SEQ)
    (tmp_path / "del4.construct").write_text("name: DEL4\nsequence: %s\n" % SEQ)
    planned = inputs.create_entries([tmp_path / "del4.construct"], project=root, dry_run=True)
    errors = [i for i in planned.plan["inputs"]["issues"] if i["severity"] == "error"]
    assert errors and errors[0]["code"] == "registry_conflict"
    assert errors[0]["file"] == str((tmp_path / "del4.construct").resolve())


def test_lab_import_adds_constructs_and_buffers_all_or_nothing(tmp_path):
    from nerd.settings.services import lab_add, lab_import

    lab = h.join_lab(tmp_path)
    skipped = []
    records = entries.from_database(legacy_db(tmp_path / "nerd.sqlite"), ["construct", "buffer", "sequencing_run"],
                                    skipped)
    entries.export_entries(records, tmp_path / "out")

    planned = lab_import([tmp_path / "out"], dry_run=True)
    assert planned["ok"] and not planned["written"]
    assert sorted(item["status"] for item in planned["entries"]) == ["added", "added", "added"]
    assert not list((lab / "registry" / "constructs").glob("con_*.yaml"))

    done = lab_import([tmp_path / "out"])
    assert done["written"]
    construct = yaml.safe_load(next((lab / "registry" / "constructs").glob("con_*.yaml")).read_text())
    assert construct["sites"] == "-2..-1,1..3,5..7"
    run = yaml.safe_load((lab / "registry" / "sequencing_runs" / "seq_260904-vh01990.yaml").read_text())
    assert (run["run_name"], run["date"], run["sequencer"]) == ("260904_VH01990", "260904", "NextSeq")
    assert sorted(item["status"] for item in lab_import([tmp_path / "out"])["entries"]) == [
        "unchanged", "unchanged", "unchanged"]
    (tmp_path / "late.seqrun").write_text("run_name: 260904_VH01990\ndate: 260905\nsequencer: NextSeq\n"
                                          "run_manager: EKC\n")
    clash = lab_import([tmp_path / "late.seqrun"])
    assert not clash["ok"] and "date: '260904' vs '260905'" in clash["errors"][0]["error"]

    (tmp_path / "other.construct").write_text("name: Other\nsequence: ggACGUUcc\n")
    (tmp_path / "clash.construct").write_text("name: Clash\nsequence: %s\n" % SEQ)
    refused = lab_import([tmp_path / "other.construct", tmp_path / "clash.construct"])
    assert not refused["ok"] and not refused["written"]
    assert "different content" in refused["errors"][0]["error"]
    assert len(list((lab / "registry" / "constructs").glob("con_*.yaml"))) == 1


def test_export_entries_command_writes_files_from_an_old_database(tmp_path):
    from typer.testing import CliRunner

    from nerd.cli import app

    result = CliRunner().invoke(app, ["export", "entries", "--from-db", str(legacy_db(tmp_path / "nerd.sqlite")),
                                      "-o", str(tmp_path / "out"), "--kind", "construct,seqrun"])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["260904_VH01990.seqrun", "del4.construct"]
    assert "skipped: construct bad" in result.output


def test_web_stages_entry_files(tmp_path):
    api = h.api_experiment(tmp_path)
    h.join_lab(tmp_path)
    skipped = []
    records = entries.from_database(legacy_db(tmp_path / "nerd.sqlite"), ["construct", "buffer", "sequencing_run"],
                                    skipped)
    entries.export_entries(records, tmp_path / "out")
    (tmp_path / "out" / "broken.construct").write_text("name: Broken\n")
    out = api.post("/stage-files", {"paths": [str(tmp_path / "out")]})
    assert sorted(item["value"] for item in out["result"]["staged"]) == ["260904_VH01990", "HIV_pH6.4", "del4"]
    assert [error["file"] for error in out["result"]["errors"]] == [str((tmp_path / "out" / "broken.construct").resolve())]
    construct = out["draft"]["staged"]["construct"][0]
    assert [row["site"] for row in construct["nt_rows"]] == SITES
    assert "".join(row["base_region"] for row in construct["nt_rows"]) == REGIONS


def test_assign_a_construct_from_the_lab_or_another_experiment(tmp_path):
    from nerd.project import load_project
    from nerd.settings.services import lab_add
    from nerd.settings.user import remember_project

    # Another experiment of yours imported construct wt (numbered 0112).
    other = h.draft_experiment(tmp_path / "other")
    h.ready_draft(other)
    assert draft_service_import(other)["ok"]
    remember_project(other, name="older run", project_uuid=load_project(other).project_uuid)
    h.join_lab(tmp_path)
    lab_add("construct", name="HIVwt", sequence=SEQ)

    api = h.api_experiment(tmp_path / "this")
    api.post("/list", {"source": "local", "dir": "fastq"})
    api.post("/patterns/apply", {"patterns": [h.DASH, h.UNDERSCORE]})
    assert api.draft()["resolution"]["construct"] == {"wt": "missing"}

    known = api.client.get(api.url("/constructs")).json()["constructs"]
    by_name = {item["disp_name"]: item for item in known}
    assert by_name["HIVwt"]["sources"] == [{"kind": "lab"}] and not by_name["HIVwt"]["copy"]
    older = by_name["wt"]
    assert older["copy"] and older["sources"][0]["experiment"] == "older run"

    out = api.post("/assign", {"value": "wt", "key": older["key"]})
    picked = {k: older[k] for k in ("key", "id", "disp_name", "name", "sources")}
    assert out["result"] == {"value": "wt", "ref": "wt", "rows": 6, "staged": True, "entity_type": "construct",
                             "entry": picked, "construct": picked}
    staged = out["draft"]["staged"]["construct"][0]
    assert "".join(row["base_region"] for row in staged["nt_rows"]) == "0112"
    assert out["draft"]["resolution"]["construct"] == {"wt": "staged"}

    out = api.post("/assign", {"value": "wt", "key": by_name["HIVwt"]["key"]})
    assert out["result"]["ref"] == "HIVwt" and out["result"]["rows"] == 6
    assert out["draft"]["resolution"]["construct"] == {"HIVwt": "db"}
    api.post("/assign", {"value": "nope", "key": by_name["HIVwt"]["key"]}, status=404)


def draft_service_import(root):
    from nerd.services import draft as draft_service

    return draft_service.import_samples(root, revision=None)


def test_a_lab_sequencing_run_is_copied_into_an_experiment_whose_samples_name_it(tmp_path):
    from nerd.services import draft as draft_service
    from nerd.settings.services import lab_add

    root = h.draft_experiment(tmp_path)
    h.join_lab(tmp_path)
    lab_add("sequencing_run", run_name="run1", date="260101", sequencer="MiSeq", run_manager="EKC")
    draft_service.list_fastqs(root, revision=None, source="local", dir="fastq")
    draft_service.apply_patterns(root, [h.DASH, h.UNDERSCORE], revision=None)
    staged = {"construct": [dict(h.CONSTRUCT)], "buffer": [dict(h.BUFFER)]}  # no sequencing run staged
    draft_service.update(root, revision=None, staged=staged)
    for column, value in h.DETAILS.items():
        draft_service.fill(root, column=column, value=value, revision=None)
    assert draft_service.get(root)["resolution"]["sequencing_run_name"] == {"run1": "db"}
    found = draft_service.find_groups(root, revision=None)
    for group in found["draft"]["groups"]:
        draft_service.set_ladder(root, group["label"], revision=None, points=h.LADDER)
    imported = draft_service.import_samples(root, revision=None)
    assert imported["ok"], imported
    assert _store_rows(root, "SELECT id, run_name, date FROM sequencing_runs") == [("seq_run1", "run1", "260101")]

    # A run the lab has with another date is refused when it is added to the draft.
    from nerd.errors import ConflictError

    with pytest.raises(ConflictError, match="already exists in the experiment or lab registry but differs in: date"):
        draft_service.stage(root, entity_type="sequencing_run", revision=None,
                            record=dict(h.RUN, date="260102", run_name="run1"))


def test_lab_add_seqrun_command(tmp_path):
    from typer.testing import CliRunner

    from nerd.cli import app

    lab = h.join_lab(tmp_path)
    args = ["lab", "add", "seqrun", "--run-name", "260904_VH01990", "--date", "260904", "--sequencer", "NextSeq",
            "--run-manager", "EKC"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "added sequencing_run seq_260904-vh01990 (260904_VH01990)" in result.output
    assert (lab / "registry" / "sequencing_runs" / "seq_260904-vh01990.yaml").is_file()
    listed = CliRunner().invoke(app, ["lab", "registry", "list", "seqruns"])
    assert "260904, NextSeq, EKC" in listed.output


def test_create_entries_refuses_a_sequencing_run_the_lab_has_with_another_date(tmp_path):
    from nerd.services import inputs
    from nerd.settings.services import lab_add

    root = h.draft_experiment(tmp_path)
    h.join_lab(tmp_path)
    lab_add("sequencing_run", run_name="run9", date="260101", sequencer="MiSeq", run_manager="EKC")
    (tmp_path / "run9.seqrun").write_text("run_name: run9\ndate: 260102\nsequencer: MiSeq\nrun_manager: EKC\n")
    planned = inputs.create_entries([tmp_path / "run9.seqrun"], project=root, dry_run=True)
    errors = [i for i in planned.plan["inputs"]["issues"] if i["severity"] == "error"]
    assert [e["code"] for e in errors] == ["registry_conflict"]
    assert "with date 260101" in errors[0]["message"]
    assert errors[0]["file"] == str((tmp_path / "run9.seqrun").resolve())


def test_site_numbers_must_increase_along_the_sequence(tmp_path):
    """0.2 let an inserted base be numbered out of order (99 between 2 and 3); its rows stayed in
    sequence order. nerd writes ShapeMapper's reference in site order, so that numbering is refused."""
    from nerd.inputs import nucleotides as nt

    with pytest.raises(ValueError, match="base 3 is site 99 and base 4 is site 3"):
        nt.expand("ACGUA", "1..2,99,3..4", "11111")
    path = tmp_path / "nerd.sqlite"
    conn = sqlite3.connect(str(path))
    conn.executescript("""
        CREATE TABLE meta_constructs (id INTEGER PRIMARY KEY, family TEXT, name TEXT, version TEXT,
                                      sequence TEXT, disp_name TEXT);
        CREATE TABLE meta_nucleotides (id INTEGER PRIMARY KEY, construct_id INTEGER, site INTEGER,
                                       base TEXT, base_region TEXT);
    """)
    conn.execute("INSERT INTO meta_constructs VALUES (1, 'f', 'INS', '1', 'gACUGc', 'INS')")
    conn.executemany("INSERT INTO meta_nucleotides (construct_id, site, base, base_region) VALUES (1, ?, ?, ?)",
                     [(-1, "G", "0"), (1, "A", "1"), (2, "C", "1"), (99, "U", "1"), (3, "G", "1"), (4, "C", "2")])
    conn.commit()
    conn.close()
    skipped = []
    assert entries.from_database(path, ["construct"], skipped) == []
    assert skipped == ["construct INS: site numbers must increase along the sequence, but base 4 is site 99 "
                       "and base 5 is site 3. Number an inserted base in order and shift the sites on one "
                       "side of it."]


def test_assign_a_buffer_from_the_lab_or_another_experiment(tmp_path):
    from nerd.project import load_project
    from nerd.settings.services import lab_add
    from nerd.settings.user import remember_project

    # Another experiment of yours imported buffer HEPES_7.5.
    other = h.draft_experiment(tmp_path / "other")
    h.ready_draft(other)
    assert draft_service_import(other)["ok"]
    remember_project(other, name="older run", project_uuid=load_project(other).project_uuid)
    h.join_lab(tmp_path)
    lab_add("buffer", name="bistris_6.5", ph=6.5, components=["bistris=50mM"])

    api = h.api_experiment(tmp_path / "this")
    api.post("/list", {"source": "local", "dir": "fastq"})
    api.post("/patterns/apply", {"patterns": [h.DASH, h.UNDERSCORE]})
    api.post("/fill", {"column": "buffer", "value": "pH7.5"})
    assert api.draft()["resolution"]["buffer"] == {"pH7.5": "missing"}

    response = api.client.get(api.url("/known/buffer"))
    assert response.status_code == 200, response.text
    by_name = {item["disp_name"]: item for item in response.json()["entries"]}
    assert by_name["bistris_6.5"]["sources"] == [{"kind": "lab"}] and by_name["bistris_6.5"]["ph"] == 6.5
    older = by_name["HEPES_7.5"]
    assert older["copy"] and older["composition"] == "50 mM HEPES" and older["ph"] == 7.5

    out = api.post("/assign", {"entity_type": "buffer", "value": "pH7.5", "key": older["key"]})
    assert (out["result"]["ref"], out["result"]["rows"], out["result"]["staged"]) == ("HEPES_7.5", 6, True)
    assert out["draft"]["staged"]["buffer"][0]["composition"] == "50 mM HEPES"
    assert out["draft"]["resolution"]["buffer"] == {"HEPES_7.5": "staged"}

    out = api.post("/assign", {"entity_type": "buffer", "value": "HEPES_7.5", "key": by_name["bistris_6.5"]["key"]})
    assert out["draft"]["resolution"]["buffer"] == {"bistris_6.5": "db"}
    api.post("/assign", {"entity_type": "sequencing_run", "value": "run1", "key": "x"}, status=400)
    assert api.client.get(api.url("/known/probe")).status_code == 400
