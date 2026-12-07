"""Registry references in an import: resolved against the lab, copied into the project."""

from __future__ import annotations

import pytest
import yaml

from nerd import ids
from nerd.settings import registry
from nerd.settings.services import lab_join
from tests.inputs_helpers import (
    RUN, SEQUENCE, codes, count, fastq_dir, issue, make_lab, query, run, sample, standard_lab,
    time_course,
)


def test_used_lab_entries_are_copied_into_the_project(tmp_path):
    lab = standard_lab(tmp_path)
    store = tmp_path / "proj" / ".nerd" / "inputs.sqlite"
    rows = time_course(tmp_path, additives="ZTP:1mM")
    report = run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab)
    assert report.ok and report.written, [i.line() for i in report.issues]

    statuses = {(item["kind"], item["name"]): item["status"] for item in report.registry}
    assert statuses == {("construct", "WT"): "copied", ("buffer", "pH7"): "copied",
                        ("probe", "dms"): "copied", ("probe", "etoh"): "copied",
                        ("additive", "ZTP"): "copied",
                        # A sequencing run is a lab entry too: this one is new to the lab.
                        ("sequencing_run", "run1"): "added_to_lab"}
    # Only what the samples use is copied: MgCl2 is in the lab but unused.
    assert [r["name"] for r in query(store, "SELECT name FROM additives")] == ["ZTP"]
    (construct,) = query(store, "SELECT * FROM constructs")
    assert construct["id"] == ids.construct_id(SEQUENCE) and construct["disp_name"] == "wt"
    assert construct["family"] is None and construct["added_by"] == "ppl_smf"
    sites = query(store, "SELECT site, base, base_region FROM nucleotides ORDER BY site")
    # The sequence's case gives the default numbering: lowercase flanks, UPPERCASE target.
    assert [r["site"] for r in sites] == list(range(1, len(SEQUENCE) + 1))
    assert "".join(str(r["base_region"]) for r in sites) == "0000" + "1" * 12 + "2222"
    (component,) = query(store, "SELECT name, concentration, unit FROM buffer_components")
    assert (component["name"], component["concentration"], component["unit"]) == ("MgCl2", 0.01, "M")
    (additive,) = query(store, "SELECT * FROM sample_additives LIMIT 1")
    assert (additive["additive_id"], additive["concentration"], additive["unit"]) == ("add_ztp", 1.0, "mM")


@pytest.mark.parametrize("construct", ["WT", "wt", ids.construct_id(SEQUENCE)])
def test_references_resolve_by_name_disp_name_or_id(tmp_path, construct):
    lab = standard_lab(tmp_path)
    folder = fastq_dir(tmp_path, ["s0"])
    row = sample("s0", folder, construct=construct, buffer="buf_ph7", probe="DMS", reaction_group=None)
    report = run(tmp_path / "inputs.sqlite", {"sequencing_runs": [RUN], "samples": [row]}, lab=lab,
                 dry_run=True)
    assert report.ok, [i.line() for i in report.issues]


def test_missing_entries_are_one_issue_each_with_every_row_using_them(tmp_path):
    lab = make_lab(tmp_path)  # probes only
    store = tmp_path / "inputs.sqlite"
    rows = time_course(tmp_path)
    report = run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab)
    assert not report.ok and not report.written and not store.exists()

    missing = [i for i in report.issues if i.code == "not_in_registry"]
    assert sorted((i.kind, i.name) for i in missing) == [("buffer", "pH7"), ("construct", "wt")]
    construct = next(i for i in missing if i.kind == "construct")
    assert construct.rows == [1, 2, 3, 4] and construct.section == "samples"
    assert construct.field == "construct"
    assert construct.fix == {"action": "add_to_registry", "kind": "construct", "name": "wt"}
    assert "nerd lab add construct" in construct.hint
    assert construct.line().startswith("samples rows 1, 2, 3, 4 construct: construct 'wt' is not in")


def test_without_a_lab_the_message_says_so(tmp_path):
    folder = fastq_dir(tmp_path, ["s0"])
    report = run(tmp_path / "inputs.sqlite", {"sequencing_runs": [RUN], "samples": [sample("s0", folder)]},
                 lab=False)
    assert "(no lab is joined)" in issue(report, "not_in_registry").message


def test_definitions_in_the_import_are_added_to_the_lab(tmp_path):
    lab = make_lab(tmp_path)
    store = tmp_path / "inputs.sqlite"
    inputs = {
        "constructs": [{"name": "WT", "disp_name": "wt", "sequence": SEQUENCE, "family": "test"}],
        "buffers": [{"name": "pH7", "pH": 7, "composition": "10 mM MgCl2, 50 mM HEPES"}],
        "additives": [{"name": "ZTP", "kind": "ligand", "default_unit": "uM"}],
        "sequencing_runs": [RUN],
        "samples": time_course(tmp_path, additives="ZTP:5"),
    }
    report = run(store, inputs, lab=lab)
    assert report.ok and report.written, [i.line() for i in report.issues]
    added = sorted(item["name"] for item in report.registry if item["status"] == "added_to_lab")
    assert added == ["WT", "ZTP", "pH7", "run1"]

    entry = yaml.safe_load((lab / "registry" / "buffers" / "buf_ph7.yaml").read_text())
    assert entry["components"] == [{"name": "HEPES", "concentration_m": 0.05},
                                   {"name": "MgCl2", "concentration_m": 0.01}]
    assert entry["added_by"] == "ekc"
    construct = yaml.safe_load((lab / "registry" / "constructs" / ("%s.yaml" % ids.construct_id(SEQUENCE)))
                               .read_text())
    assert construct["family"] == "test" and "sites" not in construct  # default numbering is not stored
    # The additive's default unit fills the unit the sample left out.
    (row,) = query(store, "SELECT DISTINCT concentration, unit FROM sample_additives")
    assert (row["concentration"], row["unit"]) == (5.0, "uM")
    assert query(store, "SELECT family FROM constructs")[0]["family"] == "test"


def test_without_a_lab_definitions_stay_in_the_experiment_with_a_warning(tmp_path):
    store = tmp_path / "inputs.sqlite"
    inputs = {"probes": [{"name": "dms"}, {"name": "etoh"}],
              "constructs": [{"name": "WT", "disp_name": "wt", "sequence": SEQUENCE}],
              "buffers": [{"name": "pH7", "ph": 7}], "sequencing_runs": [RUN],
              "samples": time_course(tmp_path)}
    report = run(store, inputs, lab=False)
    assert report.ok and report.written
    # dms and etoh are nerd's built-in probes, so they resolve without a lab.
    statuses = {item["name"]: item["status"] for item in report.registry}
    assert statuses == {"dms": "copied", "etoh": "copied", "WT": "experiment_only", "pH7": "experiment_only",
                        "run1": "experiment_only"}
    warning = issue(report, "no_lab")
    assert not warning.is_error and "2 registry entries" in warning.message
    assert "nerd lab join" in warning.hint
    assert count(store, "probes") == 2


def test_joining_a_lab_later_adds_the_project_definitions_to_it(tmp_path, settings_home):
    store = tmp_path / "inputs.sqlite"
    inputs = {"probes": [{"name": "dms"}, {"name": "etoh"}],
              "constructs": [{"name": "WT", "disp_name": "wt", "sequence": SEQUENCE}],
              "buffers": [{"name": "pH7", "ph": 7}], "sequencing_runs": [RUN],
              "samples": time_course(tmp_path)}
    assert run(store, inputs).written  # no lab joined: kept in the project
    lab = make_lab(tmp_path, probes=["dms"])
    lab_join(lab)

    report = run(store, inputs)
    assert report.ok and not report.written  # the store already has everything
    statuses = {item["name"]: item["status"] for item in report.registry}
    # etoh is built in, so it is not written into a lab that lacks it.
    assert statuses == {"dms": "unchanged", "etoh": "unchanged", "WT": "added_to_lab",
                        "pH7": "added_to_lab", "run1": "added_to_lab"}
    assert not (lab / "registry" / "probes" / "prb_etoh.yaml").exists()
    assert (lab / "registry" / "buffers" / "buf_ph7.yaml").is_file()


def test_a_definition_that_differs_from_the_lab_is_a_conflict(tmp_path):
    lab = standard_lab(tmp_path)
    store = tmp_path / "inputs.sqlite"
    inputs = {"buffers": [{"name": "pH7", "ph": 7.5}], "sequencing_runs": [RUN],
              "samples": time_course(tmp_path)}
    report = run(store, inputs, lab=lab)
    conflict = issue(report, "registry_conflict")
    assert conflict.is_error and conflict.kind == "buffer" and conflict.name == "pH7"
    assert "ph: 7.0 vs 7.5 (lab vs here)" in conflict.message and conflict.section == "buffers"
    assert not store.exists()
    # The lab entry is untouched.
    entry = yaml.safe_load((lab / "registry" / "buffers" / "buf_ph7.yaml").read_text())
    assert entry["ph"] == 7.0


def test_a_definition_that_only_adds_detail_to_the_lab_entry_warns(tmp_path):
    lab = standard_lab(tmp_path)
    inputs = {"constructs": [{"name": "WT", "disp_name": "wt", "sequence": SEQUENCE, "family": "4U"}],
              "sequencing_runs": [RUN], "samples": time_course(tmp_path)}
    report = run(tmp_path / "inputs.sqlite", inputs, lab=lab)
    assert report.ok and report.written
    assert issue(report, "registry_incomplete").severity == "warning"
    assert query(tmp_path / "inputs.sqlite", "SELECT family FROM constructs")[0]["family"] == "4U"


def test_an_entry_that_changed_in_the_lab_does_not_change_the_project_copy(tmp_path):
    lab = standard_lab(tmp_path)
    store = tmp_path / "inputs.sqlite"
    assert run(store, {"sequencing_runs": [RUN], "samples": time_course(tmp_path)}, lab=lab).written
    path = lab / "registry" / "buffers" / "buf_ph7.yaml"
    entry = yaml.safe_load(path.read_text())
    path.write_text(yaml.safe_dump(dict(entry, ph=8.0)))  # edited by hand, against the rules

    report = run(store, {"sequencing_runs": [RUN], "samples": time_course(tmp_path)}, lab=lab)
    conflict = issue(report, "registry_conflict")
    assert "in this experiment differs from the lab registry" in conflict.message
    assert query(store, "SELECT pH FROM buffers")[0]["pH"] == 7.0


def test_an_ambiguous_name_asks_for_the_id(tmp_path):
    lab = make_lab(tmp_path, constructs=[
        {"name": "WT", "disp_name": "wt", "sequence": SEQUENCE},
        {"name": "WT2", "disp_name": "wt", "sequence": "ggacAUGCAUGCAUGCAuucg"},
    ], buffers=[{"name": "pH7", "ph": 7.0}])
    report = run(tmp_path / "inputs.sqlite", {"sequencing_runs": [RUN], "samples": time_course(tmp_path)},
                 lab=lab, dry_run=True)
    ambiguous = issue(report, "ambiguous_reference")
    assert ambiguous.kind == "construct" and ambiguous.rows == [1, 2, 3, 4]


def test_a_missing_joined_lab_is_a_warning(tmp_path, settings_home):
    lab = standard_lab(tmp_path)
    lab_join(lab)
    (lab / "lab.toml").rename(lab / "moved.toml")
    folder = fastq_dir(tmp_path, ["s0"])
    report = run(tmp_path / "inputs.sqlite", {"sequencing_runs": [RUN], "samples": [sample("s0", folder)]},
                 dry_run=True)
    assert "lab_unavailable" in codes(report) and "not_in_registry" in codes(report)


def test_a_lab_entry_without_site_numbering_cannot_be_copied(tmp_path):
    lab = make_lab(tmp_path, buffers=[{"name": "pH7", "ph": 7.0}])
    # The lab takes IUPAC codes, which give no default site numbering.
    registry.add_entry(lab, registry.construct_entry(name="WT", disp_name="wt", sequence="ggACGNACGUcc"),
                       added_by="smf")
    report = run(tmp_path / "inputs.sqlite", {"sequencing_runs": [RUN], "samples": time_course(tmp_path)},
                 lab=lab, dry_run=True)
    assert "has no site numbering" in issue(report, "registry_conflict").message


def test_nt_info_gives_a_construct_its_numbering(tmp_path):
    nt_info = tmp_path / "configs" / "nt" / "wt.csv"
    nt_info.parent.mkdir(parents=True)
    bases = "ACGUACGU"
    nt_info.write_text("site,base,base_region\n" + "".join(
        "%d,%s,%d\n" % (site, base, region) for site, base, region in
        zip([-2, -1, 1, 2, 3, 4, 10, 11], bases, [0, 0, 1, 1, 1, 1, 2, 2])))
    store = tmp_path / "inputs.sqlite"
    inputs = {"constructs": [{"name": "WT", "disp_name": "wt", "sequence": bases, "nt_info": "nt/wt.csv",
                              "file": str(tmp_path / "configs" / "create.yaml")}],
              "buffers": [{"name": "pH7", "ph": 7}], "sequencing_runs": [RUN], "samples": time_course(tmp_path)}
    lab = make_lab(tmp_path)
    report = run(store, inputs, lab=lab)
    assert report.ok and report.written, [i.line() for i in report.issues]
    assert [r["site"] for r in query(store, "SELECT site FROM nucleotides ORDER BY site")] == \
        [-2, -1, 1, 2, 3, 4, 10, 11]
    entry = yaml.safe_load((lab / "registry" / "constructs" / ("%s.yaml" % ids.construct_id(bases))).read_text())
    assert entry["sites"] == "-2..-1,1..4,10..11" and entry["regions"] == "00111122"


# ------------------------------------------------------------------ built-in probes

def test_builtin_probes_resolve_with_no_lab_and_no_definition(tmp_path):
    store = tmp_path / "inputs.sqlite"
    inputs = {"constructs": [{"name": "WT", "disp_name": "wt", "sequence": SEQUENCE}],
              "buffers": [{"name": "pH7", "ph": 7}], "sequencing_runs": [RUN],
              "samples": time_course(tmp_path)}
    report = run(store, inputs, lab=False)
    assert report.ok and report.written, [i.line() for i in report.issues]
    statuses = {item["name"]: item["status"] for item in report.registry}
    assert statuses["dms"] == "copied" and statuses["etoh"] == "copied"
    probes = {r["id"]: r["disp_name"] for r in query(store, "SELECT id, disp_name FROM probes")}
    assert probes == {"prb_dms": "DMS", "prb_etoh": "EtOH"}


def test_builtin_probes_fill_in_what_the_joined_lab_lacks(tmp_path):
    # The lab has its own dms but no etoh: the lab's dms wins, etoh comes from nerd.
    lab = make_lab(tmp_path, probes=["dms"],
                   constructs=[{"name": "WT", "disp_name": "wt", "sequence": SEQUENCE}],
                   buffers=[{"name": "pH7", "ph": 7}])
    store = tmp_path / "inputs.sqlite"
    report = run(store, {"sequencing_runs": [RUN], "samples": time_course(tmp_path)}, lab=lab)
    assert report.ok and report.written, [i.line() for i in report.issues]
    rows = {r["id"]: (r["disp_name"], r["added_by"]) for r in query(store, "SELECT * FROM probes")}
    assert rows["prb_dms"][1] == "ppl_smf"  # the lab's entry
    assert rows["prb_etoh"] == ("EtOH", None)  # nerd's built-in


def test_lab_init_writes_the_builtin_probes(tmp_path):
    from nerd.settings.services import lab_init

    result = lab_init(tmp_path / "lab", name="L")
    assert set(result["builtin_entries"]) >= {"prb_dms", "prb_etoh"}
    entry = yaml.safe_load((tmp_path / "lab" / "registry" / "probes" / "prb_dms.yaml").read_text())
    assert entry["name"] == "dms" and entry["added_by"] == "nerd"
