"""People rows: the owner, and everyone an added_by or done_by names, copied into the project."""

from __future__ import annotations

from nerd.settings import registry
from nerd.settings.services import setup_user
from tests.inputs_helpers import RUN, make_lab, query, run, standard_lab, time_course


def _people(store):
    return {r["id"]: (r["netid"], r["name"]) for r in query(store, "SELECT * FROM people")}


def test_the_owner_and_the_people_rows_name_are_copied(tmp_path):
    lab = standard_lab(tmp_path)  # every entry added_by smf
    for name, netid in (("Edric Choi", "ekc"), ("Sarah Fox", "smf"), ("Lucy Lu", "ll")):
        registry.add_entry(lab, registry.person_entry(name=name, netid=netid), added_by=netid)
    rows = time_course(tmp_path)
    rows[0]["done_by"] = "EKC"        # the owner's netid, as the demo writes it
    rows[1]["done_by"] = "lucy lu"    # a name in the lab registry
    rows[2]["done_by"] = "ppl_ab"     # a person ID nobody registered
    rows[3]["done_by"] = "a student"  # nobody nerd can name: kept as written, no row
    store = tmp_path / "inputs.sqlite"
    report = run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab)
    assert report.ok and report.written, [i.line() for i in report.issues]

    assert _people(store) == {"ppl_ekc": ("ekc", "Edric Choi"), "ppl_smf": ("smf", "Sarah Fox"),
                              "ppl_ll": ("ll", "Lucy Lu"), "ppl_ab": ("ab", None)}
    assert report.counts["people"] == {"new": 4}
    # Every added_by in the store names a people row.
    missing = query(store, "SELECT c.added_by FROM constructs c LEFT JOIN people p ON p.id = c.added_by "
                           "WHERE p.id IS NULL")
    assert missing == []
    done_by = [r["done_by"] for r in query(store, "SELECT done_by FROM samples ORDER BY sample_name")]
    assert done_by == ["EKC", "lucy lu", "ppl_ab", "a student"]  # as written

    again = run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab)
    assert not again.written and again.counts["people"] == {"unchanged": 4}


def test_without_a_lab_entry_the_owner_name_comes_from_the_user_config(tmp_path, settings_home):
    setup_user(name="Edric Choi", netid="ekc")
    store = tmp_path / "inputs.sqlite"
    inputs = {"probes": [{"name": "dms"}, {"name": "etoh"}],
              "constructs": [{"name": "WT", "disp_name": "wt", "sequence": "ggacAUGCAUGCAUGCuucg"}],
              "buffers": [{"name": "pH7", "ph": 7}], "sequencing_runs": [RUN],
              "samples": time_course(tmp_path)}
    assert run(store, inputs, lab=False).written
    # Definitions in the import were added by the owner.
    assert _people(store) == {"ppl_ekc": ("ekc", "Edric Choi")}


def test_a_name_two_people_share_names_nobody(tmp_path):
    lab = make_lab(tmp_path, constructs=[{"name": "WT", "disp_name": "wt", "sequence": "ggacAUGCAUGCAUGCuucg"}],
                   buffers=[{"name": "pH7", "ph": 7.0}])
    for netid in ("jl1", "jl2"):
        registry.add_entry(lab, registry.person_entry(name="J Lee", netid=netid), added_by="smf")
    rows = time_course(tmp_path, done_by="J Lee")
    store = tmp_path / "inputs.sqlite"
    assert run(store, {"sequencing_runs": [RUN], "samples": rows}, lab=lab).written
    assert set(_people(store)) == {"ppl_ekc", "ppl_smf"}
