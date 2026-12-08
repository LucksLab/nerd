"""The review loop (B3b): results, verdicts, staged drops, refits, history and accepted results.

Reads go through an experiment reader and write nothing. Every write goes to
the acting person's own results file, in one transaction with its history
event, under the writer lease (:class:`nerd.steps.stores.ResultsWriter`).

**Verdicts (S1, D1).** :func:`accept` marks a result ``picked``, :func:`unaccept`
clears the mark, :func:`reject` marks it ``rejected``. Only the result's
owner may (:class:`~nerd.store.errors.PickError`, HTTP 403). A result is
*accepted* when it is the current version of its lineage (the highest
usable version that is not rejected) and its owner picked it; a mut_count
result with status ``completed`` counts as accepted without a pick (S2,
computed, never stored). Accepting anything but the current version is
refused (:class:`StaleResult`, 409), as is accepting a result that is still
running; a failed result has nothing to accept. :func:`accept` is the one
entry point the UI's accept goes through, so saving to the lab (A6) can
join it there.

**Staged drops (S3).** :func:`stage` records a sample (a whole time point)
or one point (sample, site, valtype) to leave out of a group's next fit;
without a group a sample is staged in every time-axis group that holds it.
:func:`refit` runs timecourse on the group with the person's staged rows
turned into ``exclude`` and ``outliers`` of a new version (and, optionally,
the k_deg reference the person chose as ``kdeg_seed``), and records why in
the new version's ``settings.notes`` (out of the settings hash, D3). It
starts the run as ``POST /experiments/{e}/run`` does and returns its task
ID; the rows it uses carry that ID until the task ends, and are then
deleted if the result is usable (with the ``refit`` event) or wait for the
next refit if not. The new result's ``changes`` say what the refit did.

**History (S8).** Events are appended by these services only: accept,
unaccept, reject, stage_drop, unstage_drop and refit (``save`` is A6's).
:func:`history` merges every person's file with the ``run`` entries it
derives at read time from the task rows (``core_tasks``), newest first.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from nerd import ids
from nerd.errors import ConflictError, NerdUserError, NotFoundError, NotOwnerError
from nerd.read import progress as P
from nerd.services import payloads as PL
from nerd.services.common import ProjectLike, find_project, open_reader, open_session


class ReviewNotFound(NotFoundError):
    """No such result, group, sample or staged drop (the API answers 404)."""


class StaleResult(ConflictError):
    """A verdict on a result that is not the current version or still running, a drop a running refit
    uses, or a second refit of a group while one runs (the API answers 409)."""


#: Order of steps in lists.
STEP_ORDER = {"mut_count": 0, "timecourse": 1, "nmr_kinetic_fit": 2, "tempgrad": 3}
USABLE = ("completed", "completed_with_warnings")
ACTIVE = ("pending", "running")


def _netid(owner: Any) -> str:
    text = str(owner or "")
    return text[4:] if text.startswith("ppl_") else text


def _natural(text: Any) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text or "")))


def _json(text: Any) -> Any:
    try:
        return json.loads(text) if text else {}
    except (TypeError, ValueError):
        return {}


@contextmanager
def _reading(project: ProjectLike) -> Iterator[Tuple[Path, Any]]:
    root, conn = open_reader(project)
    try:
        yield root, conn
    finally:
        conn.close()


def _settings(project: ProjectLike) -> Any:
    try:
        return find_project(project).settings
    except NerdUserError:
        return None


def thresholds(project: ProjectLike) -> Dict[str, Dict[str, Any]]:
    """The review checks' thresholds for this experiment, each with its source (D4)."""
    return PL.review_thresholds(_settings(project))


def people(conn) -> Dict[str, Dict[str, Any]]:
    """people.id -> {id, netid, name} for everyone the experiment knows, and every results file's owner."""
    found = {str(r["id"]): {"id": str(r["id"]), "netid": str(r["netid"]), "name": r["name"] or str(r["netid"])}
             for r in conn.execute("SELECT id, netid, name FROM temp.people")}
    for (owner,) in conn.execute("SELECT DISTINCT owner FROM temp.results UNION SELECT DISTINCT owner FROM "
                                 "temp.events UNION SELECT DISTINCT owner FROM temp.core_tasks WHERE owner IS NOT NULL"):
        if owner and owner not in found:
            found[str(owner)] = {"id": str(owner), "netid": _netid(owner), "name": _netid(owner)}
    return found


def _header(conn, result_id: str) -> Dict[str, Any]:
    row = conn.execute("SELECT * FROM temp.v_results WHERE result_id = ? ORDER BY source = 'results' DESC LIMIT 1",
                       (result_id,)).fetchone()
    if row is None:
        raise ReviewNotFound("There is no result %s in this experiment." % result_id,
                             hint="GET /experiments/{e}/results lists the result IDs.")
    return dict(row)


def _lineage(conn, header: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [dict(r) for r in conn.execute(
        "SELECT result_id, step, subject_kind, subject_id, owner, version, status, pick, qc_warn, qc_fail, "
        "created_at FROM temp.v_results WHERE step = ? AND subject_kind = ? AND subject_id = ? AND owner = ?",
        (header["step"], header["subject_kind"], header["subject_id"], header["owner"]))]


def _verdict(header: Mapping[str, Any], lineage: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    current = P.current_version(lineage, header["owner"])
    is_current = current is not None and current["result_id"] == header["result_id"]
    via = P.accepted_via(header["step"], header) if is_current else None
    return {"accepted": via is not None, "accepted_via": via, "is_current": is_current,
            "fresh": is_current and via is None and header.get("pick") is None,
            "current_version": int(current["version"]) if current else None}


def result_row(conn, header: Mapping[str, Any], *, who: Optional[Mapping[str, Dict[str, Any]]] = None,
               lineage: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """A result as the API lists it (``results.json`` fields, no payload), with its verdict state."""
    rid = header["result_id"]
    lineage = list(lineage) if lineage is not None else _lineage(conn, header)
    verdict = _verdict(header, lineage)
    owner = header["owner"]
    person = (who or {}).get(owner) or {"id": owner, "netid": _netid(owner), "name": _netid(owner)}
    uses = [{"kind": u["used_kind"], "id": u["used_id"], "role": u["role"]} for u in conn.execute(
        "SELECT used_kind, used_id, role FROM temp.result_uses WHERE result_id = ? ORDER BY role, used_kind, used_id",
        (rid,))]
    return {
        "id": rid, "step": header["step"],
        "subject": {"kind": header["subject_kind"], "id": header["subject_id"], "label": header.get("subject_label")},
        "owner": owner, "person": person, "version": int(header["version"]),
        "latest_version": int(header["latest_version"]) if header.get("latest_version") is not None else None,
        "task": header.get("task_id"), "settings": _json(header.get("settings_json")), "uses": uses,
        "qc": {"status": header["status"], "warn": bool(header.get("qc_warn")), "fail": bool(header.get("qc_fail"))},
        "status": header["status"], "message": header.get("message"), "pick": header.get("pick"),
        "picked_at": header.get("picked_at"), "saved_to_lab": header.get("source") == "saved",
        "created_at": header["created_at"], "accepted": verdict["accepted"], "accepted_via": verdict["accepted_via"],
        "is_latest": verdict["is_current"], "fresh": verdict["fresh"], "current_version": verdict["current_version"],
        "source": header.get("source"),
    }


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def _subject_ids(conn, subject: str) -> List[str]:
    """IDs a subject reference names: the ID itself, a sample name, a group label, an NMR folder or a series key."""
    found = {subject}
    for sql in ("SELECT id FROM temp.samples WHERE sample_name = ?", "SELECT id FROM temp.reaction_groups WHERE label = ?",
                "SELECT DISTINCT subject_id FROM temp.v_results WHERE subject_label = ?"):
        found.update(str(r[0]) for r in conn.execute(sql, (subject,)))
    return sorted(found)


def list_results(project: ProjectLike = None, *, step: Optional[str] = None, subject: Optional[str] = None,
                 owner: Optional[str] = None, latest: bool = True) -> List[Dict[str, Any]]:
    """Results as :func:`result_row` gives them; by default only each lineage's current version.

    ``step``, ``subject`` (an ID, sample name, group label or series key) and
    ``owner`` (NetID or ppl_ ID) filter; ``latest=False`` lists every version.
    """
    from nerd import specs
    from nerd.store import schema

    where, params = [], []
    with _reading(project) as (_, conn):
        if step:
            where.append("step = ?")
            params.append(specs.workflow_name(step))
        if owner:
            where.append("owner = ?")
            params.append(schema.person_id(owner))
        if subject:
            subjects = _subject_ids(conn, subject)
            where.append("subject_id IN (%s)" % ",".join("?" * len(subjects)))
            params += subjects
        sql = "SELECT * FROM temp.v_results"
        if where:
            sql += " WHERE " + " AND ".join(where)
        headers = [dict(r) for r in conn.execute(sql, params)]
        lineages: Dict[Tuple, List[Dict[str, Any]]] = {}
        for h in headers:
            lineages.setdefault((h["step"], h["subject_kind"], h["subject_id"], h["owner"]), [])
        for key in list(lineages):
            lineages[key] = _lineage(conn, {"step": key[0], "subject_kind": key[1], "subject_id": key[2],
                                            "owner": key[3]})
        who = people(conn)
        rows = []
        for h in headers:
            lineage = lineages[(h["step"], h["subject_kind"], h["subject_id"], h["owner"])]
            row = result_row(conn, h, who=who, lineage=lineage)
            if latest and not (row["is_latest"] or (row["current_version"] is None
                                                    and row["version"] == row["latest_version"])):
                continue
            rows.append(row)
        # a mut count's metrics (median depth, median mutation rate, % aligned, …), for the run table
        counts = [r["id"] for r in rows if r["step"] == "mut_count"]
        if counts:
            found: Dict[str, Dict[str, float]] = {}
            for i in range(0, len(counts), 500):
                part = counts[i:i + 500]
                try:
                    for m in conn.execute("SELECT result_id, name, value FROM temp.mut_count_metrics WHERE result_id IN (%s)"
                                          % ",".join("?" * len(part)), part):
                        found.setdefault(str(m[0]), {})[str(m[1])] = m[2]
                except sqlite3.Error:
                    break
            for r in rows:
                if r["id"] in found:
                    r["metrics"] = found[r["id"]]
    rows.sort(key=lambda r: (STEP_ORDER.get(r["step"], 9), _natural(r["subject"]["label"]), r["person"]["netid"],
                             r["version"]))
    return rows


def get_result(project: ProjectLike = None, result_id: str = "") -> Dict[str, Any]:
    """One result: its :func:`result_row`, ``payload`` by step, QC checks and, for a refit, ``changes``."""
    with _reading(project) as (_, conn):
        header = _header(conn, result_id)
        row = result_row(conn, header, who=people(conn))
        row["qc"] = dict(row["qc"], **PL.qc_block(conn, result_id, header["status"]))
        row["payload"] = PL.payload(conn, header, thresholds(project))
        row["changes"] = PL.changes(conn, header) if header["step"] == "timecourse" else None
    return row


def residuals(project: ProjectLike = None, result_id: str = "", *, valtype: Optional[str] = None) -> Dict[str, Any]:
    """The residual grid of a timecourse result (S4, :func:`nerd.services.payloads.residuals`)."""
    limits = thresholds(project)
    with _reading(project) as (_, conn):
        header = _header(conn, result_id)
        if header["step"] != "timecourse":
            raise NerdUserError("%s is a %s result; residuals are a timecourse result's." % (result_id, header["step"]),
                                hint="Open the group's timecourse result.")
        return PL.residuals(conn, header, limits["residual_outlier_sd"], valtype=valtype)


def kdeg_context(project: ProjectLike = None, result_id: str = "") -> Dict[str, Any]:
    """The k_deg card and every candidate reference of a timecourse result (S5, D5); nerd never picks one."""
    from nerd.read.status import chosen_results

    limits = thresholds(project)
    with _reading(project) as (_, conn):
        header = _header(conn, result_id)
        if header["step"] != "timecourse":
            raise NerdUserError("%s is a %s result; k_deg is a timecourse result's." % (result_id, header["step"]),
                                hint="Open the group's timecourse result.")
        return PL.kdeg_context(conn, header, limits, chosen_results(conn))


def _find_in(roots: Mapping[str, Path], table: str, ident: str) -> Optional[Tuple[str, Path]]:
    from nerd.store.connect import open_store

    for exp_id, root in roots.items():
        for path in sorted((Path(root) / ".nerd" / "results").glob("*.sqlite")):
            try:
                conn = open_store(path, "results", read_only=True)
            except Exception:  # noqa: BLE001 - an unreadable or foreign file holds nothing we can serve
                continue
            try:
                if conn.execute("SELECT 1 FROM %s WHERE id = ?" % table, (ident,)).fetchone() is not None:
                    return exp_id, Path(root)
            except Exception:  # noqa: BLE001 - a file from before the table existed
                continue
            finally:
                conn.close()
    return None


def find_result(roots: Mapping[str, Path], result_id: str) -> Optional[Tuple[str, Path]]:
    """(experiment ID, folder) of the known experiment whose results files hold ``result_id``, or None.

    Opens each results file read-only for one indexed lookup; no reader is built.
    """
    return _find_in(roots, "results", result_id)


def find_staged(roots: Mapping[str, Path], staged_id: str) -> Optional[Tuple[str, Path]]:
    """(experiment ID, folder) of the known experiment that holds the staged drop, or None."""
    return _find_in(roots, "staged_exclusions", staged_id)


def accepted_results(project: ProjectLike = None, *, step: Optional[str] = None) -> List[Dict[str, Any]]:
    """Everyone's accepted results (the current version, picked or accepted by QC); Interpret reads these (D1)."""
    return [row for row in list_results(project, step=step, latest=True) if row["accepted"]]


# ---------------------------------------------------------------------------
# Verdicts (S1)
# ---------------------------------------------------------------------------

def _write(session):
    from nerd.steps.stores import ResultsWriter

    return ResultsWriter(session.results_store, session.person, session.project_uuid,
                         lease_options=session.lease_options)


def _verdict_checks(conn, header: Mapping[str, Any], person: str, action: str) -> None:
    from nerd.store.errors import PickError

    if header["owner"] != person:
        raise PickError("%s is %s's result; only %s can %s it (you are %s)." % (
            header["result_id"], _netid(header["owner"]), _netid(header["owner"]), action, _netid(person)),
            hint="Accept your own results; refit the group to make a version of your own.")
    if header.get("source") == "saved":
        raise StaleResult("%s is saved to the lab, and saved results are never changed." % header["result_id"])


def _set_verdict(result_id: str, pick: Optional[str], kind: str, *, project: ProjectLike,
                 person: Optional[str]) -> Dict[str, Any]:
    from nerd.store import results as store_results
    from nerd.store import review as store_review

    session = open_session(project, person)
    try:
        with _reading(session.root) as (_, conn):
            header = _header(conn, result_id)
            action = {"accept": "accept", "unaccept": "unaccept", "reject": "reject"}[kind]
            _verdict_checks(conn, header, session.person, action)
            lineage = _lineage(conn, header)
            if kind in ("accept", "reject"):
                if header["status"] in ACTIVE:
                    raise StaleResult("%s is still %s; %s it when it has finished." % (
                        result_id, header["status"], action))
                if header["status"] not in USABLE:
                    raise NerdUserError("%s %s, so there is nothing to %s." % (
                        result_id, "failed" if header["status"] == "failed" else "failed QC", action),
                        hint="Look at its log, fix the cause and run the step again.")
            if kind == "accept":
                current = P.current_version(lineage, header["owner"])
                if current is not None and current["result_id"] != result_id:
                    raise StaleResult("%s is version %s, but version %s (%s) is newer; accept that one, or reject "
                                      "it first." % (result_id, header["version"], current["version"],
                                                     current["result_id"]),
                                      hint="Reload the result: a newer version is waiting for a verdict.")
            previous = header.get("pick")
        changed = previous != pick
        if changed:
            writer = _write(session)
            try:
                with writer.write() as wconn:
                    store_results.set_pick(wconn, result_id, pick, by=session.person)
                    store_review.add_event(
                        wconn, owner=session.person, kind=kind, subject_kind=header["subject_kind"],
                        subject_id=header["subject_id"], result_id=result_id,
                        detail={"step": header["step"], "version": int(header["version"]), "from": previous})
                    # A6: once saving to the lab exists, accept() saves the result here, in this call.
            finally:
                writer.close()
        root = session.root
    finally:
        session.close()
    with _reading(root) as (_, conn):
        row = result_row(conn, _header(conn, result_id), who=people(conn))
    row["changed"] = changed
    return row


def accept(result_id: str, *, project: ProjectLike = None, person: Optional[str] = None) -> Dict[str, Any]:
    """Accept your result: mark it picked and record an ``accept`` event (see the module docstring)."""
    return _set_verdict(result_id, "picked", "accept", project=project, person=person)


def unaccept(result_id: str, *, project: ProjectLike = None, person: Optional[str] = None) -> Dict[str, Any]:
    """Clear your verdict on a result (picked or rejected); nothing changes when it has none."""
    return _set_verdict(result_id, None, "unaccept", project=project, person=person)


def reject(result_id: str, *, project: ProjectLike = None, person: Optional[str] = None) -> Dict[str, Any]:
    """Reject your result: the version before it becomes the current one again."""
    return _set_verdict(result_id, "rejected", "reject", project=project, person=person)


# ---------------------------------------------------------------------------
# Staged drops (S3)
# ---------------------------------------------------------------------------

def _group(conn, ref: str) -> Dict[str, Any]:
    row = conn.execute("SELECT id, label, varies FROM temp.reaction_groups WHERE id = ? OR label = ?",
                       (ref, ref)).fetchone()
    if row is None:
        raise ReviewNotFound("There is no reaction group %s in this experiment." % ref,
                             hint="GET /experiments/{e}/tree lists the groups.")
    return dict(row)


def _sample(conn, ref: str) -> Dict[str, Any]:
    row = conn.execute("SELECT id, sample_name, construct_id FROM temp.samples WHERE id = ? OR sample_name = ?",
                       (ref, ref)).fetchone()
    if row is None:
        raise ReviewNotFound("There is no sample %s in this experiment." % ref,
                             hint="GET /experiments/{e}/tree lists the samples.")
    return dict(row)


def _staged_row(conn, row: Mapping[str, Any], who: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
    group = conn.execute("SELECT label FROM temp.reaction_groups WHERE id = ?", (row["group_id"],)).fetchone()
    sample = conn.execute("SELECT sample_name FROM temp.samples WHERE id = ?", (row["sample_id"],)).fetchone()
    out = {k: row[k] for k in ("id", "owner", "group_id", "kind", "sample_id", "site", "valtype", "reason",
                               "created_at", "task_id")}
    task = conn.execute("SELECT state FROM temp.core_tasks WHERE id = ?", (row["task_id"],)).fetchone() \
        if row["task_id"] else None
    out["task_state"] = (str(task[0]) if task else "starting") if row["task_id"] else None
    out["group_label"] = group[0] if group else None
    out["sample_name"] = sample[0] if sample else None
    out["person"] = who.get(row["owner"]) or {"id": row["owner"], "netid": _netid(row["owner"]),
                                              "name": _netid(row["owner"])}
    return out


def list_staged(project: ProjectLike = None, *, person: Optional[str] = None,
                group: Optional[str] = None) -> List[Dict[str, Any]]:
    """Your staged drops (all groups, or one), oldest first."""
    from nerd.store import review as store_review
    from nerd.store import schema
    from nerd.services.projects import current_person

    me = schema.person_id(person or current_person())
    with _reading(project) as (_, conn):
        group_id = _group(conn, group)["id"] if group else None
        who = people(conn)
        return [_staged_row(conn, row, who) for row in store_review.list_staged(
            conn, owner=me, group_id=group_id, table="temp.staged_exclusions")]


def stage(project: ProjectLike = None, *, person: Optional[str] = None, kind: str = "sample",
          sample_id: str = "", group_id: Optional[str] = None, site: Optional[int] = None,
          valtype: Optional[str] = None, reason: Optional[str] = None) -> List[Dict[str, Any]]:
    """Stage a drop for the next refit; returns the staged rows (``created`` False when already staged).

    A point needs a site and a valtype the group's data has; a sample with
    no group is staged in every time-axis group that holds it, a point with
    no group in the one time-axis group that holds it.
    """
    from nerd.store import review as store_review

    if kind not in ("sample", "point"):
        raise NerdUserError("A staged drop is a sample or a point; got %r." % kind,
                            hint="kind: sample drops a time point, point one (sample, site, valtype).")
    session = open_session(project, person)
    try:
        _settle(session)
        with _reading(session.root) as (_, conn):
            sample = _sample(conn, sample_id)
            holding = [dict(r) for r in conn.execute(
                "SELECT g.id, g.label, g.varies FROM temp.reaction_group_members m JOIN temp.reaction_groups g "
                "ON g.id = m.group_id WHERE m.sample_id = ? ORDER BY g.label", (sample["id"],))]
            time_groups = [g for g in holding if g["varies"] == "time"]
            if group_id:
                chosen = _group(conn, group_id)
                if chosen["id"] not in {g["id"] for g in holding}:
                    raise NerdUserError("Sample %s is not in reaction group %s." % (sample["sample_name"],
                                                                                  chosen["label"]),
                                        hint="Stage it in a group that holds it, or leave group_id out.")
                if chosen["varies"] != "time":
                    raise NerdUserError("Reaction group %s varies %s; only time-axis groups are refitted."
                                        % (chosen["label"], chosen["varies"]), hint="Stage it in a timecourse group.")
                groups = [chosen]
            elif not time_groups:
                raise NerdUserError("Sample %s is in no time-axis reaction group, so no fit can leave it out."
                                    % sample["sample_name"], hint="Only timecourse fits are refitted.")
            elif kind == "point" and len(time_groups) > 1:
                raise NerdUserError("Sample %s is in %d time-axis groups; name the group the point is dropped from."
                                    % (sample["sample_name"], len(time_groups)), hint="Give group_id.")
            else:
                groups = time_groups
            if kind == "point":
                if site is None or not valtype:
                    raise NerdUserError("A staged point needs a site and a valtype.",
                                        hint="For example site 31, valtype modrate.")
                known = conn.execute("SELECT 1 FROM temp.nucleotides WHERE construct_id = ? AND site = ?",
                                     (sample["construct_id"], int(site))).fetchone()
                if known is None:
                    raise NerdUserError("Site %s is not a nucleotide of sample %s's construct." % (
                        site, sample["sample_name"]), hint="Use a site the residual grid shows.")
            else:
                site, valtype = None, None
        rows = []
        writer = _write(session)
        try:
            with writer.write() as wconn:
                for group in groups:
                    row = store_review.add_staged(wconn, owner=session.person, group_id=group["id"], kind=kind,
                                                  sample_id=sample["id"], site=int(site) if site is not None else None,
                                                  valtype=valtype, reason=reason)
                    if row["created"]:
                        store_review.add_event(
                            wconn, owner=session.person, kind="stage_drop", subject_kind="reaction_group",
                            subject_id=group["id"], detail={"staged_id": row["id"], "kind": kind,
                                                            "sample_id": sample["id"], "site": row["site"],
                                                            "valtype": valtype, "reason": reason})
                    rows.append(row)
        finally:
            writer.close()
        root = session.root
    finally:
        session.close()
    with _reading(root) as (_, conn):
        who = people(conn)
        return [dict(_staged_row(conn, row, who), created=row["created"]) for row in rows]


def unstage(staged_id: str, *, project: ProjectLike = None, person: Optional[str] = None) -> Dict[str, Any]:
    """Remove one of your staged drops; someone else's is refused (403), a missing one is 404."""
    from nerd.store import review as store_review

    session = open_session(project, person)
    try:
        with _reading(session.root) as (_, conn):
            row = conn.execute("SELECT * FROM temp.staged_exclusions WHERE id = ?", (staged_id,)).fetchone()
            if row is None:
                raise ReviewNotFound("There is no staged drop %s in this experiment." % staged_id,
                                     hint="GET /experiments/{e}/staged lists yours.")
            row = dict(row)
            if row["owner"] != session.person:
                raise NotOwnerError("Staged drop %s is %s's; only %s can unstage it." % (
                    staged_id, _netid(row["owner"]), _netid(row["owner"])),
                    hint="Unstage your own drops.")
        _settle(session)
        with _reading(session.root) as (_, conn):
            row = conn.execute("SELECT * FROM temp.staged_exclusions WHERE id = ?", (staged_id,)).fetchone()
            if row is not None and row["task_id"]:
                raise StaleResult("Refit %s is using staged drop %s; unstage it when that refit has ended."
                                  % (row["task_id"], staged_id), hint="GET /tasks/%s follows it." % row["task_id"])
            if row is None:
                raise ReviewNotFound("Staged drop %s was used by a refit that has ended." % staged_id,
                                     hint="GET /experiments/{e}/staged lists yours.")
        writer = _write(session)
        try:
            with writer.write() as wconn:
                removed = store_review.delete_staged(wconn, staged_id, by=session.person)
                store_review.add_event(wconn, owner=session.person, kind="unstage_drop",
                                       subject_kind="reaction_group", subject_id=removed["group_id"],
                                       detail={"staged_id": staged_id, "kind": removed["kind"],
                                               "sample_id": removed["sample_id"], "site": removed["site"],
                                               "valtype": removed["valtype"]})
        finally:
            writer.close()
    finally:
        session.close()
    return removed


# ---------------------------------------------------------------------------
# Refit (S3)
# ---------------------------------------------------------------------------

#: Values a kdeg seed adds to engine_options and global_metadata; a refit does not carry them over.
_SEED_KEYS = ("initial_kdeg", "initial_log_kdeg", "initial_kdeg_source")


def _base_result(conn, group_id: str, person: str, result_id: Optional[str]) -> Dict[str, Any]:
    if result_id:
        header = _header(conn, result_id)
        if header["step"] != "timecourse" or header["subject_id"] != group_id:
            raise NerdUserError("%s is not a timecourse result of this group." % result_id,
                                hint="Refit from one of the group's timecourse results.")
        return header
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM temp.v_results WHERE step = 'timecourse' AND subject_id = ? AND status IN (?, ?)",
        (group_id,) + USABLE)]
    mine = [r for r in rows if r["owner"] == person]
    current = P.current_version(mine, person) if mine else None
    if current is not None:
        return dict(current)
    if rows:
        return max(rows, key=lambda r: (r["created_at"], r["result_id"]))
    raise NerdUserError("Reaction group %s has no timecourse result to refit." % group_id,
                        hint="Fit it first: POST /experiments/{e}/run with step timecourse.")


def _seed_of(conn, header: Mapping[str, Any]) -> Optional[str]:
    """The kdeg_seed value that reproduces the base result's seed, or None."""
    seed = PL.seed_use(conn, header["result_id"])
    if seed is None:
        return None
    source = ((_json(header.get("settings_json")).get("global_metadata") or {}).get("initial_kdeg_source") or "")
    kind, _, label = str(source).partition(":")
    if seed["used_step"] == "tempgrad" and kind == "arrhenius" and label:
        return "%s:%s" % (seed["used_id"], label)
    return str(seed["used_id"])


def refit_config(conn, base: Mapping[str, Any], staged: Sequence[Mapping[str, Any]],
                 kdeg_seed: Optional[str]) -> Dict[str, Any]:
    """The timecourse block of a refit: the base version's settings, its uses, the staged drops, the seed."""
    settings = _json(base.get("settings_json"))
    group_id = base["subject_id"]
    seeded = PL.seed_use(conn, base["result_id"]) is not None
    engine_options = dict(settings.get("engine_options") or {})
    metadata = dict(settings.get("global_metadata") or {})
    if seeded:
        for key in _SEED_KEYS:
            engine_options.pop(key, None)
            metadata.pop(key, None)
    excluded = {str(r[0]) for r in conn.execute(
        "SELECT used_id FROM temp.result_uses WHERE result_id = ? AND role = 'excluded'", (base["result_id"],))}
    counts = {str(r["used_subject_id"]): str(r["used_id"]) for r in conn.execute(
        "SELECT used_id, used_subject_id FROM temp.v_result_uses WHERE result_id = ? AND role = 'counts'",
        (base["result_id"],))}
    construct = conn.execute("SELECT construct_id FROM temp.v_reaction_groups WHERE rg_id = ?", (group_id,)).fetchone()
    bases = {int(r[0]): str(r[1]).upper() for r in conn.execute(
        "SELECT site, base FROM temp.nucleotides WHERE construct_id = ?", (construct[0] if construct else "",))}
    outliers = list(settings.get("outliers") or [])
    drops = []
    for row in staged:
        name = conn.execute("SELECT sample_name FROM temp.samples WHERE id = ?", (row["sample_id"],)).fetchone()
        drop = {"kind": row["kind"], "sample_id": row["sample_id"], "sample": name[0] if name else None,
                "reason": row.get("reason"), "staged_id": row["id"]}
        if row["kind"] == "sample":
            excluded.add(row["sample_id"])
        else:
            spec = "%s:%d_%s:%s" % (row["sample_id"], int(row["site"]), bases.get(int(row["site"]), "N"),
                                    row["valtype"])
            if spec not in outliers:
                outliers.append(spec)
            drop.update({"site": int(row["site"]), "valtype": row["valtype"], "outlier": spec})
        drops.append(drop)
    # A point of a sample dropped whole matches nothing any more.
    outliers = [spec for spec in outliers if spec.split(":")[-3] not in excluded]
    seed = kdeg_seed if kdeg_seed else (_seed_of(conn, base) if seeded else None)
    notes: Dict[str, Any] = {"refit_of": base["result_id"], "drops": drops}
    if kdeg_seed:
        notes["kdeg_seed"] = kdeg_seed
    block: Dict[str, Any] = {
        "reaction_groups": [group_id],
        "engine": settings.get("engine") or "python_baseline",
        "engine_options": engine_options or None,
        "rounds": list(settings.get("rounds") or []) or None,
        "valtype": list(settings.get("valtypes") or ["modrate"]),
        "min_points": int(settings.get("min_points") or 3),
        "sites": settings.get("sites") or None,
        "outliers": sorted(outliers) or None,
        "global_metadata": metadata or None,
        "exclude": sorted(excluded) or None,
        "uses": {sid: rid for sid, rid in sorted(counts.items()) if sid not in excluded} or None,
        "kdeg_seed": seed,
        "notes": notes,
    }
    return {key: value for key, value in block.items() if value is not None}


def _refit_request(group_id: str, label: str, block: Mapping[str, Any]):
    """The run request of a refit: what ``POST /run`` takes, and the base version's settings as ``values``."""
    from nerd.services.launch import RunRequest

    values = {key: value for key, value in block.items()
              if key not in ("reaction_groups", "exclude", "uses", "outliers")}
    return RunRequest(step="timecourse", subjects=[group_id], set={"run.label": "refit-%s" % label},
                      uses=dict(block.get("uses") or {}), exclude=list(block.get("exclude") or []),
                      outliers=list(block.get("outliers") or []), values=values)


def _task_result(conn, task_id: str, group_id: str) -> Optional[Dict[str, Any]]:
    """The group's result a task made, or the identical one it found (a cache hit), or None."""
    from nerd.tasks.base import read_unit_plan

    row = conn.execute("SELECT * FROM temp.v_results WHERE task_id = ? AND subject_id = ? "
                       "ORDER BY version DESC LIMIT 1", (task_id, group_id)).fetchone()
    if row is not None:
        return dict(row)
    # A cache hit records no result of its own; the task's unit plan names the one it found.
    found = conn.execute("SELECT path FROM temp.core_artifacts WHERE task_id = ? AND kind = 'run_dir'",
                         (task_id,)).fetchone()
    if found is None:
        return None
    try:
        plan = read_unit_plan(Path(found[0]))
    except ValueError:
        return None
    for item in plan.get("cached") or []:
        if item.get("subject_id") == group_id and item.get("result_id"):
            row = conn.execute("SELECT * FROM temp.v_results WHERE result_id = ?", (item["result_id"],)).fetchone()
            if row is not None:
                return dict(row, cached=True)
    return None


def _ended(state: Any) -> bool:
    from nerd.services.live import ENDED

    return str(state) in ENDED


def _settle(session, task_ids: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Finish your refits that have ended: delete the drops a usable result used, and record the ``refit``
    event; release the drops of one that made nothing usable. Returns what was done, per task.

    ``task_ids`` limits it to these tasks (each is settled even when it used
    no drop, as a k_deg-only refit does); by default every task that holds
    one of your drops is checked.
    """
    from nerd.services import launch
    from nerd.store import review as store_review

    me = session.person
    plans: List[Tuple[str, List[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]] = []
    with _reading(session.root) as (_, conn):
        claimed: Dict[str, List[Dict[str, Any]]] = {}
        for row in store_review.list_staged(conn, owner=me, waiting=False, table="temp.staged_exclusions"):
            claimed.setdefault(str(row["task_id"]), []).append(row)
        for task_id in (list(task_ids) if task_ids is not None else list(claimed)):
            rows = claimed.get(task_id, [])
            task = conn.execute("SELECT state, scope_id FROM temp.core_tasks WHERE id = ? AND owner = ?",
                                (task_id, me)).fetchone()
            if task is None:
                if task_id not in launch.running() and rows:
                    plans.append((task_id, rows, None, None))  # it never started: the drops wait again
                continue
            if not _ended(task["state"]):
                continue
            group_id = rows[0]["group_id"] if rows else str(task["scope_id"] or "")
            new = _task_result(conn, task_id, group_id)
            plans.append((task_id, rows, new, PL.changes(conn, new) if new is not None else None))
    if not plans:
        return []
    done: List[Dict[str, Any]] = []
    writer = _write(session)
    try:
        with writer.write() as wconn:
            for task_id, rows, new, changes in plans:
                if new is None or new["status"] not in USABLE:
                    released = store_review.release_staged(wconn, task_id, by=me)
                    done.append({"task_id": task_id, "result_id": new["result_id"] if new else None,
                                 "cleared": [], "released": released})
                    continue
                cleared = store_review.clear_claimed(wconn, task_id, by=me)
                recorded = any(_json(row[0]).get("task_id") == task_id for row in wconn.execute(
                    "SELECT detail_json FROM events WHERE kind = 'refit' AND result_id = ?", (new["result_id"],)))
                if (rows and not cleared) or recorded:
                    continue  # settled meanwhile by another request
                notes = (_json(new.get("settings_json")).get("notes") or {})
                store_review.add_event(
                    wconn, owner=me, kind="refit", subject_kind="reaction_group", subject_id=new["subject_id"],
                    result_id=new["result_id"],
                    detail={"refit_of": notes.get("refit_of"), "version": int(new["version"]), "task_id": task_id,
                            "n_dropped": len(cleared), "kdeg_seed": notes.get("kdeg_seed"),
                            "status": new["status"], "cached": bool(new.get("cached")),
                            "median_r2_before": changes and changes["median_r2_before"],
                            "median_r2_after": changes and changes["median_r2_after"],
                            "n_sites_moved": changes and changes["n_sites_moved"]})
                done.append({"task_id": task_id, "result_id": new["result_id"], "cleared": cleared, "released": 0})
    finally:
        writer.close()
    return done


def finish_refit(task_id: str, *, project: ProjectLike = None, person: Optional[str] = None) -> List[Dict[str, Any]]:
    """Settle one refit after its task ended (the server does this itself; see :func:`refit`)."""
    session = open_session(project, person)
    try:
        return _settle(session, [task_id])
    finally:
        session.close()


#: The threads settling the refits this process started, by task ID, with the group each refits.
_SETTLING: Dict[str, Tuple[Any, str]] = {}


def _refitting(group_id: str) -> Optional[str]:
    """The task of a refit of this group that this process started and has not settled, if any."""
    for task_id, (thread, group) in list(_SETTLING.items()):
        if group == group_id and thread.is_alive():
            return task_id
    return None


def _finish_later(root: Path, netid: str, task_id: str, group_id: str) -> None:
    """Wait in a thread for the refit to stop, then settle it."""
    import logging
    import threading

    from nerd.services import launch

    def wait_and_settle() -> None:
        launch.join(task_id)
        try:
            finish_refit(task_id, project=root, person=netid)
        except Exception as exc:  # the next stage, unstage or refit settles it again
            logging.getLogger("nerd.web.review").warning("Refit %s: could not settle its staged drops: %s",
                                                         task_id, exc)

    thread = threading.Thread(target=wait_and_settle, name="nerd-refit-%s" % task_id, daemon=True)
    _SETTLING[task_id] = (thread, group_id)
    thread.start()


def wait_refit(task_id: str, timeout: Optional[float] = None) -> bool:
    """Wait until a refit this process started has run and been settled (tests, shutdown); False on timeout."""
    import time

    from nerd.services import launch

    deadline = None if timeout is None else time.monotonic() + timeout
    launch.join(task_id, timeout)
    thread = (_SETTLING.get(task_id) or (None, None))[0]
    if thread is not None:
        thread.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            return False
        _SETTLING.pop(task_id, None)
    return True


def refit(project: ProjectLike = None, group: str = "", *, person: Optional[str] = None,
          result_id: Optional[str] = None, kdeg_seed: Optional[str] = None) -> Dict[str, Any]:
    """Refit a group's timecourse with your staged drops (and a k_deg reference); see the module docstring.

    The base version is ``result_id``, else your current version of the
    group, else the most recent usable one by anyone. The run starts as
    ``POST /experiments/{e}/run`` starts one (:func:`nerd.services.launch.start`)
    and this returns as soon as its task is recorded: ``task_id``,
    ``state``, ``refit_of``, ``staged`` (the drops it uses) and the
    ``command``. The drops are marked with the task; when it ends they are
    deleted if its result is usable (with a ``refit`` event) and wait for
    the next refit otherwise. While one refit of the group runs, another is
    refused (409).
    """
    from nerd.services import launch
    from nerd.store import review as store_review
    from nerd.store import schema

    session = open_session(project, person)
    try:
        me, root = session.person, session.root
        _settle(session)
        with _reading(root) as (_, conn):
            group_row = _group(conn, group)
            if group_row["varies"] != "time":
                raise NerdUserError("Reaction group %s varies %s; only time-axis groups are refitted." % (
                    group_row["label"], group_row["varies"]), hint="Choose a timecourse group.")
            busy = [row["task_id"] for row in store_review.list_staged(
                conn, owner=me, group_id=group_row["id"], waiting=False, table="temp.staged_exclusions")]
            busy = busy[0] if busy else _refitting(group_row["id"])
            if busy:
                raise StaleResult("Refit %s of reaction group %s is still running; refit again when it has ended."
                                  % (busy, group_row["label"]), hint="GET /tasks/%s follows it." % busy)
            base = _base_result(conn, group_row["id"], me, result_id)
            staged = store_review.list_staged(conn, owner=me, group_id=group_row["id"], waiting=True,
                                              table="temp.staged_exclusions")
            if not staged and not kdeg_seed:
                raise NerdUserError("Nothing is staged for reaction group %s, and no k_deg reference was chosen."
                                    % group_row["label"],
                                    hint="Stage a drop (POST /experiments/{e}/staged) or choose a kdeg_seed first.")
            block = refit_config(conn, base, staged, kdeg_seed)
        task_id = ids.new_id("task")
        started = launch.start(_refit_request(group_row["id"], group_row["label"], block), root,
                               person=_netid(me), task_id=task_id)
        writer = _write(session)
        try:
            with writer.write() as wconn:
                claimed = store_review.claim_staged(wconn, [row["id"] for row in staged], task_id, by=me)
        finally:
            writer.close()
    finally:
        session.close()
    _finish_later(root, _netid(me), task_id, group_row["id"])
    return {"task_id": task_id, "state": started.get("state"), "step": "timecourse",
            "executor": started.get("executor"), "remote": started.get("remote"),
            "command": started.get("command"), "group_id": group_row["id"], "group_label": group_row["label"],
            "refit_of": base["result_id"], "staged": claimed, "kdeg_seed": block.get("kdeg_seed"),
            "person": schema.person_id(me)}


# ---------------------------------------------------------------------------
# History (S8)
# ---------------------------------------------------------------------------

def _labels(conn) -> Dict[Tuple[str, str], str]:
    labels: Dict[Tuple[str, str], str] = {}
    for row in conn.execute("SELECT id, label FROM temp.reaction_groups"):
        labels[("reaction_group", str(row[0]))] = str(row[1])
    for row in conn.execute("SELECT id, sample_name FROM temp.samples"):
        labels[("sample", str(row[0]))] = str(row[1])
    for row in conn.execute("SELECT id, child_name FROM temp.derived_samples"):
        labels[("derived_sample", str(row[0]))] = str(row[1])
    for row in conn.execute("SELECT id, kinetic_data_dir FROM temp.nmr_reactions"):
        labels[("nmr_reaction", str(row[0]))] = str(row[1] or "").rstrip("/").rsplit("/", 1)[-1] or str(row[0])
    return labels


def _cursor(entry: Mapping[str, Any]) -> str:
    return "%s|%s" % (entry["at"], entry["id"])


def history(project: ProjectLike = None, *, before: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
    """Everyone's history, newest first: the events of every results file and the ``run`` entries.

    A ``run`` entry is derived at read time from each top-level task row
    (``core_tasks`` without a parent): when it ended (or started), who ran
    which step on what, and its state. ``before`` is a cursor (``next_before``
    of the previous page, or an ISO time); ``limit`` is 1 to 500.
    """
    limit = max(1, min(int(limit or 50), 500))
    with _reading(project) as (_, conn):
        who = people(conn)
        labels = _labels(conn)
        entries: List[Dict[str, Any]] = []
        for row in conn.execute("SELECT id, owner, at, kind, subject_kind, subject_id, result_id, detail_json "
                                "FROM temp.events"):
            entries.append({"id": row["id"], "owner": row["owner"], "at": row["at"], "kind": row["kind"],
                            "subject_kind": row["subject_kind"], "subject_id": row["subject_id"],
                            "result_id": row["result_id"], "detail": _json(row["detail_json"]), "derived": False})
        results_of: Dict[str, List[str]] = {}
        for row in conn.execute("SELECT task_id, id FROM temp.results WHERE task_id IS NOT NULL"):
            results_of.setdefault(str(row[0]), []).append(str(row[1]))
        for row in conn.execute("SELECT id, owner, task_name, scope_kind, scope_id, label, state, started_at, "
                                "ended_at FROM temp.core_tasks WHERE parent_task_id IS NULL"):
            at = row["ended_at"] or row["started_at"]
            if not at:
                continue
            made = results_of.get(str(row["id"]), [])
            entries.append({"id": row["id"], "owner": row["owner"], "at": at, "kind": "run",
                            "subject_kind": row["scope_kind"], "subject_id": row["scope_id"],
                            "result_id": made[0] if len(made) == 1 else None,
                            "detail": {"task_id": row["id"], "step": row["task_name"], "label": row["label"],
                                       "state": row["state"], "results": made, "started_at": row["started_at"],
                                       "ended_at": row["ended_at"]},
                            "derived": True})
    entries.sort(key=lambda e: (str(e["at"]), str(e["id"])), reverse=True)
    if before:
        at, _, ident = str(before).partition("|")
        entries = [e for e in entries if (str(e["at"]), str(e["id"])) < (at, ident or "￿")]
    page = entries[:limit]
    for entry in page:
        owner = entry["owner"]
        entry["person"] = who.get(owner) or {"id": owner, "netid": _netid(owner), "name": _netid(owner)}
        entry["subject_label"] = labels.get((str(entry["subject_kind"]), str(entry["subject_id"])),
                                            entry["subject_id"])
    return {"events": page, "next_before": _cursor(page[-1]) if len(entries) > limit else None}



# ---------------------------------------------------------------------------
# The event stream's watchers (nerd.services.live)
# ---------------------------------------------------------------------------

def watch_events(conn, store, memory: Dict[str, Any]) -> List[Dict[str, Any]]:
    """``{type: event, event}`` for each history event appended to a results file since the last read.

    ``events`` is append-only, so its rowid only grows. ``event`` has the
    fields of a history entry except the labels the inputs store holds.
    """
    if store.role != "results":
        return []
    last = int(memory.get("events_rowid", 0))
    messages = []
    for row in conn.execute("SELECT rowid, id, owner, at, kind, subject_kind, subject_id, result_id, detail_json "
                            "FROM events WHERE rowid > ? ORDER BY rowid", (last,)):
        last = max(last, int(row[0]))
        owner = row["owner"]
        messages.append({"type": "event", "event": {
            "id": row["id"], "owner": owner, "person": {"id": owner, "netid": _netid(owner), "name": _netid(owner)},
            "at": row["at"], "kind": row["kind"], "subject_kind": row["subject_kind"],
            "subject_id": row["subject_id"], "result_id": row["result_id"], "detail": _json(row["detail_json"]),
            "derived": False}})
    memory["events_rowid"] = last
    return messages


def watch_staged(conn, store, memory: Dict[str, Any]) -> List[Dict[str, Any]]:
    """``{type: staged, owner, groups}`` when a results file's staged drops change (staged, unstaged, used
    by a refit, or deleted after one); ``groups`` are the groups whose drops changed."""
    if store.role != "results":
        return []
    rows = {str(row[0]): (str(row[1]), row[2], str(row[3])) for row in conn.execute(
        "SELECT id, group_id, task_id, owner FROM staged_exclusions")}
    before = memory.get("staged")
    memory["staged"] = rows
    if before is None or before == rows:
        return []
    changed = {rows[k][0] for k in rows if before.get(k) != rows[k]} | {
        before[k][0] for k in before if k not in rows}
    owner = next((value[2] for value in list(rows.values()) + list(before.values())), None)
    return [{"type": "staged", "owner": owner, "groups": sorted(changed)}]


__all__ = [
    "ReviewNotFound", "StaleResult", "thresholds", "people", "result_row", "list_results", "get_result",
    "find_result", "find_staged", "residuals", "kdeg_context", "accepted_results", "accept", "unaccept", "reject",
    "list_staged", "stage", "unstage", "refit_config", "refit", "finish_refit", "wait_refit", "history",
    "watch_events",
    "watch_staged",
]
