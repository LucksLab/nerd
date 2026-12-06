"""Results: list and show everyone's results; pick, reject or unpick your own.

Lists and shows read every store file through :mod:`nerd.read` and write
nothing. A pick marks one of your results ``picked`` or ``rejected`` (or
clears the mark); only the person who made a result may mark it
(:func:`nerd.store.results.set_pick`), so a pick is checked against the
result's owner before anything is written, and several picks are written
in one transaction, all or none.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from nerd.errors import NerdUserError
from nerd.services.common import ProjectLike, names, open_reader, open_session

#: Keys of each :func:`list_results` row.
RESULT_KEYS = (
    "result_id", "step", "subject_kind", "subject_id", "subject_label", "owner", "person", "version",
    "latest_version", "status", "pick", "picked_at", "created_at", "task_id", "is_latest", "qc_warn", "qc_fail",
    "message", "source",
)
#: The marks a pick sets.
PICKS = {"pick": "picked", "reject": "rejected", "unpick": None}


def _netid(owner: Any) -> str:
    text = str(owner or "")
    return text[4:] if text.startswith("ppl_") else text


def _natural(text: Any) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text or "")))


def _row(row: Any) -> Dict[str, Any]:
    data = {key: row[key] for key in RESULT_KEYS if key != "person"}
    data["person"] = _netid(data["owner"])
    return data


def _ids_of(conn: Any, table: str, label_column: str, ref: str) -> List[str]:
    return [str(r[0]) for r in conn.execute(
        "SELECT id FROM temp.%s WHERE id = ? OR %s = ?" % (table, label_column), (ref, ref))]


def list_results(project: ProjectLike = None, *, step: Optional[str] = None, group: Optional[str] = None,
                 sample: Optional[str] = None, subject: Optional[str] = None, all_versions: bool = False,
                 person: Optional[str] = None) -> List[Dict[str, Any]]:
    """Results, by step and subject: by default each person's most recent version per subject.

    * ``step``: only this step's results;
    * ``group`` (label or grp_ ID): the group's own results (timecourse),
      its samples' (mut_count) and those that use it or its results
      (tempgrad);
    * ``sample`` (name or smp_ ID): the sample's own results and those that
      use it or its results;
    * ``subject``: results whose subject has this ID or label (a sample, a
      group, an NMR reaction or a tempgrad series key);
    * ``all_versions``: every version, not only the most recent;
    * ``person`` (a NetID): only that person's results.

    Each row has the keys of :data:`RESULT_KEYS` (``owner`` is the people
    ID, ``person`` its NetID; ``is_latest`` is 1 for the result reads use by
    default).
    """
    from nerd import specs
    from nerd.store import schema

    where: List[str] = []
    params: List[Any] = []
    _, conn = open_reader(project)
    try:
        if step:
            where.append("r.step = ?")
            params.append(specs.workflow_name(step))
        if not all_versions:
            where.append("r.version = r.latest_version")
        if person:
            where.append("r.owner = ?")
            params.append(schema.person_id(person))
        if subject:
            where.append("(r.subject_id = ? OR r.subject_label = ?)")
            params += [subject, subject]
        if group:
            groups = _ids_of(conn, "reaction_groups", "label", group)
            if not groups:
                raise NerdUserError("There is no reaction group %s in this experiment." % group,
                                    hint="`nerd status` lists every reaction group.")
            marks = ",".join("?" * len(groups))
            members = "SELECT sample_id FROM temp.reaction_group_members WHERE group_id IN (%s)" % marks
            where.append(
                "(r.subject_id IN (%s) OR r.subject_id IN (%s) OR r.result_id IN (SELECT u.result_id FROM "
                "temp.v_result_uses u WHERE u.used_id IN (%s) OR u.used_subject_id IN (%s)))"
                % (marks, members, marks, marks))
            params += groups * 4
        if sample:
            samples = [str(r[0]) for r in conn.execute(
                "SELECT sample_id FROM temp.v_samples WHERE sample_id = ? OR sample_name = ?", (sample, sample))]
            if not samples:
                raise NerdUserError("There is no sample %s in this experiment." % sample,
                                    hint='`nerd query "SELECT sample_id, sample_name FROM v_samples"` lists them.')
            marks = ",".join("?" * len(samples))
            where.append(
                "(r.subject_id IN (%s) OR r.result_id IN (SELECT u.result_id FROM temp.v_result_uses u "
                "WHERE u.used_id IN (%s) OR u.used_subject_id IN (%s)))" % (marks, marks, marks))
            params += samples * 3
        sql = "SELECT r.* FROM temp.v_results r"
        if where:
            sql += " WHERE " + " AND ".join(where)
        rows = [_row(row) for row in conn.execute(sql, params)]
    finally:
        conn.close()
    order = {name: index for index, name in enumerate(("mut_count", "timecourse", "nmr_kinetic_fit", "tempgrad"))}
    rows.sort(key=lambda r: (order.get(r["step"], 9), _natural(r["subject_label"]), r["person"], r["version"]))
    return rows


def _settings(text: Any) -> Any:
    try:
        return json.loads(text) if text else {}
    except (TypeError, ValueError):
        return text


def show_result(project: ProjectLike = None, result_id: str = "") -> Dict[str, Any]:
    """One result: its header, what it uses and what uses it, settings, QC, task and files.

    Keys: the :data:`RESULT_KEYS` header, ``settings`` (the settings it was
    made with), ``uses`` (inputs and results it uses: ``used_kind``,
    ``used_id``, ``role``, ``used_label``, ``used_step``, ``used_person``,
    ``used_version``, ``used_status``, ``resolved``), ``used_by`` (results
    that use it), ``qc`` (its checks), ``task`` (``task_id``, ``label``,
    ``state``, ``run_dir``, ``report_html``, ``qc_json``; None when no task
    is recorded) and ``experiment_root``.
    """
    root, conn = open_reader(project)
    try:
        row = conn.execute("SELECT * FROM temp.v_results WHERE result_id = ?", (result_id,)).fetchone()
        if row is None:
            raise NerdUserError("There is no result %s in this experiment." % result_id,
                                hint="`nerd results list` shows result IDs.")
        data = _row(row)
        data["settings"] = _settings(row["settings_json"])
        data["uses"] = [{
            "used_kind": u["used_kind"], "used_id": u["used_id"], "role": u["role"], "used_label": u["used_label"],
            "used_step": u["used_step"], "used_person": _netid(u["used_owner"]) if u["used_owner"] else None,
            "used_version": u["used_version"], "used_status": u["used_status"], "resolved": u["resolved"],
        } for u in conn.execute("SELECT * FROM temp.v_result_uses WHERE result_id = ? ORDER BY role, used_kind, "
                                "used_label", (result_id,))]
        data["used_by"] = [{
            "result_id": u["result_id"], "step": u["step"], "person": _netid(u["owner"]), "version": u["version"],
            "role": u["role"],
        } for u in conn.execute("SELECT * FROM temp.v_result_uses WHERE used_kind = 'result' AND used_id = ? "
                                "ORDER BY step, result_id", (result_id,))]
        data["qc"] = [dict(q) for q in conn.execute(
            "SELECT check_name, item, status, observed_numeric, observed_text, comparator, warn, fail, message "
            "FROM temp.result_qc WHERE result_id = ? ORDER BY check_name, item", (result_id,))]
        data["task"] = None
        if row["task_id"]:
            task = conn.execute("SELECT id, label, state, output_dir FROM temp.core_tasks WHERE id = ?",
                                (row["task_id"],)).fetchone()
            artifacts = {a["kind"]: a["path"] for a in conn.execute(
                "SELECT kind, path FROM temp.core_artifacts WHERE task_id = ? AND key = ''", (row["task_id"],))}
            if task is not None:
                data["task"] = {"task_id": task["id"], "label": task["label"], "state": task["state"],
                                "run_dir": artifacts.get("run_dir") or task["output_dir"],
                                "report_html": artifacts.get("report_html"),
                                "qc_json": artifacts.get("qc_json")}
        data["experiment_root"] = str(root)
    finally:
        conn.close()
    return data


def set_picks(result_ids: Sequence[str], pick: Optional[str], *, project: ProjectLike = None,
              person: Optional[str] = None) -> List[Dict[str, Any]]:
    """Mark your results ``picked`` or ``rejected``, or clear the mark (``pick`` None); all or none.

    Raises :class:`~nerd.store.errors.PickError` (with a hint) for a result
    someone else made, and :class:`~nerd.errors.NerdUserError` for an ID no
    store file holds; nothing is written then. Returns each result's
    :func:`list_results` row after the change.
    """
    from nerd.steps.stores import ResultsWriter
    from nerd.store import results as store_results
    from nerd.store.errors import PickError

    wanted = names(result_ids)
    if not wanted:
        raise NerdUserError("Name at least one result.", hint="`nerd results list` shows result IDs.")
    if pick not in (None, "picked", "rejected"):
        raise ValueError("A pick is picked, rejected or None; got %r." % (pick,))
    session = open_session(project, person)
    try:
        root, conn = open_reader(session.root)
        try:
            found = {row["result_id"]: row for row in conn.execute(
                "SELECT * FROM temp.v_results WHERE source = 'results' AND result_id IN (%s)"
                % ",".join("?" * len(wanted)), wanted)}
        finally:
            conn.close()
        me = _netid(session.person)
        for result_id in wanted:
            row = found.get(result_id)
            if row is None:
                raise NerdUserError("There is no result %s in this experiment." % result_id,
                                    hint="`nerd results list` shows result IDs.")
            if row["owner"] != session.person:
                raise PickError("%s is %s's result; only %s can pick, reject or unpick it (you are %s)."
                                % (result_id, _netid(row["owner"]), _netid(row["owner"]), me),
                                hint="Pick your own results; `nerd results list --person %s` lists them." % me)
        writer = ResultsWriter(session.results_store, session.person, session.project_uuid,
                               lease_options=session.lease_options)
        try:
            with writer.write() as wconn:
                for result_id in wanted:
                    store_results.set_pick(wconn, result_id, pick, by=session.person)
        finally:
            writer.close()
    finally:
        session.close()
    rows = {row["result_id"]: row for row in list_results(root, all_versions=True, person=me)}
    return [rows[result_id] for result_id in wanted if result_id in rows]


def pick(result_ids: Sequence[str], *, project: ProjectLike = None,
         person: Optional[str] = None) -> List[Dict[str, Any]]:
    """Mark your results picked (:func:`set_picks`)."""
    return set_picks(result_ids, "picked", project=project, person=person)


def reject(result_ids: Sequence[str], *, project: ProjectLike = None,
           person: Optional[str] = None) -> List[Dict[str, Any]]:
    """Mark your results rejected (:func:`set_picks`)."""
    return set_picks(result_ids, "rejected", project=project, person=person)


def unpick(result_ids: Sequence[str], *, project: ProjectLike = None,
           person: Optional[str] = None) -> List[Dict[str, Any]]:
    """Clear your results' pick or reject mark (:func:`set_picks`)."""
    return set_picks(result_ids, None, project=project, person=person)


__all__ = ["RESULT_KEYS", "PICKS", "list_results", "show_result", "set_picks", "pick", "reject", "unpick"]
