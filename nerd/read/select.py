"""Which results a read uses: the default selection and its filters.

By default a read uses, for each (step, subject), the most recent usable
result across everyone (:func:`nerd.read.views.ranked_sql`, the same rule
the steps use). A :class:`Selection` narrows or widens that:

* ``owner``: only that person's results; their most recent one per subject.
* ``version``: only results of that version (in each person's lineage).
* ``task_id``: only results a task made; the most recent per subject.
* ``result_id``: exactly that result, whatever its status.
* ``include_all_versions``: every matching result, not one per subject.
* ``statuses``: which statuses count (default: completed and
  completed_with_warnings; None for every status).

Filters apply before "most recent" is decided: ``owner="smf"`` gives smf's
newest result even when someone else's is newer.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nerd.errors import NerdUserError
from nerd.read import views
from nerd.store import schema

_DEFAULT = object()


class ReadError(NerdUserError):
    """A read that cannot be answered from the project's stores."""


@dataclass(frozen=True)
class Selection:
    """Filters on which results a read uses (see the module docstring)."""

    owner: Optional[str] = None
    version: Optional[int] = None
    result_id: Optional[str] = None
    task_id: Optional[str] = None
    include_all_versions: bool = False
    statuses: Optional[Tuple[str, ...]] = views.USABLE

    @classmethod
    def of(cls, *, owner: Optional[str] = None, version: Optional[int] = None, result_id: Optional[str] = None,
           task_id: Optional[str] = None, include_all_versions: bool = False,
           statuses: Any = _DEFAULT) -> "Selection":
        """A selection from keyword filters; ``result_id`` alone means any status."""
        if statuses is _DEFAULT:
            statuses = None if result_id is not None else views.USABLE
        if statuses is not None:
            statuses = tuple(statuses)
            unknown = sorted(set(statuses) - set(schema.RESULT_STATUSES))
            if unknown:
                raise ReadError("Unknown result status: %s." % ", ".join(unknown),
                                hint="Use %s." % ", ".join(schema.RESULT_STATUSES))
        if version is not None and int(version) < 1:
            raise ReadError("Versions start at 1; got %s." % version, hint="Pass a version of 1 or more.")
        return cls(owner=schema.person_id(owner) if owner else None,
                   version=int(version) if version is not None else None,
                   result_id=result_id or None, task_id=task_id or None,
                   include_all_versions=bool(include_all_versions), statuses=statuses)

    @property
    def is_default(self) -> bool:
        return self == DEFAULT_SELECTION

    def with_statuses(self, statuses: Optional[Sequence[str]]) -> "Selection":
        return replace(self, statuses=tuple(statuses) if statuses is not None else None)

    def sql(self, step: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        """SQL yielding ``result_id, source, step, subject_kind, subject_id`` of the selected results.

        Parameters are named ``sel_*`` so callers can add their own.
        """
        where: List[str] = []
        params: Dict[str, Any] = {}
        for column, value in (("step", step), ("owner", self.owner), ("version", self.version),
                              ("result_id", self.result_id), ("task_id", self.task_id)):
            if value is not None:
                where.append("%s = :sel_%s" % (column, column))
                params["sel_" + column] = value
        if self.statuses is not None:
            names = ["sel_status_%d" % i for i in range(len(self.statuses))]
            where.append("status IN (%s)" % ", ".join(":" + n for n in names) if names else "0")
            params.update(zip(names, self.statuses))
        every = self.include_all_versions or self.result_id is not None
        return views.ranked_sql(" AND ".join(where) or "1", every_version=every,
                                by_version=self.owner is not None), params

    def describe(self) -> str:
        """A phrase for messages: "the most recent results", "smf's results", ..."""
        parts = []
        if self.result_id:
            parts.append("result %s" % self.result_id)
        if self.owner:
            parts.append("owner %s" % self.owner)
        if self.version is not None:
            parts.append("version %d" % self.version)
        if self.task_id:
            parts.append("task %s" % self.task_id)
        scope = "every version" if self.include_all_versions else "the most recent result"
        return scope + (" (%s)" % ", ".join(parts) if parts else "")


DEFAULT_SELECTION = Selection()


def as_selection(selection: Optional[Selection] = None, **filters: Any) -> Selection:
    """``selection``, or one built from keyword filters (not both)."""
    given = {k: v for k, v in filters.items() if v not in (None, False)}
    if selection is not None and given:
        raise ReadError("Pass a Selection or filters, not both.", hint="Build one Selection with Selection.of().")
    return selection if selection is not None else Selection.of(**filters)


def _layout(conn: sqlite3.Connection) -> views.Layout:
    layout = getattr(conn, "layout", None)
    if layout is None:
        raise ReadError("This connection is not an experiment reader.",
                        hint="Open one with nerd.read.open_project_reader(project_root).")
    return layout


def view_sql(conn: sqlite3.Connection, view: str, selection: Selection) -> Tuple[str, Dict[str, Any]]:
    """SELECT of a value view (``v_mut_count``, ...) under ``selection``, and its parameters."""
    if view not in views.VALUE_VIEWS:
        raise ReadError("%s is not a value view." % view, hint="Use one of %s." % ", ".join(views.VALUE_VIEWS))
    if selection.is_default:
        return "SELECT * FROM temp.%s" % views.q(view), {}
    step, generator = views.VALUE_VIEWS[view]
    sql, params = selection.sql(step)
    return generator(_layout(conn), sql), params


def select_rows(
    conn: sqlite3.Connection,
    view: str,
    selection: Optional[Selection] = None,
    *,
    where: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    order_by: Optional[str] = None,
    **filters: Any,
) -> List[Dict[str, Any]]:
    """Rows of a value view under the default selection or the given filters.

    ``where`` and ``order_by`` are SQL over the view's columns; ``where``
    uses named parameters from ``params``. Filters are the keywords of
    :meth:`Selection.of`.
    """
    chosen = as_selection(selection, **filters)
    sql, bound = view_sql(conn, view, chosen)
    query = "SELECT * FROM (%s)" % sql
    if where:
        query += " WHERE " + where
    if order_by:
        query += " ORDER BY " + order_by
    bound = dict(bound)
    bound.update(params or {})
    return [dict(row) for row in conn.execute(query, bound)]


def selected_results(
    conn: sqlite3.Connection,
    selection: Optional[Selection] = None,
    *,
    step: Optional[str] = None,
    subject_kind: Optional[str] = None,
    subject_ids: Optional[Sequence[str]] = None,
    **filters: Any,
) -> List[Dict[str, Any]]:
    """``v_results`` rows of the selected results, optionally for one step, kind or subjects."""
    chosen = as_selection(selection, **filters)
    _layout(conn)
    sql, params = chosen.sql(step)
    query = ("SELECT v.* FROM temp.v_results v JOIN (%s) s ON s.result_id = v.result_id AND s.source = v.source"
             % sql)
    clauses = []
    if subject_kind is not None:
        clauses.append("v.subject_kind = :q_kind")
        params["q_kind"] = subject_kind
    if subject_ids is not None:
        names = ["q_subject_%d" % i for i in range(len(subject_ids))]
        clauses.append("v.subject_id IN (%s)" % (", ".join(":" + n for n in names) or "NULL"))
        params.update(zip(names, subject_ids))
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY v.step, v.subject_kind, v.subject_id, v.created_at, v.result_id"
    return [dict(row) for row in conn.execute(query, params)]


def latest_result(conn: sqlite3.Connection, step: str, subject_kind: str, subject_id: str,
                  selection: Optional[Selection] = None, **filters: Any) -> Optional[Dict[str, Any]]:
    """The ``v_results`` row of the result a read uses for one subject, or None."""
    rows = selected_results(conn, selection, step=step, subject_kind=subject_kind, subject_ids=[subject_id],
                            **filters)
    return rows[-1] if rows else None


__all__ = ["ReadError", "Selection", "DEFAULT_SELECTION", "as_selection", "view_sql", "select_rows",
           "selected_results", "latest_result"]
