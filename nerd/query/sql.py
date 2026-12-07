"""Run one user-supplied SQL statement read-only (``nerd query``).

Three independent guards, so a gap in one is covered by the others:

1. The caller reads through :func:`nerd.read.open_project_reader`, which
   attaches every store file with a ``mode=ro`` URI and sets
   ``PRAGMA query_only``.
2. The statement must be a single statement whose first keyword, after
   comments, is SELECT or WITH. This refuses PRAGMA, ATTACH, VACUUM INTO and
   every write statement before SQLite sees them.
3. An authorizer allows only reading (SQLITE_SELECT, SQLITE_READ, recursive
   CTEs and scalar/aggregate functions other than ``load_extension``). Any
   other action, such as a write inside ``WITH ... DELETE``, an ATTACH or a
   pragma table-valued function, fails when the statement is prepared.

At most ``limit`` rows are fetched; ``truncated`` says whether more exist.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List

DEFAULT_LIMIT = 1000

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}
_DENIED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}
_COMMENT = re.compile(r"\A(?:\s+|--[^\n]*(?:\n|\Z)|/\*.*?\*/)*", re.S)
_FIRST_WORD = re.compile(r"[A-Za-z]+")
#: SQLite refuses a write to a view while preparing, before the authorizer
#: sees it; the project reader's tables are TEMP views over the stores.
_VIEW_WRITE = re.compile(r"cannot modify (\S+) because it is a view")


class UnsafeQueryError(ValueError):
    """The statement is not a single read-only SELECT/WITH query."""


@dataclass
class QueryResult:
    columns: List[str]
    rows: List[Dict[str, Any]]
    limit: int
    truncated: bool
    denied: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "columns": list(self.columns),
            "rows": list(self.rows),
            "row_count": len(self.rows),
            "limit": self.limit,
            "truncated": self.truncated,
        }


def first_keyword(sql: str) -> str:
    rest = sql[_COMMENT.match(sql).end():]
    match = _FIRST_WORD.match(rest)
    return match.group(0).upper() if match else ""


def check_statement(sql: str) -> None:
    """Refuse anything that does not start with SELECT or WITH."""
    keyword = first_keyword(sql)
    if keyword not in {"SELECT", "WITH"}:
        raise UnsafeQueryError(
            "nerd query runs one read-only SELECT or WITH statement; got %s."
            % (keyword or "no statement")
        )


def _unique(names: List[str]) -> List[str]:
    seen: Dict[str, int] = {}
    result = []
    for name in names:
        count = seen.get(name, 0)
        seen[name] = count + 1
        result.append(name if count == 0 else "%s_%d" % (name, count))
    return result


def run_query(conn: sqlite3.Connection, sql: str, *, limit: int = DEFAULT_LIMIT) -> QueryResult:
    """Run ``sql`` under the guards above and return at most ``limit`` rows."""
    if limit < 1:
        raise UnsafeQueryError("--limit must be at least 1.")
    check_statement(sql)
    denied: List[str] = []

    def authorizer(action: int, arg1: Any, arg2: Any, _db: Any, _trigger: Any) -> int:
        if action == sqlite3.SQLITE_FUNCTION and str(arg2 or "").lower() in _DENIED_FUNCTIONS:
            denied.append("function %s" % arg2)
            return sqlite3.SQLITE_DENY
        if action in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_OK
        denied.append(_action_name(action, arg1, arg2))
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorizer)
    try:
        try:
            cursor = conn.execute(sql)
        except sqlite3.ProgrammingError as exc:  # several statements
            raise UnsafeQueryError("nerd query runs exactly one statement: %s" % exc) from exc
        except sqlite3.DatabaseError as exc:
            if denied:
                raise UnsafeQueryError(
                    "nerd query is read-only; refused %s." % ", ".join(dict.fromkeys(denied))
                ) from exc
            view_write = _VIEW_WRITE.search(str(exc))
            if view_write:
                raise UnsafeQueryError(
                    "nerd query is read-only; refused a write to %s." % view_write.group(1)
                ) from exc
            raise
        columns = _unique([str(item[0]) for item in cursor.description or ()])
        fetched = cursor.fetchmany(limit + 1)
        cursor.close()
    finally:
        conn.set_authorizer(None)
    truncated = len(fetched) > limit
    rows = [dict(zip(columns, tuple(row))) for row in fetched[:limit]]
    return QueryResult(columns=columns, rows=rows, limit=limit, truncated=truncated)


_ACTION_NAMES = (
    "CREATE_INDEX", "CREATE_TABLE", "CREATE_TEMP_INDEX", "CREATE_TEMP_TABLE",
    "CREATE_TEMP_TRIGGER", "CREATE_TEMP_VIEW", "CREATE_TRIGGER", "CREATE_VIEW", "DELETE",
    "DROP_INDEX", "DROP_TABLE", "DROP_TEMP_INDEX", "DROP_TEMP_TABLE", "DROP_TEMP_TRIGGER",
    "DROP_TEMP_VIEW", "DROP_TRIGGER", "DROP_VIEW", "INSERT", "PRAGMA", "READ", "SELECT",
    "TRANSACTION", "UPDATE", "ATTACH", "DETACH", "ALTER_TABLE", "REINDEX", "ANALYZE",
    "CREATE_VTABLE", "DROP_VTABLE", "FUNCTION", "SAVEPOINT", "RECURSIVE",
)


def _action_name(action: int, arg1: Any, arg2: Any) -> str:
    label = "action %s" % action
    for name in _ACTION_NAMES:
        if getattr(sqlite3, "SQLITE_" + name, None) == action:
            label = name.lower().replace("_", " ")
            break
    detail = " ".join(str(value) for value in (arg1, arg2) if value)
    return "%s %s" % (label, detail) if detail else label
