"""nerd 0.3 neither reads nor migrates a 0.2 database: every command refuses it in one line and a hint.

0.2's upgrade path (``nerd db migrate``, backups, read-only warnings) is gone
with its database; these tests pin what replaced it.
"""

from __future__ import annotations

import pytest

from nerd.cli import app
from nerd.read import open_project_reader
from nerd.sheetbuilder.session import Session
from nerd.store import LegacyDatabaseError

from tests.helpers_read import make_legacy_database, write_project_toml

HINT = "hint: Create a new project with 'nerd project new' and re-import its samples with 'nerd create samples'."


@pytest.fixture(params=[True, False], ids=["released", "with_nerd_meta"])
def old_project(tmp_path, request):
    """A 0.2 project: its project.toml and .nerd/nerd.sqlite, and no inputs store."""
    root = tmp_path / "old"
    write_project_toml(root, owner=None)
    database = make_legacy_database(root / ".nerd" / "nerd.sqlite", released=request.param)
    return root, database, database.read_bytes()


def _untouched(root, database, before):
    assert database.read_bytes() == before
    assert sorted(p.name for p in (root / ".nerd").iterdir()) == ["nerd.sqlite", "project.toml"]


@pytest.mark.parametrize("args, failure", [
    (["status"], "Status failed"),
    (["query", "SELECT 1"], "Query failed"),
    (["db", "info"], "Store inspection failed"),
    (["db", "summary"], "Summary failed"),
    (["db", "check"], "Check failed"),
    (["export", "mut_count", "--all"], "Export failed"),
    (["task", "list"], "List failed"),
])
def test_commands_refuse_a_0_2_project_in_one_line_and_a_hint(cli_runner, old_project, args, failure):
    root, database, before = old_project
    result = cli_runner.invoke(app, ["--project", str(root)] + args)
    assert result.exit_code == 1
    assert result.output.splitlines() == [
        "%s: %s is a nerd 0.2 database, which this nerd does not read or migrate." % (failure, database), HINT]
    _untouched(root, database, before)


def test_db_migrate_is_removed_and_says_what_to_do(cli_runner, old_project, tmp_path):
    root, database, before = old_project
    for args in (["--project", str(root), "db", "migrate"], ["db", "migrate"]):
        result = cli_runner.invoke(app, args)
        assert result.exit_code == 1
        assert result.output.splitlines() == [
            "Error: `nerd db migrate` was removed: nerd 0.3 does not read or migrate 0.2 databases.", HINT]
    _untouched(root, database, before)


def test_the_reader_and_the_web_ui_refuse_a_0_2_project(old_project):
    root, database, before = old_project
    with pytest.raises(LegacyDatabaseError, match="nerd 0.2 database") as info:
        open_project_reader(root)
    assert "nerd project new" in info.value.hint
    with pytest.raises(LegacyDatabaseError, match="nerd 0.2 database"):
        Session().connect(str(root), "sample_import")
    _untouched(root, database, before)
