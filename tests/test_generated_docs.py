"""docs/reference/ and AGENTS.md are generated from the specs and must be current."""

import importlib.util
from pathlib import Path

import yaml

from nerd.cli import app
from nerd.specs import WORKFLOW_SPECS

ROOT = Path(__file__).resolve().parents[1]


def _gen_docs():
    spec = importlib.util.spec_from_file_location("gen_docs", ROOT / "scripts" / "gen_docs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_docs_and_agents_md_are_current():
    stale = _gen_docs().stale_files()
    assert stale == [], (
        "Out of date: %s. Run `python scripts/gen_docs.py`."
        % ", ".join(str(path.relative_to(ROOT)) for path in stale))


def test_every_reference_page_is_in_the_mkdocs_nav():
    nav = yaml.safe_load((ROOT / "mkdocs.yml").read_text())["nav"]
    text = repr(nav)
    for name in list(WORKFLOW_SPECS) + ["engines", "index"]:
        assert "reference/%s.md" % name in text, name
    for page in ("cli/db-and-query.md", "cli/output-contract.md"):
        assert page in text, page
    assert not (ROOT / "docs" / "cli" / "compatibility-baseline.md").exists()


def test_agents_md_covers_the_commands_agents_need():
    text = (ROOT / "AGENTS.md").read_text()
    for needle in ("--dry-run", "nerd describe", "nerd db schema", "nerd query", "nerd status",
                   "nerd doctor", "nerd samples infer", "Path rule", "Exit codes", "nerd create samples",
                   "nerd create nmr", "nerd create group", "--missing", "--set KEY=VALUE", "nerd results list",
                   "nerd results pick"):
        assert needle in text, needle
    order = [line.split("`")[1] for line in text.splitlines()
             if line.startswith("| ") and line.split("|")[1].strip().isdigit() and "`" in line]
    assert order.index("create") < order.index("mut_count") < order.index("timecourse")
    assert order.index("create") < order.index("nmr_kinetic_fit") < order.index("tempgrad")
    assert order.index("timecourse") < order.index("tempgrad")
    for old in ("probe_timecourse", "tempgrad_fit", "drop", "nmr_create"):
        assert old not in order, old


def test_nerd_init_writes_a_project_agents_md(cli_runner, tmp_path):
    root = tmp_path / "proj"
    result = cli_runner.invoke(app, ["init", str(root), "--name", "agents-test"])
    assert result.exit_code == 0, result.output
    text = (root / "AGENTS.md").read_text()
    assert "this nerd experiment" in text and "--dry-run" in text
    assert "Developing nerd" not in text


def test_hand_written_doc_examples_use_valid_keys():
    import re

    from nerd.specs import REMOVED_WORKFLOWS, SECTION_MODELS, block_errors

    problems = []
    for path in [ROOT / "README.md"] + sorted((ROOT / "docs").rglob("*.md")):
        if "reference" in path.parts or "design" in path.parts:
            continue  # design notes quote 0.2 configs on purpose
        for match in re.finditer(r"```ya?ml\n(.*?)```", path.read_text(), re.S):
            data = yaml.safe_load(match.group(1))
            if not isinstance(data, dict):
                continue
            for workflow in list(WORKFLOW_SPECS) + list(SECTION_MODELS):
                if isinstance(data.get(workflow), dict):
                    problems += ["%s: %s" % (path.relative_to(ROOT), line)
                                 for line in block_errors(workflow, data[workflow])]
            problems += ["%s: %s" % (path.relative_to(ROOT), REMOVED_WORKFLOWS[key])
                         for key in data if key in REMOVED_WORKFLOWS]
    assert problems == []
