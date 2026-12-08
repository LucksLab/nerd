"""Render AGENTS.md (repository and experiment level) from the specs.

``project=True`` renders the AGENTS.md ``nerd init`` writes into an experiment.
"""

from __future__ import annotations

from typing import Dict, List

from .workflows import WORKFLOW_SPECS

INSTALL_SCRIPT = "https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh"


def step_order() -> List[str]:
    """Workflows ordered so each comes after the workflows producing what it requires."""
    produced: Dict[str, str] = {}
    for name, spec in WORKFLOW_SPECS.items():
        for item in spec.produces:
            produced.setdefault(item, name)
    order: List[str] = []

    def visit(name: str, stack: tuple = ()) -> None:
        if name in order or name in stack:
            return
        for need in WORKFLOW_SPECS[name].requires:
            for option in need.split("|"):
                if option in produced:
                    visit(produced[option], stack + (name,))
        order.append(name)

    for name in WORKFLOW_SPECS:
        visit(name)
    return order


def render_agents_md(*, project: bool = False) -> str:
    """Instructions for coding agents (and people) driving nerd."""
    from nerd.reporting.summary import EXIT_FAILED, EXIT_OK, EXIT_PARTIAL, EXIT_WARNINGS

    where = "this nerd experiment" if project else "the nerd repository"
    lines = [
        "# AGENTS.md",
        "",
        "<!-- Generated from nerd/specs by %s; do not edit by hand. -->" % (
            "`nerd init`" if project else "scripts/gen_docs.py"),
        "",
        "How to drive nerd in %s. nerd turns YAML configs into tasks. An experiment is a "
        "folder with `.nerd/experiment.toml` and one owner. The owner's imports go in "
        "`.nerd/inputs.sqlite`; each person's results go in `.nerd/results/<netid>.sqlite`." % where,
        "",
        "## Workflows, in step order",
        "",
        "| Step | Workflow | Requires | Produces | Summary |",
        "|---|---|---|---|---|",
    ]
    for index, name in enumerate(step_order(), start=1):
        spec = WORKFLOW_SPECS[name]
        lines.append("| %d | `%s` | %s | %s | %s |" % (
            index, name, ", ".join(spec.requires).replace("|", " or ") or "-",
            ", ".join(spec.produces) or "-", spec.summary))
    lines += [
        "",
        "`create` is not a `nerd run` step: `nerd create samples CONFIG|SHEET` imports a create "
        "config or a sample sheet, `nerd create nmr CONFIG` a config's `nmr_create:` block, and "
        "`nerd create group LABEL --varies V --samples A,B` makes a reaction group of imported "
        "samples. `nerd run create` and `nerd run nmr_create` exit 2 naming them. "
        "The 0.2 names `probe_timecourse`, `tempgrad_fit` and `drop` are errors naming what "
        "replaces them; to leave samples out, name them in `exclude:` in the workflow block.",
        "",
        "## Writing configs",
        "",
        "- `nerd config init WORKFLOW -o FILE.yaml` writes a commented template: required "
        "keys set, optional keys commented out with type, default, units and meaning.",
        "- `nerd describe WORKFLOW` lists every key; `nerd describe --engine NAME` lists an "
        "engine's options; add `--json` for JSON Schema.",
        "- Keys are strict at every depth: an unknown key is an error with a did-you-mean, "
        "and an old spelling is an error naming its replacement. Never invent keys.",
        "- **Path rule:** a relative path resolves against the directory of the file it is "
        "written in (the YAML for config values, the CSV for values in a sheet), never "
        "against the working directory.",
        "- `nerd config validate FILE` checks a config, its input files and sample sheets "
        "without writing anything; `nerd config show FILE --resolved` shows resolved paths.",
        "",
        "## Running",
        "",
        "- `nerd run STEP CONFIG --dry-run` validates and shows what would be selected "
        "(samples, reaction groups, sites and points, reactions, series, ShapeMapper "
        "commands). It writes no store row and no directory. Do this first.",
        "- `nerd run STEP CONFIG` runs synchronously; `--detach` submits a durable task "
        "(`nerd task list|show|wait|logs`). `--json` writes one JSON result to stdout.",
        "- Flags work with or without CONFIG: `--missing` (what has no result yet), "
        "`--groups A,B`, `--samples A,B`, `--exclude A,B`, `--uses SUBJECT=RESULT_ID`, `--force`, "
        "and `--set KEY=VALUE` for any key of the step's block (`run.KEY` for the run block). "
        "Values merge in order: lab defaults, experiment defaults, CONFIG, flags; the result is "
        "validated like a YAML config, and `--dry-run` shows each value with its source. "
        "With no CONFIG and no selection, the run stops and the hint says what to select.",
        "- An identical config with unchanged inputs is a cache hit; set `force: true` "
        "in the workflow block (or pass `--force`) to make new result versions.",
        "- Only the experiment owner imports inputs with `nerd create`; anyone with the "
        "experiment folder runs the steps and records results in their own results file. "
        "`--experiment PATH` (or `NERD_EXPERIMENT`) names the experiment when you are not "
        "inside it.",
        "",
        "## Sample sheets and environment checks",
        "",
        "- `nerd samples infer FASTQ_DIR -o SHEET.csv` builds a sample sheet from FASTQ "
        "names; `nerd samples check SHEET` checks rows and references; `nerd samples tokens` "
        "lists the filename pattern tokens.",
        "- `nerd create samples SHEET.csv` imports a sheet without writing a YAML config.",
        "- `nerd doctor [CONFIG...]` checks the experiment, its store files, executors, ShapeMapper, "
        "R and FASTQs (`--offline` skips SSH checks).",
        "- `nerd setup`, `nerd executor add` and `nerd defaults edit` ask questions only in a "
        "terminal. Without one (or with `--no-input` or `NERD_NO_INPUT=1`) they ask nothing: pass "
        "flags (`nerd setup --name NAME --netid NETID`, `nerd executor add quest --preset quest "
        "--netid NETID --ssh-host quest --no-input`, `nerd defaults set STEP KEY=VALUE`). A missing "
        "answer exits 2 naming its flag; a change to the shared `lab.toml` needs `--yes`.",
        "- `nerd executor test NAME [--offline]` checks SSH, Slurm, remote folders and the "
        "container image; `nerd defaults show [STEP]` lists step defaults with their sources.",
        "",
        "## Installing and upgrading",
        "",
        "- Install with `curl -LsSf %s | sh`. It asks nothing; it installs uv if missing, then "
        "nerd with its own Python into `~/.local/bin` (`NERD_VERSION=vX.Y.Z` pins a release, "
        "`NERD_NO_MODIFY_PATH=1` leaves shell files alone). The `nerd` command needs no virtual "
        "environment to activate." % INSTALL_SCRIPT,
        "- `nerd --version` prints the version; `nerd upgrade --check --json` says which is "
        "installed and which is newest; `nerd upgrade` upgrades (`--to vX.Y.Z` installs another "
        "release, `--dry-run` shows the uv command). A git checkout is updated with `git pull` "
        "instead.",
        "- `nerd ui` serves the web app at http://127.0.0.1:8424/ over the same experiment files. "
        "Right after installing, it opens first-run setup (you, the lab folder, Quest), which asks "
        "what `nerd setup` asks.",
        "",
        "## Reading results",
        "",
        "- `nerd status` shows the QC matrix: reaction groups by step, and NMR reactions.",
        "- `nerd db schema [--json]` lists tables and views with column meaning and units; "
        "`nerd db summary` counts rows; `nerd db check` checks that every reference resolves.",
        "- `nerd query \"SELECT ...\"` runs read-only SQL across the store files. Start from the "
        "`v_*` views (`v_samples`, `v_mut_count`, `v_timecourse_rates`, `v_nmr_rates`, "
        "`v_tempgrad_fits`, `v_results`).",
        "- `nerd results list [--step S] [--group G] [--sample S] [--all-versions]` lists "
        "results (the latest version of each by default); `nerd results show RESULT_ID` shows "
        "its settings, what it uses and its task; `nerd results pick|reject|unpick RESULT_ID...` "
        "marks your own results.",
        "- `nerd export mut_count|timecourse|tempgrad|nmr_kinetic_fit` writes CSV.",
        "- Each run directory has `qc.json` and `report.html`.",
        "",
        "## Exit codes",
        "",
        "| Code | Meaning |",
        "|---|---|",
        "| %d | completed (or cached) |" % EXIT_OK,
        "| %d | failed, failed_qc, or a user error (bad config, missing path, empty selection) |"
        % EXIT_FAILED,
        "| %d | partial_success, or a command-line usage error |" % EXIT_PARTIAL,
        "| %d | completed_with_warnings (a QC check reached its warn level) |" % EXIT_WARNINGS,
        "",
        "Errors print one line and a hint; add `--verbose` for the traceback.",
    ]
    if not project:
        lines += [
            "",
            "## Developing nerd",
            "",
            "- Workflows and engines are declared once, in `nerd/specs/workflows.py` and each "
            "engine class's `OPTIONS`. The `nerd run` workflow argument, the task classes "
            "(`nerd.tasks.service.TASKS`), validation, templates, `describe` and "
            "`docs/reference/` derive from them.",
            "- After changing a spec, run `python scripts/gen_docs.py`; "
            "`tests/test_generated_docs.py` fails when `docs/reference/` or this file is stale.",
            "- Tests: `python -m pytest -q`. Demo: "
            "`NERD=\"python -m nerd.cli\" bash scripts/run_demo.sh`.",
            "- Breaking changes go in `CHANGELOG.md`.",
            "- In the code, an experiment is still called a project (`ProjectConfig`, "
            "`find_project`).",
        ]
    return "\n".join(lines) + "\n"
