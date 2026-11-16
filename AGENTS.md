# AGENTS.md

<!-- Generated from nerd/specs by scripts/gen_docs.py; do not edit by hand. -->

How to drive nerd in the nerd repository. nerd turns YAML configs into analysis runs recorded in a SQLite database (`.nerd/nerd.sqlite`).

## Workflows, in step order

| Step | Workflow | Requires | Produces | Summary |
|---|---|---|---|---|
| 1 | `create` | - | constructs, buffers, sequencing_runs, samples, reaction_groups | Ingest sequencing samples and reactions from a YAML config. |
| 2 | `mut_count` | samples | fmod_values | Count mutations with an external tool and import the profiles. |
| 3 | `nmr_create` | buffers | nmr_reactions | Ingest NMR reactions from a YAML config. |
| 4 | `nmr_kinetic_fit` | nmr_reactions | nmr_fits | Fit NMR degradation or adduction kinetics. |
| 5 | `drop` | samples | sample_drop_flags | Flag sequencing samples so later workflows skip them. |
| 6 | `probe_timecourse` | fmod_values | probe_tc_fits | Fit chemical probing timecourses for reaction groups. |
| 7 | `tempgrad_fit` | nmr_fits or probe_tc_fits | tempgrad_fits | Fit Arrhenius or two-state melt models to temperature gradients. |

`drop` can run at any point after `create`; later workflows skip dropped samples.

## Writing configs

- `nerd config init WORKFLOW -o FILE.yaml` writes a commented template: required keys set, optional keys commented out with type, default, units and meaning.
- `nerd describe WORKFLOW` lists every key; `nerd describe --engine NAME` lists an engine's options; add `--json` for JSON Schema.
- Keys are strict at every depth: an unknown key is an error with a did-you-mean, and an old spelling is an error naming its replacement. Never invent keys.
- **Path rule:** a relative path resolves against the directory of the file it is written in (the YAML for config values, the CSV for values in a sheet), never against the working directory.
- `nerd config validate FILE` checks a config, its input files and sample sheets without writing anything; `nerd config show FILE --resolved` shows resolved paths.

## Running

- `nerd run WORKFLOW CONFIG --dry-run` validates and shows what would be selected (samples, reaction groups, sites and points, reactions, series, ShapeMapper commands). It writes no database row and no directory. Do this first.
- `nerd run WORKFLOW CONFIG` runs synchronously; `--detach` submits a durable task (`nerd task list|show|wait|logs`). `--json` writes one JSON result to stdout.
- An identical config with unchanged inputs is a cache hit; set `force_run: true` in the workflow block to rerun.

## Sample sheets and environment checks

- `nerd samples infer FASTQ_DIR -o SHEET.csv` builds a sample sheet from FASTQ names; `nerd samples check SHEET` checks rows and references; `nerd samples tokens` lists the filename pattern tokens.
- `nerd run create SHEET.csv` imports a sheet without writing a YAML config.
- `nerd doctor [CONFIG...]` checks the project, database, executors, ShapeMapper, R and FASTQs (`--offline` skips SSH checks).

## Reading results

- `nerd status` shows the QC matrix: reaction groups by step, and NMR fits.
- `nerd db schema [--json]` lists tables and views with column meaning and units; `nerd db summary` counts rows.
- `nerd query "SELECT ..."` runs read-only SQL. Start from the `v_*` views (`v_probe_site_rates`, `v_probe_modrates`, `v_nmr_rates`, `v_tempgrad_fits`).
- `nerd export mut_count|probe_timecourse` writes CSV.
- Each run directory has `qc.json` and `report.html`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | completed (or cached) |
| 1 | failed, failed_qc, or a user error (bad config, missing path, empty selection) |
| 2 | partial_success, or a command-line usage error |
| 3 | completed_with_warnings (a QC check reached its warn level) |

Errors print one line and a hint; add `--verbose` for the traceback.

## Developing nerd

- Workflows and engines are declared once, in `nerd/specs/workflows.py` and each engine class's `OPTIONS`. `RunStep`, `TASK_REGISTRY`, validation, templates, `describe` and `docs/reference/` derive from them.
- After changing a spec, run `python scripts/gen_docs.py`; `tests/test_generated_docs.py` fails when `docs/reference/` or this file is stale.
- Tests: `python -m pytest -q`. Demo: `NERD="python -m nerd.cli" bash scripts/run_demo.sh`.
- Breaking changes go in `CHANGELOG.md`.
