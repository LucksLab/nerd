# nerd software audit

Nov 11, 2026 · @Edric

## Verdict

The architecture is sound, but a new user cannot get from `nerd init` to a result they can trust without reading source code. The plugin interfaces, the single SQLite record, the project file and the `--json` summary are real strengths. Three problems undercut them, in this order of importance:

1. **A step can report success without having worked.** A fit that matched zero reactions exits 0 as `completed`. A time-course run reports `rounds_succeeded=6` and nothing about fit quality. The quality numbers already sit in the database; they are just never shown.
2. **The shipped demo and the README quick start do not run.** Four of the six documented steps fail on a clean checkout, mostly because relative paths resolve against three different bases.
3. **Modularity stops at the fit engine.** Swapping an engine is easy. Adding a new kind of analysis means editing five hard-coded registries, and the sample schema assumes a DMS time course.

Your two stated pains (setup, and not knowing whether a step worked) are both confirmed, and both are cheaper to fix than a redesign. The QC fix is mostly surfacing data nerd already stores.

## What I ran

I installed the current `dev` working tree (version 0.1.1, including its uncommitted changes) into a clean Python 3.10 environment on Linux and used it as a new user would. Every finding below was reproduced by running a command, not inferred from reading code, unless marked otherwise.

The run covered `nerd init`, `config init`, `config validate`, then the demo: `create`, `nmr_create`, `nmr_kinetic_fit`, `tempgrad_fit`, `mut_count` and `probe_timecourse`. ShapeMapper was not installed, so I wrote synthetic modification rates into a scratch database to exercise the time-course fits. Any fit-quality number quoted for the time course therefore describes synthetic data, not your science.

The repo already holds `CLI_UX_AUDIT.md` from August. Most of its command-structure advice has been implemented (the `task`, `config`, `db` groups, `init`, `--detach`, `--json`). This audit does not repeat it, except where an item it flagged is still open.

## QC feedback: "completed" does not mean "worked"

Today `completed` means only that no exception was raised. Nothing checks whether the step did any work or whether the result is usable. Five cases I reproduced:

| What I ran | What nerd reported | What actually happened |
| --- | --- | --- |
| `nmr_kinetic_fit` (adduction) with no adduction reactions in the database | `completed`, exit 0 | `attempted=0`. Nothing was fitted. |
| The same config again, after fixing the upstream import | `cached`, exit 0, skipped | The cache key is the config hash only, so the empty run was reused. Database changes never invalidate it. |
| `probe_timecourse` on two reaction groups | `rounds_succeeded=6`, `nucleotides=160` | No quality information at all. The database held median free-fit R² of 0.04 and 0.35, kdeg values up to 8×10⁶⁷ s⁻¹, and no error estimate on one group's global kdeg (synthetic data). |
| `probe_timecourse` with `engine: ode_fit` | `completed`, `succeeded=2` | All six rounds skipped; the engine is a placeholder. Flagged in August, still open. |
| `tempgrad_fit` with a buffer name that does not exist | `completed`, one log warning | The buffer filter was dropped and the fit ran on a wider selection than asked for. |

The time-course case matters most because it is your main workflow. The engine already writes `diag:r2`, `diag:success`, `qc:success_rate`, `qc:n_sites` and the global kdeg to `probe_tc_fit_params`. The task summary reads none of them. Note also that `diag:success` was 1 for every site, including those with R² near zero: it records optimizer convergence, not a usable fit.

Two further gaps make failures hard to read. A failed external command prints only `exit code 2`; the real cause is in `command.log`. And there is no visual output: `nerd/reporting/html.py` is a one-line stub, and a time-course run directory holds only one JSON file per reaction group.

### What to build

1. **Add `checks` to the result contract.** Each task returns named checks with a status (pass, warn, fail), the observed value and the threshold. Any warn makes the run `completed_with_warnings` and exit 2, which `summary_exit_code` already supports.
2. **Treat zero work as failure.** `attempted == 0` should fail with the reason (no reactions matched; database is empty; filter matched nothing).
3. **Make a filter that matches nothing an error, not a warning.** Silently widening a selection is the worst kind of wrong answer.
4. **Write `qc.json` and a one-page `report.html` per run**, with the plots a person would make anyway: fits over data per site, residuals, read depth per sample.
5. **Add `nerd status`**: one row per reaction group, one column per step, showing done, missing, or flagged. `nerd db reaction-groups` is the seed of this.
6. **Fix the cache.** Include a fingerprint of the input rows in the key, never cache a zero-work run, and print a skipped run loudly.

Checks worth surfacing per step, all computable from data nerd already stores:

| Step | Checks |
| --- | --- |
| `create` | FASTQ files exist and are non-empty; groups with fewer than three time points; groups missing an untreated control |
| `mut_count` | Read depth per sample (minimum, median); samples below a depth floor; untreated versus treated mutation rate; profile length equals construct length |
| `probe_timecourse` | Sites fitted and failed per round; R² median and fraction above the global-selection threshold; sites selected for the global fit; global kdeg with error per group; parameters at bounds or non-physical; missing error estimates |
| `nmr_kinetic_fit` | Rate with error per reaction; any reaction under an R² floor (the R² summary exists already) |
| `tempgrad_fit` | Points per series; R² and activation energy with error; series dropped and why |

## Setup friction: paths, not project.toml

The project file is not the problem: `nerd init` writes eight lines and they are correct. The friction is in path resolution, a demo that has drifted from the code, and templates that explain nothing.

**Relative paths resolve against three different bases.** YAML keys such as `samples` and `nt_info` resolve against the config file's folder. An `fq_dir` inside a sample sheet resolves against the output folder. NMR trace files are searched under `search_roots`. A user, or an LLM, cannot predict which rule applies to which field.

**Outside a project, nerd silently creates a database next to each config file.** Running the demo steps from their own folders gave me three separate `nerd.sqlite` files. Step two then failed with "No NMR degradation reactions matched the provided filters", which says nothing about the database being empty.

**The README quick start fails at four of six steps on a clean checkout:**

| README step | Result |
| --- | --- |
| 2. `nerd run create …create_nmr_add_samples.yaml` | Wrong workflow (the file is an `nmr_create` config); ends in a traceback |
| 2. `nmr_create` degradation, run correctly | Fails: `search_roots: ../demo_data` is now resolved from the config folder, one level too deep |
| 2. `nmr_create` adduction, run correctly | Fails: see the `path` bug in the bugs table |
| 4. `mut_count` | Config path in README does not exist; the real file hard-codes `/projects/b1044/…/shapemapper` |
| 5. `probe_timecourse` | Config path in README does not exist (the file is `config.yaml`) |
| 6. `tempgrad_fit` on probe data | Config path does not exist, and the real file is invalid YAML (an orphaned list at line 24) |

The demo folder also has no `.nerd/project.toml`, so it exercises the legacy `run.output_dir` path, not the project flow the README recommends.

**Starter templates carry no guidance.** `nerd config init create` writes a two-key YAML and a CSV with a header row only: no column meanings, units, or allowed values. `config validate` then passes on that empty sheet, and `nerd run create` dies with a sixty-line traceback ending in "Sheet … is empty".

**Sample entry has no terminal path.** Every sample needs 15 columns. The name-pattern parser that turns FASTQ file names into rows (`nerd/sheetbuilder`) is reachable only through the web UI, so someone working with an LLM in a terminal types the sheet by hand.

### What to build

1. **One path rule:** a relative path resolves against the file it is written in, YAML or CSV. Show every resolved path in `config show`.
2. **Refuse to run outside a project** unless `--db` is given, with the message "No nerd project found; run `nerd init`".
3. **Make the demo a tested artifact.** Add `nerd demo` to copy a working project, and run the README commands in CI so they cannot drift again.
4. **Generate commented templates** with every key, its type, default and one line of meaning. Make `config validate` load the sheets and check references, not just file existence.
5. **Expose the sheet builder on the CLI:** `nerd samples infer FASTQ_DIR --pattern …` to draft a sheet and `nerd samples check SHEET` to validate it. Accept a CSV directly in `nerd run create`.
6. **Add `nerd doctor`** for the whole project: project found, database readable, ShapeMapper binary or image present, R present if an R engine is selected, FASTQ paths reachable.

## Modularity: engines swap cleanly, steps and experiment types do not

The vision of "different analysis at each step" is about half built. Three of the four engine families have a clean abstract base class, a registry decorator and typed request and result objects. Above that level, everything is hard-coded.

| What a user wants to change | What it takes today |
| --- | --- |
| Swap the fit engine for a time course, NMR fit or temperature gradient | One class and a decorator. This works well. |
| Swap the mutation counter | Edit an `if` chain in `mutcount/__init__.py`. `spats.py` exists but is not wired in. |
| Use an engine that lives outside the nerd package | Not possible. There is no entry-point or path discovery, and no `nerd plugin list`. |
| Add a new step | Edit five places: the `RunStep` enum and `WORKFLOW_SUMMARIES` in `cli.py`, `TASK_REGISTRY`, and `WORKFLOWS`, `WORKFLOW_KEYS`, `template_for` and `_validate_required` in `configuration.py`. Then schema, export and docs. |
| Analyze something that is not a time course (a titration, a single time point) | A schema change. `probe_reactions` requires `reaction_time`, `temperature`, `probe_concentration`, `rt_protocol` and `treated`, and the sample sheet requires all 15 columns. |
| Run steps in sequence | One `nerd run` per step, by hand. Steps declare no inputs or outputs; they couple through database state. |

Three structural causes sit behind that table.

**Tasks are large and own everything.** `tempgrad_fit.py` is 1,751 lines, `mut_count.py` 1,447 and `timecourse.py` 1,042. Each holds its own selection SQL, marshalling, persistence and summary. The engine interface is narrow, which is good, but a new analysis shape cannot reuse a task.

**Engines do not declare their options.** `engine_options`, `plugin_options`, `params` and `filters` are free-form dictionaries. Nothing can validate them, document them or generate a template from them.

**Results live in three parallel stores.** `nmr_fit_*`, `probe_tc_fit_*` and `tempgrad_fit_*` have the same run-plus-parameters shape. Exports, QC and the web UI each have to be written three times.

### What to build

1. **One self-describing spec per workflow and per engine:** name, summary, option schema (type, default, one line of meaning), the upstream data it requires, what it produces, and its QC checks. Derive the CLI choices, validation, templates, docs and a machine-readable description from that one object. This removes the five-place registration and most doc drift at once.
2. **Discover engines through Python entry points** so a lab can add one without forking nerd. Move the mutation counter onto the same registry.
3. **Declare `requires` and `produces` on each step.** `nerd status` and a `nerd run --through STEP` then fall out of the declarations.
4. **Loosen the reaction model.** Keep today's columns as the "time course" experiment type and add a per-reaction conditions table for other designs.
5. **Later: one fit-run store with a `kind` column.** Worth doing only alongside a schema version and real migrations, which do not exist yet (three ad hoc `ALTER TABLE` calls in `db/api.py`).

## LLM readiness

nerd is closer to LLM-friendly than most lab tools, but an LLM can currently write a config that validates, runs, and silently does the wrong analysis. For users who delegate config writing to a model, that is the main risk.

**What already helps.** `--json` gives a stable summary, including a clean failure object with a code and message. Unknown top-level and workflow-level keys get a "did you mean" suggestion. `config validate`, `config show` and `db path` exist. Startup takes 0.35 s, so an agent can call it freely.

**What trips a model up:**

| Problem | Evidence |
| --- | --- |
| Nested keys are not validated | A `tempgrad_fit` config with `reaction_typ`, `bufer`, `temprature_unit` and `weigthed` passed `config validate` and ran to `completed` with a fit |
| Many spellings per concept | Reaction groups in `probe_timecourse` are accepted as `rg_ids`, `reaction_group_ids`, `reaction_groups` or `rg`; `drop` accepts eight names for its source file |
| No machine-readable description | `WORKFLOW_KEYS` lists key names only: no types, defaults or meanings. A model must read source to write a config. |
| Docs describe tables that do not exist | `sample-organization.md` names `core_task_members`, `core_cached_tasks`, `tempgrad_series`, `tempgrad_series_params` and `tempgrad_series_diagnostics`. None are in the schema, so SQL written from the docs fails. |
| The suggested next action fails | Every synchronous run ends with `next: nerd task show N`, which errors for synchronous tasks. An agent that follows it loops. |
| User errors arrive as tracebacks | A missing sheet row or a wrong workflow name produces about sixty lines of Rich traceback in human mode |
| No version signal | There is no `--version` and no changelog, so a model cannot tell which nerd it is driving |
| No agent-facing file | No `AGENTS.md` or `CLAUDE.md` in the repo; `tempgrad-fit.md` is three lines; `drop` has no reference page |

### What to build

1. **`nerd describe WORKFLOW --json`**, generated from the specs above: every key, type, default and meaning, as JSON Schema. Validate nested blocks against it and reject unknown keys.
2. **One canonical name per concept.** Keep aliases working for a release, but warn when one is used.
3. **`--dry-run` on every step:** print what would be selected (samples, groups, sites, points) without writing. A person or a model can then confirm the selection before running.
4. **Ship an `AGENTS.md`**, and have `nerd init` drop one into each project: step order, the path rule, how to check status, and the `describe` and schema commands. Generate it from the specs so it stays true.
5. **`nerd db schema`** to print the live schema, and generate the database docs page from it. Add views for NMR fits and "latest fit per site" so a model does not have to pivot the tall parameter tables.
6. **One-line errors with a hint;** tracebacks only under `--verbose`. Add `--version` and a changelog.

## Bugs found while running it

Thirteen defects reproduced in the scratch environment, most severe first. Each is a discrete fix, separate from the design work above.

| Severity | Bug | Where |
| --- | --- | --- |
| High | `nerd task show N` and `nerd task logs N` fail for every synchronous task with "Task N has no asynchronous attempts". Synchronous is the default mode, and its summary recommends exactly this command. | `latest_attempt_for_task`, `scheduler/store.py:197`; `build_summary` in `tasks/base.py` |
| High | `nerd task list` crashes with a traceback once any `cached` task exists. `cached` is missing from the list of terminal states, so it is sent for reconciliation. | `list_tasks`, `scheduler/service.py` |
| High | A run that did no work is recorded as `completed`, then reused as a cache hit. The cache key is the config hash only. | `Task.exec` in `tasks/base.py`; `utils/hashing.py` |
| High | A failed `nmr_create` leaves partial rows. A reaction stayed in the database without its trace files, and the next step failed on it. Each database call commits alone; a task is not one transaction. | `tasks/nmr_create.py`, `db/api.py` |
| High | A filter naming a buffer that does not exist is dropped with a warning and the fit proceeds. | `tasks/tempgrad_fit.py:323` |
| Medium | `trace_files.<role>.path` is rewritten to an absolute path under the config folder, which then bypasses `search_roots`. The string form works; the mapping form (used by the adduction demo) cannot import. | `path` in `_PATH_KEYS`, `utils/config.py`; `_resolve_trace_path` |
| Medium | A relative `fq_dir` in a sample sheet resolves against the output folder, not the sheet. | `tasks/create.py` |
| Medium | Local commands run under `/bin/sh`, but `mut_count` emits `set -euo pipefail`. On Debian or Ubuntu (`sh` is dash) every local `mut_count` fails with "Illegal option -o pipefail". macOS and Quest are unaffected. | `runners/local.py`; `tasks/mut_count.py:776` |
| Medium | `plugin doctor shapemapper` on a native-binary config prints "Inspection failed … no image is required", exits 1, and never checks that the binary exists. `mut_count` then fails with only "exit code 2". | `cli.py`, `containers.py` |
| Medium | `engine: ode_fit` completes successfully with every round skipped. | `plugins/timecourse/ode_fit.py` |
| Medium | `config validate` checks that a sheet file exists, not that it has rows or valid references. | `_validate_input_paths`, `configuration.py` |
| Low | `demo_folder/06_probe_tempgrad_fit/config.yaml` is invalid YAML (orphaned list at line 24). | demo |
| Low | Two tests fail on a fresh install with current Typer 0.29 and Click 8.5; 236 pass. Dependencies have lower bounds only. | `tests/test_cli.py`, `tests/test_cli_aliases.py` |

## Engineering hygiene

The test suite is good (238 tests, 8 seconds) but nothing runs it automatically, and the package metadata contradicts the code in three places.

| Area | Finding |
| --- | --- |
| CI | The two GitHub workflows deploy docs and build the ShapeMapper container. Neither runs `pytest`. |
| Empty tests | `tests/test_db_api.py` and `tests/test_tasks_mut.py` are zero-length. The database layer (1,863 lines) has no direct tests. |
| Python version | `pyproject.toml` says `>=3.8`. Fourteen dataclasses use `slots=True`, which needs 3.10. |
| License | `pyproject.toml` says MIT. `LICENSE.md` and the README say CC BY-NC-SA 4.0. |
| Install instructions | The README clone URL is the placeholder `github.com/<lab>/NERD.git`. |
| Uncommitted work | `dev` has 39 modified files and several new untracked modules (`nerd/ssh.py`, `nerd/webui/structure.py`) since the last commit. |
| Tracked build files | 18 `.pyc` files are committed to git. |
| Schema changes | No schema version. Upgrades are ad hoc `ALTER TABLE` calls; an old project database has no declared compatibility. |

One risk to check rather than a finding: the database runs in SQLite WAL mode, and this checkout lives in Dropbox. If project databases also sit in synced folders, a sync during a write can produce conflicted copies.

## Recommended order of work

Fix trust first, then onboarding, then the design. Each stage is useful on its own.

1. **Fix the five High bugs.** `task show` for synchronous runs, the `task list` crash, zero-work runs and the cache key, one transaction per task, and filters that match nothing. These are small changes that remove the wrong-answer paths.
2. **Make the demo run and keep it running.** Adopt the single path rule, repair the demo configs, give the demo a project file, and add CI that runs `pytest` plus the README commands.
3. **Surface QC.** Add `checks` to the result contract, report the time-course metrics already stored, write `qc.json`, then add `report.html` and `nerd status`.
4. **Introduce workflow and engine specs.** Derive strict validation, commented templates, `nerd describe` and `AGENTS.md` from them.
5. **Give sample entry a terminal path.** `nerd samples infer`, `nerd samples check`, and `nerd doctor`.
6. **Open up the architecture.** Entry-point discovery, `requires` and `produces` on steps, a looser reaction model, and schema versioning before any store merge.

## Limits of this audit

This was a hands-on run of the Python paths on one machine, so several parts of nerd were not exercised.

- The environment was Linux with Python 3.10 and the newest dependency versions, not your macOS or Quest setup. The `pipefail` bug and the two failing tests are specific to that difference.
- ShapeMapper, the R engines, the Slurm and SSH executors and the container path were not run.
- Time-course fit numbers come from synthetic modification rates I generated, with half the sites flat by design.
- The web UI was not opened in a browser. I read its routes only, so I have no findings on how well it handles sample creation.
- I did not assess the numerical correctness of any fit model.
