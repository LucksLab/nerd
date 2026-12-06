# nerd web UI: handoff for implementation (v7)

This is the handoff from the design prototype to the build. Two sessions build from it in parallel:

- **Backend:** the 4.5b API (B3), plus the store and service additions the UI needs.
- **Frontend:** the 4.6 Svelte app.

Written 2026-12-05, against `dev` at 01aef88 (nerd 0.3.0) and the B1 services work in progress.

**Sources, in order of authority:**
1. This document. Its decisions (§5) override the sources below.
2. `docs/design/prototype-v7/`: the reference for layout, wording and behaviour. Open it with `python -m http.server` from `docs/design/` at `/prototype-v7/`. It reads `../prototype/fixtures.js`.
3. `docs/design/ui-plan-v6.md` §10 (v7 to v7.7): the reasons behind each choice.
4. `docs/design/ui-brief.md`: the glossary, the hierarchy, and the screens not redesigned since (Setup, Home, Settings, Lab).
5. `docs/design/fixtures/*.json`: the proposed data shapes. The API settles them (§4).

The prototype is not code to port. It is one 2,400-line file in which later functions override earlier ones. Read it for behaviour, then write the Svelte app fresh.

## 1. What the UI is

### Mode, step and page

There are two modes, switched by a slide switch at the top of the sidebar. `M` toggles them, and the whole app changes look:
- **Process** (wrench icon, amber): diagnostic work on your own results.
- **Interpret** (brain icon, violet): accepted results only, final.

In Process, a step bar sits under the top bar:
- probing experiments: **Mutation count › Group fit › Series fit**, with Series fit optional;
- NMR experiments: **Reaction fit › Series fit**.

Each step has a run table, which is the list, and a result page, which opens with `d=1`.

**The review loop** runs on every result page: Check › Drop › Re-fit › Accept.
- The verdict bar holds the QC line, the suggested outliers and the actions.
- On Group fit, the residual grid stages drops (one time point, or one point), and "Re-fit without them" runs in place and shows what changed.
- Accept makes the result final and green. `N` goes to the next item waiting for review.

**Progress colours**, the same everywhere a tic-tac appears:
- empty: imported, not analysed;
- yellow: ran, not reviewed;
- green: accepted;
- partly done: the segment fills green, then yellow, then empty, in proportion.

Other marks: hatched means left out on purpose, dashed means doesn't apply, and a pulsing yellow means running. QC warnings and failures never colour a tic-tac. They are in the hover text and the verdict bar.

### Frame

- **Sidebar:**
  - the mode switch, ＋ New experiment and Search (`/`);
  - the experiment tree (experiment › reaction group › reaction), with one tic-tac per row: three segments for probing, two for NMR;
  - you (name and initials, "Lucks Lab").
- **Top bar:** the breadcrumb, a mode badge, History, and `›_`, which shows the CLI command for this view.
- **Right panel:** running tasks and recent results to review.

### Routes

The URL hash is the state, and every view can be copied as a link.

| Route | Screen | Prototype function |
|---|---|---|
| `#/p/EXP/count[?g=&rx=&s=&d=1]` | Mutation count: list, then the sample page | `viewCount`, `viewReview`, `countMain` |
| `#/p/EXP/group[?g=&d=1]` | Group fit: list, then the group page (k_deg section, residual grid) | `viewGroupFit`, `viewReview`, `kdegCard`, `residGrid` |
| `#/p/EXP/series[?s=&d=1]` | Series fit | `viewSeriesFit` |
| `#/p/EXP/reaction[?nx=&d=1]` | NMR reaction fit | `viewReactionFit` |
| `#/p/EXP/interpret[...]` | Interpret: gallery, then series, group and reaction pages, and compare | `viewInterpret`, `viewCompare` |
| `#/p/EXP/history` | History by day | `viewHistory` |
| `#/p/EXP/import?step=source\|names\|details\|groups\|create` | New samples wizard | the last `viewCreate` |
| `#/`, `#/setup`, `#/settings`, `#/lab` | Home, first run, settings, lab | `viewHome`, `viewSetup`, `viewSettings`, `viewLabV1` (v1 designs, not refined) |

The scope parameters are `g` (reaction group), `rx` (reaction), `s` (series) and `nx` (NMR reaction). The prototype's default landing page is a demo convenience. The real app opens Home.

## 2. How the work splits

```
B1 services (in progress) ──► Backend: B3 API + store additions (§3, §4) ──┐
                                                                          ├─► Integration
Frontend: Svelte app on a mock adapter (§6) ──────────────────────────────┘
```

- **Backend** starts once B1 (`nerd/services/`, results pick/reject, `run STEP` flags) is merged into `dev`, or it branches from B1's branch.
- **Frontend** starts now. It codes against the TypeScript types for §4, served by a mock adapter that reads the fixtures. It switches to HTTP when the backend lands.
- **The contract** is §4. Either side may change it, but only by editing §4 in its branch and saying so in its report.

## 3. Store and service additions

The prototype assumes these, and nerd lacks them. They are the backend's job, and each one names its decision in §5.

| # | Addition | Today | Proposal |
|---|---|---|---|
| S1 | **Accept** | `results.pick` (`picked` / `rejected`), per person; `services.results.pick` | Accept means pick. Unaccept clears the pick. "Accepted" means the latest version is picked, so a newer version needs a new verdict. Once A6 exists, accept also saves to lab (D1). |
| S2 | **Mut count accepted without a click** | none | Computed, not stored: a mut_count result whose QC is `completed` counts as accepted for progress. Warnings need a real pick (D2). |
| S3 | **Staged exclusions**, with a reason | timecourse `exclude` (samples) and `outliers` (`[GROUP:]SAMPLE:SITE_BASE:VALTYPE`) as settings | A new `staged_exclusions` table in the person's results file: `(id, owner, group_id, kind sample\|point, sample_id, site, valtype, reason, created_at)`. Re-fit turns the staged rows into `exclude` and `outliers` on a new version and clears them. Reasons go in the settings under `notes`, kept out of `settings_hash` (D3). A drop from the Mutation count page stages a sample exclusion in every group that holds the sample. |
| S4 | **Residuals and suggested outliers** | per-site params; mut_count values | A service computes a time point × site grid from the fitted model and the values it used: observed, fitted, and residual in SDs. A point is suggested when \|residual\| exceeds a QC threshold, `timecourse.residual_outlier_sd`, which Edric supplies (D4). |
| S5 | **Global k_deg** | The global round records `log_kdeg` and `log_kdeg_err` as params with site NULL (`pipeline/plugins/timecourse/baseline.py`), and `nerd/read/values.py` converts them to `kdeg_per_s`. Rounds record `n_total`, `n_success` and `success_rate`. Reduced χ² is not recorded. | Add reduced χ² and the number of sites in the global fit to the global round's metrics. The service returns these plus the free round's per-site k_deg values, k_deg for every time group in the experiment, and the NMR reference: an Arrhenius fit through matching nmr_kinetic_fit degradation results. The thresholds are QC thresholds (D4), and the matching rule is D5. |
| S6 | **Alignment metrics** | `mut_count_details.output_dir` only | A new `mut_count_metrics(result_id, name, value, units)`, parsed from the counting tool's logs when the result is recorded. The names don't depend on the tool: `read_pairs`, `merged_pct`, `merged_mean_len`, `too_short`, `not_merged`, `aligned_pct`, `aligned_once_pct`, `aligned_multi_pct`, `not_aligned_pct`, `counted_reads`, `median_depth`, `median_mutation_rate`. Plus an endpoint that serves the raw log (D6). |
| S7 | **Progress** | `status_matrix` (JSON schema 2.0) | One service gives the state per subject and step: `none`, `ran`, `accepted`, `running`, `excluded` or `na`, with counts for groups. Both `nerd status` and the sidebar use it, so they always agree. |
| S8 | **History** | tasks; `picked_at` is overwritten | An append-only `events` table in each results file: `(id, owner, at, kind, subject_kind, subject_id, result_id, detail_json)`. Kinds: run, accept, unaccept, stage_drop, unstage_drop, refit, save. History merges everyone's files (D7). |
| S9 | **Quest check** | B2's `executor test` | `POST /api/executors/{name}/check` runs a quick SSH check (connect, list the remote base folder) with a timeout of 10 s or less. Nothing checks in the background. |
| S10 | **Sample create** | `webui/app.py` and `nerd/sheetbuilder` (patterns, fills, groups, ladders, import) | Move this into `services.inputs`, and share one draft with the terminal wizard (`sample-draft.json`, with a revision counter). Allow **several name patterns**, tried in order. List the FASTQ folder locally or on Quest. Check, then import (all or nothing) or write config files. |

## 4. API contract

All endpoints sit under `/api` and are JSON. FastAPI publishes OpenAPI at `/api/openapi.json`, and the frontend generates its types from that (`openapi-typescript`). IDs are the store's global IDs (`smp_…`, `grp_…`, `res_…`, `tsk_…`). Units follow the store: seconds, M, °C, 1/s and kcal/mol. The UI formats them for display.

The shapes extend `docs/design/fixtures/*.json`. Where a fixture has the field, keep its name.

### Who and where
| Method and path | Returns |
|---|---|
| `GET /me` | `{person: {id, netid, name}, lab: {name, path} \| null, now, people: [{id, netid, name}]}`. `now` is the server clock (ISO), so "3 min ago" agrees with the server; `people` is the lab registry's people, for names and initials. |
| `GET /projects` | Home's list, as in `projects.json`, plus `kind` (`probing` / `nmr`) and `loaded` (false when the folder isn't readable here) |
| `GET /projects/{p}` | header: name, title, kind (`probing` / `nmr`), owner, `role` (`owner` / `collaborator`), counts |

### The tree and progress (S7)
| Method and path | Returns |
|---|---|
| `GET /projects/{p}/tree` | groups, each with its reactions and their sequencing samples, or the NMR reactions. Each node carries `progress: {step: {state, n_accepted, n_ran, n_total, running, note}}`. A sample carries `dropped: {reason, staged} \| null` (dropped from fits: staged, or already in the group's latest fit); a group carries `last_failure: {task_id, owner, message, at} \| null` (its newest failed attempt, which left no result). |

### Inputs
| Method and path | Returns |
|---|---|
| `GET /projects/{p}/inputs` | sequencing runs, samples, reaction groups and NMR reactions, as in `inputs.json` and `nmr.json`, with the registry entries they reference |

### Results
| Method and path | Returns |
|---|---|
| `GET /projects/{p}/results?step=&subject=&owner=&latest=` | a list as in `results.json`, without `payload`, plus `accepted`, `is_latest` and `fresh` (this is the latest version and has no verdict yet). A `mut_count` item also carries its `metrics`, for the run table. |
| `GET /results/{id}` | the full result and `payload`, by step (below) |
| `GET /results/{id}/log` | the raw run log, as text (S6) |
| `POST /results/{id}/accept`, `/unaccept`, `/reject` | the updated result (S1). Refused for someone else's result. |

`payload` for each step:
- **mut_count:** `reactivity` per valtype and site (fmod, depth); `metrics` (S6); `qc`.
- **timecourse:** the rounds, and for each round the per-site params (kobs, kobs_err, model, r2, and the fitted `amp` and `baseline`, so the UI can draw the model curve baseline + amp·(1 − e^(−kt)) without fitting); `best_round`; `kdeg` (S5): `{value_per_s, se_per_s, half_life_s, ci95, n_sites, n_sites_total, chi2_red, nmr_ratio, nmr_per_s, flags[]}`. `nmr_per_s` is the NMR reference rate at this temperature.
- **tempgrad:** as in the fixtures.
- **nmr_kinetic_fit:** as in the fixtures, plus `trace: {t_s[], fraction[]}`, the measured points the fit was made from.

### Review loop (S3, S4, S5)
| Method and path | Returns |
|---|---|
| `GET /results/{id}/residuals` | `{result_id, times[], sites[], cells: [[resid_sd \| null]], samples[], left_out[], excluded_points[], threshold_sd, suggested: [{sample_id, site, valtype}]}`. `left_out`: samples this version leaves out (their row is null). `excluded_points`: `"site\|sample_id"` single points left out. A suggestion with `site: null` is a whole time point. |
| `GET /results/{id}/kdeg-context` | `{groups: [{group_id, label, result_id, temperature_c, kdeg_per_s, se}], nmr: [{temperature_c, k_per_s, se}], nmr_fit: {ea_kcal_per_mol, ln_a, reference}, free_round_kdeg: [..], thresholds: {ci_rel, coverage, chi2_red, nmr_ratio: [low, high]}}`. `reference` names the NMR result the line comes from; `thresholds` are the D4 warn levels the stat strip colours by. |
| `GET /projects/{p}/staged?group=` | staged exclusions, mine |
| `POST /projects/{p}/staged` | `{group_id?, kind, sample_id, site?, valtype?, reason, from_step}`. Without `group_id`, it stages the sample in every group that holds it. `from_step` (`mut_count` / `timecourse`) says where the drop was made; a staged item returns it too. |
| `DELETE /staged/{id}` | — |
| `POST /projects/{p}/groups/{g}/refit` | runs timecourse with the staged exclusions, then returns `{task_id}`. When the task finishes, the result has a `changes` block: what was dropped, median R² before and after, and the number of sites whose k_obs moved more than 1.5×. |

### Running steps
| Method and path | Returns |
|---|---|
| `GET /specs/{step}` | the step's JSON Schema, as `nerd describe --json` gives it, with defaults and their sources, for the generated form |
| `POST /projects/{p}/run` | `{step, subjects[], set{}, uses{}, exclude[], outliers[], executor, force, dry_run}`. With `dry_run`, it returns `{selection, commands, makes}`. Without it, it returns `{task_id}`. It mirrors `nerd run STEP`. |
| `GET /projects/{p}/tasks`, `GET /tasks/{id}`, `GET /tasks/{id}/logs` | tasks, as in `tasks.json`, plus `project`, `subjects[]` (the subject ids it runs on, so the sidebar can mark them running), `progress` (0–1) and `results[]` (ids made, once done) |
| `GET /projects/{p}/events` (Server-Sent Events) | task state changes, new results and new events, so the right panel and the sidebar update live. Each message is one of `{type: "task", task}`, `{type: "result", result}` (a summary), `{type: "event", event}` (a history event), `{type: "staged"}`, `{type: "tree"}` (progress changed: re-read the tree). |
| `POST /executors/{name}/check` | `{ok, host, user, message, checked_at}` (S9) |

### History (S8)
| Method and path | Returns |
|---|---|
| `GET /projects/{p}/history?before=&limit=` | events from every person, newest first: `{id, project, owner, at, kind, subject_kind, subject_id, result_id, detail}`, `kind` one of `run`, `accept`, `unaccept`, `stage_drop`, `unstage_drop`, `refit`, `save`, `create` |

### Create (S10; project owner only, read-only for others)
| Method and path | Returns |
|---|---|
| `GET` and `PUT /projects/{p}/draft` | the draft, with `revision`. `PUT` is refused when its revision is stale. Every draft mutation below returns the whole new draft, as `PUT` does, so the sheet never stitches partial updates. |
| `POST /projects/{p}/draft/list` | `{source: local\|quest, dir}` or `{listing}` or `{names}`. Pairs R1 and R2, and returns the rows plus `{files, pairs, unpaired}`. |
| `POST /projects/{p}/draft/patterns/preview` | `{patterns[]}`. Returns how each row parses, which pattern read it, and the unmatched rows. |
| `POST /projects/{p}/draft/patterns/suggest` | a pattern for a given unmatched name |
| `GET /tokens`; `POST` and `DELETE /tokens/{name}` | name tokens |
| `POST /projects/{p}/draft/fill` | `{column, value, rows?: [..]}` |
| `POST /projects/{p}/draft/groups/find`; `POST .../groups/{label}/ladder` | groups and their ladders. `{ladder: index \| null}`; the label `*` sets every time group to its suggested ladder ("Use by temperature for all"). |
| `GET` and `POST /ladders` | saved time ladders |
| `POST /projects/{p}/draft/check` | the checklist: `[{step, ok, message}]` |
| `POST /projects/{p}/draft/import` | the counts, or the errors. All or nothing. |
| `POST /projects/{p}/draft/write-config` | `{csv: bool}`. Returns the paths written. |

### Interpret
| Method and path | Returns |
|---|---|
| `GET /projects/{p}/accepted?step=` | accepted results, everyone's. Until A6 exists, Interpret reads these (D1). |
| `GET /lab/accepted` | results accepted in experiments not open here, for Interpret's sidebar and the Lab page: `{id, project, step, owner, version, subject_label, construct, buffer, additive, probe, temperatures, accepted_at}` |
| `GET /lab/registry` | the lab registry: constructs, buffers, additives, probes, people |
| `GET /settings` | `{sections: [{section, rows: [{key, value, source, overrides}]}]}`, `source` one of `you`, `project`, `lab`, `built-in` |

### Changes made while building the frontend
The frontend (branch `claude/beautiful-noether-1438f3`) needed these, and the tables above now say them:
- `GET /me` gains `now` and `people`; `GET /projects` items gain `kind` and `loaded`.
- Tree: samples gain `dropped`, groups gain `last_failure`.
- Results: `fresh` means "latest and no verdict yet"; `mut_count` list items carry `metrics`.
- Payloads: timecourse sites gain `amp` and `baseline`; `kdeg` gains `nmr_per_s` and `flags`; `nmr_kinetic_fit` gains `trace`.
- Residuals gain `result_id`, `left_out`, `excluded_points`, `threshold_sd`; `site: null` means a whole time point.
- kdeg-context: `groups` entries gain `label` and `result_id`; `nmr_fit` gains `reference`; new `thresholds`.
- Staging takes and returns `from_step`.
- Tasks gain `project`, `subjects`, `progress` and `results`.
- The event stream's messages are typed (`task`, `result`, `event`, `staged`, `tree`).
- Draft mutations return the whole draft; `setLadder` accepts the label `*`.
- New: `GET /lab/accepted`, `GET /lab/registry`, `GET /settings`.

## 5. Decisions

Each decision has a recommendation. The backend session must not start S1 to S8 until Edric confirms them.

| # | Question | Recommendation |
|---|---|---|
| D1 | v7.2 says accepting is saving. The lab store (A6) doesn't exist yet. | Accept writes a pick now. Interpret reads accepted results from the project. When A6 lands, `accept()` also saves to lab, in one service call, so the UI doesn't change. |
| D2 | Store a pick for mut counts that pass QC, or compute it? | Compute it, so nerd never records a verdict nobody gave. |
| D3 | Where do drop reasons live? | In the new version's settings under `notes`, kept out of `settings_hash`. Changing a reason then doesn't make a new version. |
| D4 | QC thresholds for the residual-outlier SD, the k_deg checks (prototype: CI ±30 %, sites below 50 %, χ² above 1.5, NMR ratio outside 0.5–2×) and the alignment cards. | Edric supplies them in lab settings `[qc]`, as for T3. Until then the cards show the numbers without colour, and nothing is suggested. |
| D5 | Which NMR series is a group's k_deg reference? | Same probe and buffer, nearest probe concentration, `reaction_type = deg`, from any experiment in the project's lab. Show which one was used. |
| D6 | Which log fields to store | The S6 list. |
| D7 | Is history per person or for everyone? | Everyone, merged, with names. Each person writes only their own file. |
| D8 | "Experiment" in the UI and "project" in the CLI (v5 vocabulary) | Keep both for now. The UI says experiment, and the API and CLI say project. |
| D9 | Point-level drops in tempgrad | Out of scope. Tempgrad has no `outliers` yet, so the Series fit page has no residual grid. |

## 6. Frontend plan

- **Where:**
  - source in `webui/` at the repository root: Vite, Svelte 5 and TypeScript, with pnpm or npm;
  - the build output goes to `nerd/webui/dist/`, which ships in the wheel, so lab members never need Node;
  - `nerd ui` serves it.
- **Data layer:** one `Api` interface typed from §4, with two adapters.
  - `MockApi` serves `docs/design/fixtures/*.json`, extended with what the prototype invents: unreviewed re-fits, alignment metrics, residuals, k_deg, history events and the create draft. Extend `scripts/make_design_fixtures.py`, and don't hand-edit the JSON.
  - `HttpApi` talks to the real API.
  - Pick one with `?api=mock`.
- **State:** Svelte runes in a few stores: session, project tree, current result and staged exclusions. Hash routing as in the prototype. No scientific logic in the browser: progress, residuals, suggestions and k_deg all come from the API.
- **Charts:** plain SVG Svelte components, one per plot type, following the `dataviz` skill: reactivity bars, depth, alignment funnel, residual grid, log k_deg against T, the k_deg histogram, time-course curves and Arrhenius. No chart library is needed.
- **Build order**, each step usable before the next:
  1. Shell: sidebar with tree and tic-tacs, mode switch, top bar, step bar, right panel.
  2. Mutation count: list and sample page, including Accept and "Drop from fits…".
  3. Group fit: list and group page, with the verdict bar, the k_deg section, the residual grid, staging, re-fit and Accept, and `N` for next.
  4. Series fit, and NMR Reaction fit.
  5. History.
  6. The create wizard: all five steps, with the persistent sample sheet.
  7. Interpret: gallery, pages and compare.
  8. Home, first run and settings, from the v1 designs.
- **Tests:**
  - Vitest for stores and formatting.
  - One Playwright smoke test per route on `MockApi`.
  - Keyboard: `M`, `N`, `A`, `/`, and the arrow keys.
- **Desktop only:** 1280 px and wider. Light theme first.

## 7. Done means

- **Backend:**
  - S1 to S10 and every §4 endpoint, each a thin layer over `nerd/services`;
  - tests for each service and an API test per endpoint against the demo project;
  - `/api/openapi.json` matches §4, or §4 is edited to match;
  - CHANGELOG entries for the store tables;
  - `python -m pytest -q` passes, and so does the demo.
- **Frontend:**
  - every route in §1 works on `MockApi` and matches the prototype's behaviour;
  - the type check passes, and so do the Vitest and Playwright tests;
  - `nerd ui` serves the built app.
- **Integration:**
  - the frontend runs on `HttpApi` against the demo project;
  - each route is walked through by hand, and the differences are fixed or listed.

## 8. Not in this wave

- The Lab module: save to lab, remove, and browsing across experiments (A6, T7).
- Interpret's second level.
- Fits for endpoint groups and concentration groups.
- A shared lab server.
- Dark theme.
- Editing imported inputs.
