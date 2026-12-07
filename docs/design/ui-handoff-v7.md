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
| S10 | **Sample create** | `webui/app.py` and `nerd/sheetbuilder` (patterns, fills, groups, ladders, import) | Move this into the services (done: `nerd.services.draft`, beside `services.inputs`), and share one draft with the terminal wizard (`sample-draft.json`, with a revision counter). Allow **several name patterns**, tried in order. List the FASTQ folder locally or on Quest. Check, then import (all or nothing) or write config files. |

## 4. API contract

All endpoints sit under `/api` and are JSON. FastAPI publishes OpenAPI at `/api/openapi.json`, and the frontend generates its types from that (`openapi-typescript`). IDs are the store's global IDs (`smp_…`, `grp_…`, `res_…`, `tsk_…`). Units follow the store: seconds, M, °C, 1/s and kcal/mol. The UI formats them for display.

The shapes extend `docs/design/fixtures/*.json`. Where a fixture has the field, keep its name.

**Errors.** A refused request returns `{error, hint, type}`. The status says who must act:
- 403: only the owner may do this;
- 404: no such experiment, result or task;
- 409: a stale draft revision, or another writer holds the file;
- 400: any other user error.

`{e}` is the experiment's `exp_` ID. The server reaches only experiments the person has opened, which are listed in the user config. See `nerd/api/app.py` and `nerd/api/deps.py`.

### Who and where
| Method and path | Returns |
|---|---|
| `GET /me` | `{person: {id, netid, name}, lab: {name, path} \| null, lab_warning, people: [{id, netid, name}], setup_needed, now}`. `people` is the lab registry's people, for names and initials; `setup_needed` is true until `nerd setup` has set a NetID; `now` is the server's clock (ISO, UTC). |
| `GET /experiments` | Home's list, as in `experiments.json`, plus `kind` (`probing` / `nmr` / `both`), `role`, `loaded` (false when the folder cannot be read here, with `problem` saying why) and `opened_at`. `counts` adds `sequencing_runs`. `title` is null: experiments have no title yet. |
| `GET /experiments/{e}` | header: name, title, kind (`probing` / `nmr` / `both`), owner, `role` (`owner` / `collaborator`), counts, plus `default_executor`, `executors` and `output_dir` |
| `GET /settings?experiment=` | `{experiment, lab, lab_warning, sections: [{section, rows: [{key, value, source, origin, overrides}]}]}`, for the Settings page. Sections are each step's defaults (`mut_count defaults`, `timecourse defaults`, `tempgrad defaults`, `nmr_kinetic_fit defaults`: every key `nerd defaults show` lists) and each executor the experiment or lab defines (`executor quest`). `source` is the level that set the value: `nerd` (nerd's default; for an executor field, a packaged preset), `lab`, `experiment`, and for an executor field also `user` or `env`. `overrides` names the next lower level's value it replaces (`lab: 4`, `nerd: false`), else `""`; `origin` is the file that set it (`""` for nerd's). Without `?experiment=`, only the lab and user levels count. |
| `GET /lab/registry` | the joined lab's registry, `{constructs, buffers, additives, probes, people}`, with the item shapes of the inputs' `registry`. nerd's built-in probes (`prb_dms`, `prb_etoh`) are listed unless the lab has its own; with no lab joined (or one not synced yet) they are all there is, and the other lists are empty. |

### The tree and progress (S7)
| Method and path | Returns |
|---|---|
| `GET /experiments/{e}/tree?owner=` | `{experiment, kind, owner, group_steps, nmr_steps, groups, nmr_reactions, series, states, legend}`: groups, each with its reactions and their sequencing samples, or the NMR reactions. Each node carries `progress: {step: {state, n_accepted, n_ran, n_total, running, note}}`, plus `n_excluded`, `n_failed`, `fresh`, `n_staged` (drops staged for the group's next refit), `round` (timecourse: the round its fits reached), `symbol`, and for one subject its `result_id`, `version`, `owner` and `accepted_via`. `state` is `none`, `ran`, `accepted`, `running`, `excluded` (the group's chosen fit left the sample out), `na`, or `partial` for a node over several subjects of which some, not all, are accepted or ran. `nerd status` shows the same states. `owner=` counts one person's results. A `tempgrad` entry also lists its `series` (series IDs; `[]` when none). `series` lists each tempgrad series with a result the reader sees: `{id, label, source, group_ids, nmr_reaction_ids, temperatures_c, progress: {tempgrad}}`. `id` is the series key (the result's subject); `source` is `timecourse`, `endpoint` or `nmr`; `label` is short, e.g. `4U_wt · schwalbe-bistris · dms · 25–45 °C` or `NMR deg · dms · 25–37 °C` (prefixes and concentrations dropped; temperatures as min–max); `group_ids` and `nmr_reaction_ids` are the rows whose results it used. |

### Inputs
| Method and path | Returns |
|---|---|
| `GET /experiments/{e}/inputs` | sequencing runs, samples, reaction groups and NMR reactions, as in `inputs.json` and `nmr.json`, with the registry entries they reference: `registry: {constructs, buffers, additives, probes, people}`, as in `lab.json`. A sample also lists all its groups (`reaction_groups`; `reaction_group` is the first) and `fq_dir`, `fq_source`; `derived_samples: [{id, name, sample, kind, tool}]` lists samples made from another; an NMR reaction adds `label` (its data folder), `additives`, `substrate_concentration_m`, `probe_solvent` and its acquisition fields. A nucleotide's `region` is the store's `base_region` (a string). |

### Results
| Method and path | Returns |
|---|---|
| `GET /experiments/{e}/results?step=&subject=&owner=&latest=` | `{experiment, results}`: a list as in `results.json`, without `payload`, plus `accepted`, `accepted_via` (`pick`, or `qc` for a mut_count that completed with no QC warning), `is_latest` (the current version: the highest usable version not rejected), `fresh` (the current version, waiting for a verdict), `current_version`, `latest_version` and `person`. `latest=false` lists every version; `subject` is an ID or a label. |
| `GET /results/{id}` | the full result and `payload`, by step (below), and `changes` (a refit's, below; else null) |
| `GET /results/{id}/log` | the raw run log, as text (S6): ShapeMapper's log for mut_count, else the task's logs. 404 when the run directory is not in this folder. |
| `POST /results/{id}/accept`, `/unaccept`, `/reject` | the updated result (S1), with `changed` (false when it already had that verdict). Refused for someone else's result (403). Accepting a version that is not the current one, or a result still pending or running, is 409; a failed result is 400. Rejecting the current version makes the one before it current again. Each verdict records a history event. |

`payload` for each step:
- **mut_count:** `reactivity` per valtype and site (`site[]`, `base`, one list per valtype, `depth[]`); `metrics` (S6): `[{name, value, units, description}]` in the S6 order, only what the tool reported; `qc`.
- **timecourse:** `temperature_c`; `sites` (each site's best fit); the `rounds`, and for each round its status, note, metrics and the per-site params (kobs, kobs_err, model, r2). Every site row (in `sites` and in each round) has `kappa` and `fmod0` (null when the fit does not give them) beside `kdeg_per_s`, for the fitted curve fmod(t) = 1 − exp(−kappa·(1 − exp(−kdeg·t))) + fmod0; `best_round`; `kdeg` (S5): `{round, value_per_s, se_per_s, half_life_s, ci95, ci95_rel, n_sites, n_sites_total, chi2_red, nmr_ratio, reference, checks[], flags[]}`. `checks` are the review checks (`kdeg_ci95_rel`, `global_sites_fraction`, `global_chi2_red`, `kdeg_reference_fold`), each `{name, value, warn, fail, level, source, comparator, placeholder}` (D4); `reference` is the seed's `{result_id, step, kdeg_per_s, ratio, nmr}` when the fit was seeded.
- **tempgrad** and **nmr_kinetic_fit:** as in the fixtures. nmr_kinetic_fit adds `trace: {t_s[], values[], species, fitted[] | null, units} | null`: the reaction's trace file the fit read (`decay_trace` for `lmfit_deg`, `peak_trace` for `ode_lsq_ntp_add`), read as the plugin reads it (`time` in s; `peak_integral` in `a.u.`, or `peak` as a `fraction`). `fitted` is the model at `t_s` from the stored params (`amplitude·exp(−t/tau)`; for adduction the unreacted fraction from the plugin's ODE), null when the params do not give it. At most 500 points, evenly subsampled. `trace` is null when the file cannot be read here.

### Review loop (S3, S4, S5)
| Method and path | Returns |
|---|---|
| `GET /results/{id}/residuals?valtype=` | `{result_id, group_id, valtype, valtypes, times[], sites: [{site, base, round}], cells: [[resid_sd \| null]], observed, fitted, residual_sd, samples: [{sample_id, sample_name, time_s, treated, excluded}], left_out, threshold: {warn, fail, source, placeholder}, suggested: [{sample_id, sample_name, site, base, valtype, resid_sd}]}`. Rows are samples (time points), columns sites; `suggested` are the cells past the `residual_outlier_sd` warn level (D4). A timecourse result only (400 otherwise). |
| `GET /results/{id}/kdeg-context` | `{result_id, group_id, temperature_c, kdeg, groups: [{group_id, label, temperature_c, kdeg_per_s, se, result_id, this_group}], nmr: [{temperature_c, k_per_s, se, result_id}], nmr_fit: {result_id, target_label, ea_kcal_per_mol, ln_a} \| null, free_round_kdeg: [{site, valtype, kdeg_per_s, r2}], candidates, chosen}`. `kdeg` is the payload's. `candidates` (D5) are `[{kind: timecourse \| nmr \| nmr_arrhenius \| saved, seed, result_id, label, kdeg_per_s, se_per_s, temperature_c, probe_id, buffer_id, probe_concentration_m, match: {same_probe, same_buffer, probe_concentration_diff_m, temperature_diff_c}, ratio, chosen}]`, from this experiment, best match first; nerd never picks one. `seed` is the refit's `kdeg_seed` value; `chosen` is the result this version was seeded from. `saved` waits for A6. |
| `GET /experiments/{e}/staged?group=` | `{experiment, staged}`: my staged exclusions, each `{id, owner, person, group_id, group_label, kind, sample_id, sample_name, site, valtype, reason, created_at, task_id, task_state}`. `task_id` is the refit using the drop (null while it waits). |
| `POST /experiments/{e}/staged` | `{group_id?, kind, sample_id, site?, valtype?, reason}`. Without `group_id`, it stages the sample in every time group that holds it (a point: in its one time group). Returns `{staged: [row]}`, each row with `created` (false when the same drop was already staged). |
| `DELETE /staged/{id}` | the removed row. 403 for someone else's drop, 409 while a refit uses it. |
| `POST /experiments/{e}/groups/{g}/refit` | `{result_id?, kdeg_seed?}` (optional; default: your current version, no seed). Starts timecourse with the staged exclusions as `POST /run` does, and returns `{task_id, state, step, executor, remote, command, group_id, group_label, refit_of, staged[], kdeg_seed, person}` as soon as the task is recorded. When the task finishes with a usable result, the drops it used are deleted and a `refit` event is recorded; otherwise they wait for the next refit. The result has a `changes` block: `{refit_of, dropped[], kdeg_seed, median_r2_before, median_r2_after, n_sites_moved, moved[]}`, `n_sites_moved` counting the sites whose k_obs moved more than 1.5×. Nothing staged and no seed is 400; a second refit of the group while one runs is 409. |

### Running steps
| Method and path | Returns |
|---|---|
| `GET /specs/{step}?experiment=` | the step's JSON Schema, as `nerd describe --json` gives it (`schema`), and the form: `properties: {key: {type, x-kind, description, default, x-nerd-default, x-source, x-origin, x-unit, enum, x-optional}}`, one per dotted key. `default` is what a run gets; `x-source` is `nerd`, `lab` or `experiment` (with `?experiment=`, that experiment's defaults count). |
| `POST /experiments/{e}/run` | `{step, subjects[], set{}, uses{}, exclude[], outliers[], executor, force, dry_run, missing}`. `subjects` are `grp_` IDs (or labels), `smp_` IDs and `nmr_` IDs. With `dry_run`, it returns `{selection, commands, makes}`, plus `units`, `skipped`, `notes`, `executor`, `remote`, `label`, `command` (the equivalent `nerd run` line), `config` and `sources`. Without it, it returns `{task_id, step, executor, remote, state, command}` as soon as the task is recorded, while the run goes on in the server; an error before that (a bad key, nothing selected, another writer) is a 400 or 409. It mirrors `nerd run STEP` (`--detach --profile NAME` for a remote executor, which the server then follows until it ends). |
| `GET /experiments/{e}/tasks?owner=&state=&step=&limit=`, `GET /tasks/{id}?refresh=`, `GET /tasks/{id}/logs?tail=` | tasks, as in `tasks.json` (`{experiment, tasks}`), everyone's, newest first; each task adds `experiment`, `subjects[]` (the subject IDs it runs on), `results[]` (the results it made), `progress` (0–1), `label`, `ended_at` and `units` (a batch's work units). `state` is nerd's task state (pending, submitted, running, awaiting_collection, collecting, completed, completed_with_warnings, partial_success, failed, failed_qc, cancelled). `GET /tasks/{id}` adds `unit_tasks`, `transitions`, `artifacts`, `run_dir`, `output_dir` and `refreshed`; `refresh=true` asks the executor first (your own task only). Logs are text. |
| `GET /experiments/{e}/events?poll=&heartbeat=` (Server-Sent Events) | task state changes, new results and new events, so the right panel and the sidebar update live. Each message's `data` is one of `{type: "ready", experiment, at}` (first), `{type: "task", task}`, `{type: "result", result}` (a summary: id, step, subject, owner, version, task, status, qc, pick, message, created_at), `{type: "event", event}` (a history event, as `GET /history` gives it, without `subject_label`), `{type: "staged", owner, groups}` (someone's staged drops changed in these groups), `{type: "tree"}` (progress changed: re-read the tree). The stream only reads the store files; `event` and `staged` come from B3b's watchers (`nerd.services.live.add_watcher`). |
| `POST /executors/{name}/check?experiment=` | `{ok, host, user, message, checked_at}` (S9), plus `executor`, `remote_base_dir`, `entries` (how many names the folder holds) and `hint` |

### History (S8)
| Method and path | Returns |
|---|---|
| `GET /experiments/{e}/history?before=&limit=` | `{experiment, events, next_before}`: events from every person, newest first, each `{id, owner, person, at, kind, subject_kind, subject_id, subject_label, result_id, detail, derived}`. `kind` is `accept`, `unaccept`, `reject`, `stage_drop`, `unstage_drop` or `refit` (stored, append-only), or `run`: one per top-level task, derived at read time from the task rows (`derived: true`, its task ID as `id`). `before` is the previous page's `next_before`; `limit` is 1–500 (default 50). |

### Create (S10; experiment owner only, read-only for others)

There is one draft per experiment, `.nerd/sample-draft.json`, shared with `nerd webui create` and the terminal wizard. Every request that changes it carries the `revision` it was based on, and returns `{result, draft}`, where `draft` is at its next revision. A stale revision gets 409. Anyone but the owner gets 403 on a change and may read everything. The services are in `nerd/services/draft.py`, and the Pydantic models in `nerd/api/routes/create.py`.

**The draft** is `{experiment, experiment_name, owner, can_edit, revision, updated_at, updated_by, label, source, fq_source, fq_dir, patterns[], label_template, columns[], rows[], counts: {rows, unmatched, read}, staged: {construct\|buffer\|sequencing_run: [..]}, resolution, groups[], last_import}`.
- A row is `{uid, values, origins, context, unmatched, pattern, pattern_index}`. `values` are the sample sheet's columns (`sample_name`, `r1_file`, …). `origins` say where each cell came from: `fastq`, `pattern`, `group`, `batch` or `manual`.
- A group is `{key_id, label, varies, fixed, rows: [uid], n_rows, timepoints, ladder: {name, points_s} \| null, needs_ladder, ladder_too_short}`. It keeps `inputs.json`'s `label`, `varies` and `fixed`. `rows` lists draft rows, since the samples have no IDs yet.

| Method and path | Body | Returns |
|---|---|---|
| `GET /experiments/{e}/draft` | | the draft |
| `PUT /experiments/{e}/draft` | `{revision, label?, patterns?, label_template?, rows?: [{uid?, values}], staged?, groups?: [{key_id, label}]}`. `rows` becomes the sheet, in order. A row without `uid` is new, a changed value counts as typed by hand, and rows left out are deleted. | `{result: {changed}, draft}` |
| `POST /experiments/{e}/draft/list` | `{revision, source: local\|quest, dir}`, or `{revision, listing}` (text or names), or `{revision, names}`; `replace?` | `result: {files, pairs, unpaired, added, rows, source, fq_source, fq_dir}`. `quest` is any `ssh_slurm` executor of the experiment, listed over SSH. |
| `POST /experiments/{e}/draft/patterns/preview` | `{patterns?: [..], limit?}` (default: the draft's patterns) | `{revision, patterns: [{pattern, matched, warnings, error}], rows: [{uid, sample_name, pattern: index \| null, values, raw, trailing}], unmatched: [{uid, sample_name}], matched, total}`. Changes nothing. |
| `POST /experiments/{e}/draft/patterns/suggest` | `{name?, patterns?}` (default: the first unread name) | `{revision, name, pattern \| null, based_on, values, raw, reads, unread, message}`. `based_on` is the pattern it edits, or null for a guess from the name. `reads` counts the unread names it reads. |
| `POST /experiments/{e}/draft/patterns/apply` | `{revision, patterns: [..], rows?, force?}` | `result: {patterns: [{pattern, matched, warnings}], matched, unmatched, unmatched_rows, trailing, columns_written, protected_cells, warnings}`. The patterns become the draft's. Each row records the pattern that read it. |
| `GET /tokens`; `POST /tokens/{name}`; `DELETE /tokens/{name}` | `POST`: `{column?, normalize?, values?, scale?, match?, description?}` | `{tokens: [{token, name, column, normalize, scale, values, match, description, source: builtin\|user, replaces_builtin}]}`; `POST` returns the token, and `DELETE` returns `{deleted, builtin_restored}`. Tokens are yours, kept in your user config, not the experiment's. |
| `POST /experiments/{e}/draft/fill` | `{revision, column, value, rows?: [uid]}` | `result: {column, written}` |
| `POST /experiments/{e}/draft/groups/find` | `{revision, label_template?, relabel?}` | `result: {groups, labels_written, times_written, groups_without_ladder, rows_without_timepoint, timepoints_out_of_range, out_of_range_count}` |
| `POST /experiments/{e}/draft/groups/{label}/ladder` | `{revision, ladder: saved name}` or `{revision, points_s}` or `{revision, text}`, with `name?`. With none of them, the ladder is cleared. | `result`: as for find, plus `ladder: {name, points_s} \| null` |
| `GET /ladders`; `POST /ladders` | `POST`: `{name, points_s \| text}` | `{ladders: [{name, points_s, source: lab\|user, path, added_by, added_at}], saves_to: lab\|user, lab, warning}`; `POST` returns `{ladder, saved_to, status: added\|unchanged\|replaced}`. With a lab, a ladder is a registry entry (`<lab>/registry/ladders/`), and other times under the same name are refused. Without one, it is kept in your user config. |
| `POST /experiments/{e}/draft/check` | | `{revision, ok, checks: [{step: source\|names\|details\|groups, ok, message}], errors, warnings, summary}`. Each issue names its `step`. |
| `POST /experiments/{e}/draft/import` | `{revision, dry_run?}` | `{ok, status, task_id, counts, errors, warnings, draft}`. Each issue is `{source: draft\|import, severity, code, rows, column, line, hint}`. All or nothing: on errors `ok` is false (still 200), and nothing is written, not even a task record when the checks find the problem. |
| `POST /experiments/{e}/draft/write-config` | `{revision, csv?, ignore_errors?}` | `{revision, paths, configs, commands, mode, sample_count, entity_counts}`. Refused (400) while the sheet has errors, unless `ignore_errors`. |

### Changes made while building the API (B3c)
The tables above now say these:
- `GET /me` gains `lab_warning`, `people`, `setup_needed` and `now`.
- `GET /experiments` items gain `kind` (with `both`), `role`, `loaded`, `problem` and `opened_at`; `counts` gains `sequencing_runs`; `title` is null. The header gains `default_executor`, `executors` and `output_dir`.
- Inputs gain `registry`, `derived_samples`, a sample's `reaction_groups`, `fq_dir` and `fq_source`, and more NMR reaction fields.
- `GET /specs/{step}` takes `?experiment=` and returns `properties` (with `x-source`: `nerd`, `lab` or `experiment`) beside `schema`.
- `POST /run` takes `missing`; its answers are spelled out (dry run and started run).
- Tasks gain `experiment`, `subjects`, `results`, `progress`, `label`, `ended_at` and `units`; `GET /tasks/{id}` takes `refresh` and adds its detail; logs take `tail` and are text.
- The event stream's messages are typed; the first is `ready`; `poll` and `heartbeat` tune it.
- The executor check takes `?experiment=` and adds `executor`, `remote_base_dir`, `entries` and `hint`.

### Changes made while building the API (B3b)
The tables above now say these:
- The tree takes `?owner=`; its wrapper and the extra progress fields are spelled out, and `partial` joins the states.
- The results list is `{experiment, results}` and adds `accepted_via`, `current_version`, `latest_version` and `person`; `GET /results/{id}` adds `changes`.
- A verdict returns `changed`; the 409 and 400 cases are spelled out.
- The payloads are spelled out: mut_count's `metrics` items, timecourse's `temperature_c`, `sites`, round metrics, and `kdeg`'s `round`, `ci95_rel`, `reference` and `checks`.
- Residuals add `result_id`, `group_id`, `valtype(s)`, `observed`, `fitted`, `residual_sd`, `left_out` and `threshold`; `samples` and `sites` are objects; `suggested` items add `resid_sd`.
- k_deg context adds `kdeg`, the `candidates` the person chooses from (D5) and `chosen`; groups and NMR points carry their result IDs; `nmr_fit` is the NMR Arrhenius fit, or null.
- Staged lists are `{experiment, staged}`; `POST` returns `{staged}`; `DELETE` returns the removed row; a row adds `task_id` and `task_state`.
- Refit takes `{result_id?, kdeg_seed?}` and answers like `POST /run`, with the drops it uses; the drops are deleted only when its result is usable.
- The stream's `staged` message carries `owner` and `groups`.
- History is `{experiment, events, next_before}` and pages with `before`; `run` entries are derived from the task rows.
- Accepted is `{experiment, results}`.

### Changes made while wiring the frontend
The tables above now say these:
- The tree adds `series` (each tempgrad series with its label, source, groups, NMR reactions, temperatures and progress), and a `tempgrad` progress entry lists its `series`.
- Timecourse site rows add `kappa` and `fmod0`.
- The nmr_kinetic_fit payload adds `trace` (the data the fit read and the fitted curve).
- `GET /settings?experiment=`: settings with their levels and what each overrides.
- `GET /lab/registry`: the joined lab's registry, or nerd's built-in probes.

### Interpret
| Method and path | Returns |
|---|---|
| `GET /experiments/{e}/accepted?step=` | `{experiment, results}`: accepted results, everyone's, as in the results list. Until A6 exists, Interpret reads these (D1). |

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

### Confirmed by Edric (2026-12-06)

Where a ruling differs from the recommendation above, the ruling wins.

- **D1, D2, D3, D6, D7, D9:** as recommended.
- **D4:** the prototype's numbers become nerd's packaged defaults, and `lab init` writes them into `lab.toml` `[qc]`, where they can be edited:
  - k_deg CI ±30 %;
  - fewer than 50 % of sites in the global fit;
  - reduced χ² above 1.5;
  - NMR ratio outside 0.5–2×;
  - `timecourse.residual_outlier_sd = 3`, a placeholder for Edric to revise.

  Every threshold shows where it came from (nerd default or lab), and the cards are coloured from the start.
- **D5, changed:** nerd does not pick a k_deg reference automatically. `kdeg-context` lists every k_deg that is available, and **the person chooses**. Both kinds of source are candidates:
  - (a) **earlier probing fits**: the global k_deg of other timecourse results, with their temperature, probe, buffer and concentration;
  - (b) **independent NMR**: nmr_kinetic_fit degradation results, alone or through an Arrhenius fit.

  Each candidate shows how it matches: the same probe and buffer, and how far its probe concentration and temperature are from the group's. The choice is recorded on the next version as a `kdeg_seed` use, so the result says which reference it used.

  Candidates come from the same experiment. Once saving to lab (A6) exists, results saved to lab also count. Other experiments' personal files are never read, which keeps the rule that experiments are compared only through saved results.
- **D8, changed: "experiment" everywhere.** The CLI, API, files, messages and docs say experiment, not project:
  - `nerd experiment new|open|list`;
  - `.nerd/experiment.toml`;
  - `exp_` IDs;
  - API paths `/experiments/{e}/…` in place of `/projects/{p}/…`, and `experiment` for every `project` field in §4.

  Python identifiers inside nerd (`ProjectConfig`, `find_project`, `nerd/project.py`) are not renamed; nobody outside the code sees them.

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
