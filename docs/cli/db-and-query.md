# Stores, status and queries

A nerd experiment keeps its records in SQLite files under `.nerd/`. `nerd status`,
`nerd query`, `nerd export` and `nerd db` read all of them together and never
change them. Select the experiment with `--experiment DIR`, as elsewhere in the CLI;
by default it is the experiment around the working directory.

## The store files

| File | Who writes it | What it holds |
| --- | --- | --- |
| `.nerd/inputs.sqlite` | the experiment owner, with `nerd create` | constructs, buffers, probes, additives, sequencing runs, samples, reaction groups, NMR reactions, and the owner's create tasks |
| `.nerd/results/<netid>.sqlite` | that person, with any other workflow | every mut_count, timecourse, nmr_kinetic_fit and tempgrad result they made, and their task records |

`nerd experiment new` creates the inputs store, owned by the experiment owner. A
person's results file is created by their first run, so several people can
analyze one experiment (a shared Dropbox folder, say) without writing to the same
file. A results file is read only when it is named after its owner; other
`*.sqlite` files in `.nerd/results/`, such as a Dropbox "conflicted copy", are
skipped, and `nerd db check` lists them.

Results are versioned. Running a workflow again on the same subject (a sample,
reaction group, NMR reaction or series) with changed inputs or settings makes a
new version; an identical run is a cache hit and records nothing new
(`force: true` in the workflow block makes a new version anyway). Every read
uses, for each subject, **the most recent usable result** (`completed` or
`completed_with_warnings`) from anyone, unless you narrow it with `--owner` or
`--task-id`. `nerd results list` shows the versions; see
[Results: versions and picks](#results-versions-and-picks).

**0.2 databases.** nerd 0.3 does not read a 0.2 database (`.nerd/nerd.sqlite`)
and has no migration. Every command refuses a 0.2 project with one line and a
hint: create a new experiment with `nerd experiment new` and re-import its samples
with `nerd create samples`.

## Commands

| Command | What it shows |
| --- | --- |
| `nerd status [--group LABEL] [--owner NETID] [--json]` | The QC matrix: each reaction group's mut_count, timecourse and tempgrad state, and each NMR reaction's fit and tempgrad state. |
| `nerd results list [--step S] [--group G] [--sample S] [--all-versions] [--person NETID] [--json]` | Results from everyone: by default each person's most recent version per subject. |
| `nerd results show RESULT_ID [--json]` | One result: its status, what it uses and what uses it, its settings, its pick, QC, task, run directory and report. |
| `nerd results pick\|reject\|unpick RESULT_ID... [--json]` | Mark your own results. |
| `nerd db info [--json]` | Each store file: role, owner, schema version, the nerd version that made it, row count and path. |
| `nerd db schema [--json]` | Every store table and `v_*` view with column types, meaning and units, plus the fit parameter names (`fit_params` in JSON). |
| `nerd db summary [--json]` | Counts across every file: inputs, results by step, status, owner and pick, fits per round or kind, tasks per state and the latest task. |
| `nerd db check [--json]` | Checks that every reference between the files resolves (a result's uses, subject and task). Exits 1 when one does not. |
| `nerd query "<SQL>" [--limit N] [--json \| --csv]` | Rows from one read-only `SELECT` or `WITH` statement. |

`nerd status` marks each cell with its review progress (the same states the
web UI's sidebar shows):

| Mark | Meaning |
| --- | --- |
| `✓` | accepted: the current version is accepted (picked by its owner; a mut_count result with status `completed` counts without a pick) |
| `●` | ran: a usable result waits for a verdict |
| `⚠` | ran, with warnings: needs a real accept |
| `◐` | partial: some subjects accepted or ran, not all |
| `…` | running: a result is pending or running |
| `✗` | failed, nothing usable |
| `·` | not run |
| `⊘` | excluded from the group's fit |
| `–` | does not apply to this row |

The *current version* of a result is the highest usable version of its
lineage (owner, step, subject) that is not rejected, so a newer version needs
a new verdict, and rejecting it makes the version before it current again.
Accepted is computed, never stored. A mut_count cell counts accepted samples
out of those the group's fit did not leave out (`7/7`). A timecourse cell adds
the round its fits reached (`C`onstrained, `G`lobal or `F`ree), and `*` when
it is stale: the mut_count results it used are no longer each sample's most
recent. The `latest` column names the owner and version of the newest
selected result. `--owner NETID` counts only that person's results.

`--json` writes the matrix (schema 2.0). Each cell keeps its `state` (`done`,
`partial`, `running`, `failed`, `not_run`, `n/a`: whether a usable result
exists) and adds `progress`: `{state, counts | result_id, owner, version,
status, accepted_via, fresh, n_failed}`, and a timecourse cell `n_staged`
(drops staged for its next refit). `nerd results pick` and `reject` set the
same marks the web UI's accept and reject set; the UI's also record a history
event.

`nerd db check` reports errors (`dangling_use`, `dangling_subject`,
`dangling_task`, `duplicate_result`), warnings (`unknown_person`, for a
`done_by` or `added_by` that names no single person) and the files it skipped
(`skipped_file`).

## Results: versions and picks

```bash
nerd results list                                   # each person's latest version per subject
nerd results list --step timecourse --group 70_3 --all-versions
nerd results show res_0193...                       # settings, uses, used by, task, run directory
nerd results pick res_0193...                       # several IDs at once are all marked or none
```

`nerd results list` prints one row per result (`RESULT STEP SUBJECT PERSON
VERSION STATUS PICK CREATED`), in step order. `--group` lists the group's own
results, its samples' results and the results that use either; `--sample`
the sample's results and those that use it; `--subject` matches any
subject's ID or label (a series key, an NMR reaction). `--json` writes
`{"schema_version": "1.0", "results": [...]}`.

A pick is your mark on one of your results: `picked`, `rejected` or none
(`unpick`). Only the person whose results file holds a result can mark it;
picking someone else's result fails and names them. A pick is shown in
`nerd results`, `nerd db summary` and the `pick` column of `v_results`; reads
still use each subject's most recent usable result.

## Canonical views

Start queries from these views rather than the store tables. Column names
carry their units (`_per_s`, `_s`, `_c` for °C, `_m` for molar,
`_kcal_per_mol`, `_k`); `ln_*` columns are natural logs. `nerd db schema`
lists the meaning and units of every column.

| View | One row per | Highlights |
| --- | --- | --- |
| `v_samples` | sample (and derived sample) | conditions, `reaction_groups`, `additives`, FASTQ paths |
| `v_reaction_groups` | reaction group | `rg_label`, `varies`, fixed conditions, `n_samples`, `n_treated`, `n_untreated` |
| `v_results` | result header, from every file | `step`, `subject_label`, `owner`, `version`, `status`, `is_latest`, `n_uses`, `qc_warn`, `qc_fail` |
| `v_mut_count` | nucleotide and valtype of each sample's selected mut_count result | `fmod`, `read_depth`, `outlier`, the sample's conditions |
| `v_timecourse_rates` | site and valtype: its best fit in each group's selected timecourse result | `kobs_per_s`, `ln_kobs`, `kdeg_per_s`, `kappa`, their errors, `r2`, `temperature_c`, `best_fit_kind`, `best_round`, `reached_constrained`, `round_note` |
| `v_nmr_rates` | fit in each NMR reaction's selected nmr_kinetic_fit result | `k_value`, `k_error`, `k_units` (1/s for `lmfit_deg`, 1/(M·s) for `ode_lsq_ntp_add`), `kdeg_per_s`, `r2`, `fit_status` |
| `v_tempgrad_fits` | Arrhenius or two-state curve in each series' selected tempgrad result | `series_key`, `ea_kcal_per_mol`, `slope_k`, `intercept_ln_per_s`, `dh_kcal_per_mol`, `tm_c`, errors, `r2` |
| `v_tempgrad_points` | temperature point of each selected series | the value, `value_units` and the result it came from |
| `v_result_uses` | use of one result by another | the used result's step, owner, version and status, and `resolved` |

Each value view also has an `_all` form (`v_mut_count_all`,
`v_timecourse_rates_all`, `v_nmr_rates_all`, `v_tempgrad_fits_all`,
`v_tempgrad_points_all`) with every version and status. Every row carries
`result_id`, `owner`, `version`, `status`, `pick`, `created_at` and `task_id`.
`v_probe_modrates` and `v_probe_site_rates` keep the 0.2 names and columns for
old queries.

Renames from 0.2: `fit_run_id` and `fmod_run_id` are `result_id`; `nt_id` is
gone (a nucleotide is its construct and `site`); `to_drop` is gone (an
excluded sample is a use with role `excluded`); in `v_tempgrad_fits`,
`rg_id` and `tg_id` are `series_key`.

### Which timecourse fit is "best"

A timecourse result stores one fit per site for each round it runs: free,
global (or profiled global), and constrained. When it is recorded, one fit
per (site, valtype) is marked best: among the site's fits that have a finite
`kobs`, the one from the latest round (constrained, then global or profiled
global, then free), ties going to the later fit. `v_timecourse_rates`,
`nerd export timecourse`, the web UI and, by default, `tempgrad` use it.
Across results, the reaction group's most recent usable result wins, even if
it stopped at an earlier round. You can always see where the best fit stopped:

- `best_round` is `free`, `global`, `global_profiled` or `constrained`, and
  `reached_constrained` is 1 only for constrained fits.
- `round_note` gives the stored status and note of the later rounds of the
  same result, for example
  `round3_constrained: skipped - No constrained kdeg value supplied or produced by round 2.`,
  and the reason a later per-site fit gave no `kobs`. It is NULL when no
  later round was stored, which usually means the run did not request one.

For a site whose own fit has no kdeg, `kdeg_per_s` and its error come from
the shared kdeg of the same round, then from the result's global round.

## `nerd query`

```bash
nerd query "SELECT rg_label, site, base, kobs_per_s, best_round
            FROM v_timecourse_rates WHERE reached_constrained = 0"
nerd query "SELECT * FROM v_nmr_rates" --json
nerd query "SELECT sample_name, site, fmod FROM v_mut_count" --csv > fmod.csv
nerd query "SELECT step, owner, COUNT(*) FROM v_results GROUP BY step, owner"
```

At most `--limit` rows (default 1000) are returned; a note on stderr says
when more exist. `--json` prints `columns`, `rows`, `row_count`, `limit` and
`truncated`. Duplicate column names get a numeric suffix (`id`, `id_1`).

The query cannot change anything:

- every store file is opened read-only (`mode=ro`), and the connection is set
  `PRAGMA query_only`;
- the statement must be a single statement starting with `SELECT` or `WITH`,
  so `PRAGMA`, `ATTACH`, `VACUUM INTO`, `BEGIN` and every write statement are
  refused;
- an authorizer allows only reads and functions, so a write hidden behind
  `WITH ... DELETE`, a pragma table function such as `pragma_table_info()`,
  or `load_extension()` is refused too. Use `nerd db schema` for column
  information.

A refused statement exits with code 2 and `Query refused: ...` on stderr; an
SQL error such as an unknown column exits with code 1.
