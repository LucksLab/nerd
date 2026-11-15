# Database inspection and queries

`nerd db` and `nerd query` read the project database without changing it.
Select the database with `--db PATH` or `--project DIR`, as elsewhere in the
CLI. Only `nerd db migrate` writes.

| Command | What it shows |
| --- | --- |
| `nerd db path` | The resolved database file. |
| `nerd db info [--json]` | Schema version, `nerd_meta` and row counts per table. |
| `nerd db schema [--json]` | Every table and view with column types, meaning and units, plus the fit parameter names (`fit_params` in JSON). |
| `nerd db summary [--json]` | Counts per domain, site fits per round, best fits per round, NMR fits per plugin and status, tasks per state and the latest task. |
| `nerd db migrate [--dry-run] [--json]` | Upgrades the schema, backing the file up first. |
| `nerd query "<SQL>" [--limit N] [--json \| --csv]` | Rows from one read-only `SELECT` or `WITH` statement. |

`db schema` and `db summary` also work on a database that still needs
`nerd db migrate`. The exports, the web UI and the `v_*` views need the
current schema; they tell you to migrate when it is older.

## Canonical views

Start queries from these views rather than the tall `*_fit_params` tables.
Column names carry their units (`_per_s`, `_c` for °C, `_m` for molar,
`_kcal_per_mol`); `ln_*` columns are natural logs. `nerd db schema` lists the
meaning and units of every column, and the same rows are in the
`meta_dictionary` table.

| View | One row per | Highlights |
| --- | --- | --- |
| `v_probe_site_rates` | site (rg_id, nt_id, valtype): its best probe time-course fit | `kobs_per_s`, `ln_kobs`, `kdeg_per_s`, `kappa`, their errors, `r2`, `temperature_c`, `probe_conc_m`, `best_fit_kind`, `best_round`, `reached_constrained`, `round_note` |
| `v_probe_modrates` | nucleotide and valtype, from the latest mut_count run of each sample | `fmod`, `read_depth`, `outlier`, `reaction_time_s`, reaction metadata |
| `v_nmr_rates` | latest completed fit per (reaction, plugin, species, model) | `k_value`, `k_error`, `k_units` (1/s for `lmfit_deg`, 1/(M·s) for `ode_lsq_ntp_add`), `r2` |
| `v_tempgrad_fits` | latest fit per target (fit kind, data source, fit name, series label) | `ea_kcal_per_mol`, `slope_k`, `intercept_ln_per_s`, `dh_kcal_per_mol`, `tm_c`, errors, `r2` |

**Breaking change.** The views `probe_tc_fits_view` and
`tempgrad_2statefit_params_view` were removed. Use `v_probe_site_rates` and
`v_tempgrad_fits` instead (two-state melts are the rows with
`fit_kind = 'two_state_melt'`).

### Which probe fit is "best"

A probe_timecourse task stores one fit per site for each round it runs:
free, global (or profiled global), and constrained. `probe_tc_fit_runs.is_best`
marks the one fit per (rg_id, nt_id, valtype) that every reader uses: the
`v_probe_site_rates` view, `nerd export probe_timecourse`, the web UI and, by
default, `tempgrad_fit`. Among the site's runs that have a finite `kobs`, the
best one is:

1. from the newest task;
2. then from the latest round: constrained, then global or profiled global,
   then free;
3. then the newest run.

So a newer task wins even if it stopped at an earlier round. You can always
see where the best fit stopped:

- `best_round` is `free`, `global`, `global_profiled` or `constrained`, and
  `reached_constrained` is 1 only for constrained fits.
- `round_note` gives the stored status and note of the later rounds of the
  same task, for example
  `round3_constrained: skipped - No constrained kdeg value supplied or produced by round 2.`,
  and the reason a later per-site fit gave no `kobs`. It is NULL when no
  later round was stored, which usually means the task did not request one.

For a site whose own fit has no kdeg, `kdeg_per_s` and its error come from
the shared kdeg of the same task and round, then from the task's global
round.

## `nerd query`

```bash
nerd query "SELECT rg_label, site, base, kobs_per_s, best_round
            FROM v_probe_site_rates WHERE reached_constrained = 0"
nerd query "SELECT * FROM v_nmr_rates" --json
nerd query "SELECT sample_name, site, fmod FROM v_probe_modrates" --csv > fmod.csv
```

At most `--limit` rows (default 1000) are returned; a note on stderr says
when more exist. `--json` prints `columns`, `rows`, `row_count`, `limit` and
`truncated`. Duplicate column names get a numeric suffix (`id`, `id_1`).

The query cannot change anything:

- the database is opened read-only (`mode=ro` and `PRAGMA query_only`);
- the statement must be a single statement starting with `SELECT` or `WITH`,
  so `PRAGMA`, `ATTACH`, `VACUUM INTO`, `BEGIN` and every write statement are
  refused;
- an authorizer allows only reads and functions, so a write hidden behind
  `WITH ... DELETE`, a pragma table function such as `pragma_table_info()`,
  or `load_extension()` is refused too. Use `nerd db schema` for column
  information.

A refused statement exits with code 2 and `Query refused: ...` on stderr; an
SQL error such as an unknown column exits with code 1.
