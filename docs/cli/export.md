# Export

`nerd export` writes results as CSV: mutation-count profiles, timecourse
fits, tempgrad fits and NMR kinetic fits. It reads every store file of the
experiment (see [Stores, status and queries](db-and-query.md)) and, by default,
exports the most recent usable result of each subject, from anyone.

```bash
nerd export mut_count|timecourse|tempgrad|nmr_kinetic_fit [SUBJECTS...] [OPTIONS]
```

Every subcommand takes these options:

| Option | Meaning |
| --- | --- |
| `--all` | Every subject with a result of that step. |
| `--task-id tsk_...` | Only the results this task recorded. |
| `--owner NETID` | Only this person's results (their most recent of each subject). |
| `-o`, `--output PATH` | CSV path. Omit it to write CSV to standard output. |
| `--experiment DIR` | Experiment directory. |

Choose exactly one selector: subjects, `--all` or `--task-id`. With none,
or more than one, the command exits 2. Every row ends with `owner`, `version` and `result_id`,
so you can tell which result it came from.

Constructs, buffers and sequencing runs are exported as entry files, not
CSV: `nerd export entries -o DIR` (from this experiment, `--from-db` an old
`nerd.sqlite`, or `--lab`). See [Entry files](entries.md).

## Mutation counts

Export named samples, every sample of some reaction groups, or every sample
with a mut_count result:

```bash
nerd export mut_count sample-a sample-b -o mutation-rates.csv
nerd export mut_count --group 70_3 --group 75_3 -o mutation-rates.csv
nerd export mut_count --all -o mutation-rates.csv
```

The columns are `sample`, `site`, `base`, `valtype`, `mutation_rate`,
`read_depth`, `owner`, `version` and `result_id`.

## Timecourses

Export every site's best fit for some reaction groups, for every group, or for
one task's results:

```bash
nerd export timecourse 70_3 75_3 -o timecourse-fits.csv
nerd export timecourse --all -o timecourse-fits.csv
nerd export timecourse --task-id tsk_01a248b273c4... -o timecourse-fits.csv
```

The columns are `site`, `base`, `construct`, `temp`, `rep`, `buffer`,
`kappa`, `kappa_err`, `kobs`, `kobs_err`, `kdeg`, `kdeg_err`, `r2`, `chisq`,
`best_fit_kind`, `best_round`, `reached_constrained`, `round_note`,
`rg_label`, `owner`, `version` and `result_id`. Here `kappa = kobs / kdeg`;
`kappa` is dimensionless while both rate constants are in 1/s, and `temp` is
in °C.

Each site appears once per group, with its stored best fit: among the site's
fits with a finite `kobs`, the latest round (constrained, then global or
profiled global, then free), ties going to the later fit. This is the same fit
the web UI and `v_timecourse_rates` show; see
[Which timecourse fit is "best"](db-and-query.md#which-timecourse-fit-is-best).
`best_round` (`free`, `global`, `global_profiled` or `constrained`) and
`reached_constrained` say where that fit stopped, and `round_note` holds the
stored reason later rounds did not produce it. With `--task-id`, the rows come
from that task's own results, so an older task can still be exported after a
newer one ran. Failed per-site fits are omitted rather than emitted as blank
rows.

## Tempgrad fits

Export named series (by series key), every series, or one task's results:

```bash
nerd export tempgrad --all -o tempgrad-fits.csv
```

The columns are `series_key`, `fit_name`, `fit_kind`, `data_source`,
`target_label`, `site`, `base`, `valtype`, `construct`, `temperatures_c`,
`n_temperatures`, `ea_kcal_per_mol`, `ea_err_kcal_per_mol`, `slope_k`,
`slope_err_k`, `intercept_ln_per_s`, `intercept_err_ln_per_s`,
`dh_kcal_per_mol`, `dh_err_kcal_per_mol`, `tm_c`, `tm_err_c`, `r2`, `engine`,
`owner`, `version` and `result_id`. Arrhenius rows fill the `ea_`, `slope_`
and `intercept_` columns; two-state melt rows fill `dh_` and `tm_`.

## NMR kinetic fits

Export named NMR reactions (`nmr_` IDs or kinetic data folders), every
reaction, or one task's results:

```bash
nerd export nmr_kinetic_fit --all -o nmr-fits.csv
```

The columns are `reaction`, `reaction_type`, `temperature_c`, `replicate`,
`probe`, `probe_concentration_m`, `substrate`, `substrate_concentration_m`,
`buffer`, `additives`, `species`, `model`, `k_value`, `k_error`, `k_units`,
`kdeg_per_s`, `r2`, `fit_status`, `nmr_reaction_id`, `owner`, `version` and
`result_id`. `k_units` is `1/s` for degradation fits and `1/(M·s)` for
adduction fits.

The 0.2 subcommand `probe_timecourse`, its `--rg-id` option and integer task
IDs are gone: use `timecourse`, reaction group labels and `tsk_` IDs.
