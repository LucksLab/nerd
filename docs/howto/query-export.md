# Query and export results

This page reads an experiment's results: what ran, the values themselves,
and CSV for your own analysis. Every command here reads the inputs store and
everyone's results files together and changes nothing. By default each
reads, for every subject, the most recent usable result from anyone; see
[Results and versions](../concepts/results.md) for what that means.

## See what ran

```bash
nerd status                               # reaction groups by step, and NMR reactions
nerd status --group 70_3 --owner abc123
nerd results list --step timecourse       # each person's latest version per subject
nerd results list --group 70_3 --all-versions
nerd results show <result-id>             # settings, uses, used by, QC, task, run directory
```

In the web app, the sidebar shows the same review state, and the
**Interpret** switch (top left) compares accepted results across groups and
labmates:

- Tick results in Interpret's sidebar (a group, series or reaction fit, or a
  reaction's mut count under its group), from any experiment you have open,
  then **Compare**. Any number can be compared; each kind (group fits, mut
  counts, series fits, reaction fits) is compared on its own, coloured A, B,
  C…, with a settings table that has a column per result.
- Group fits show **Rates along the sequence** beside the **Time courses**.
  Click a site to see its time course; shift-click (or ⌘/ctrl-click) to add or
  remove sites, or use **add a site…**. Each site gets its own chart with every
  compared fit's curve and points. The sites stay in the link (`?sites=12,15`).

Each run directory, `outputs/<label>/<step>/<step>_<time>__cfg-<hash>/`,
holds `report.html` (plots) and `qc.json` (checks) for that run.

## Export CSV

```bash
nerd export mut_count --group 70_3 -o mutation-rates.csv
nerd export timecourse --all -o timecourse-fits.csv
nerd export tempgrad --all -o tempgrad-fits.csv
nerd export nmr_kinetic_fit --all -o nmr-fits.csv
```

Choose exactly one selector: subjects by name, `--all`, or `--task-id tsk_…`
(one run's results, even after newer ones). `--owner NETID` keeps one
person's results. Every row ends with `owner`, `version` and `result_id`.
The columns of each export are listed in [export](../cli/export.md).

## Query with SQL

`nerd query` runs one read-only `SELECT` across every store file. Start from
the `v_*` views; their column names carry units (`_per_s`, `_c`,
`_kcal_per_mol`).

```bash
# one sample's reactivity profile
nerd query "SELECT site, base, fmod, read_depth FROM v_mut_count
            WHERE valtype = 'modrate' AND sample_name = 'fourU_WT_65c_rep1_tp1'"

# best kobs per site, and where its fit stopped
nerd query "SELECT rg_label, site, base, kobs_per_s, r2, best_round
            FROM v_timecourse_rates ORDER BY rg_label, site"

# activation energies
nerd query "SELECT series_key, target_label, ea_kcal_per_mol, ea_err_kcal_per_mol
            FROM v_tempgrad_fits"

# everything, as CSV or JSON
nerd query "SELECT * FROM v_nmr_rates" --csv > nmr.csv
nerd query "SELECT step, owner, COUNT(*) FROM v_results GROUP BY step, owner" --json
```

| View | One row per |
|---|---|
| `v_samples`, `v_reaction_groups` | sample; reaction group, with its conditions |
| `v_results` | result, with owner, version, status and pick |
| `v_mut_count` | site and valtype of each sample's current count |
| `v_timecourse_rates` | site and valtype: its best fit in each group's current result |
| `v_nmr_rates` | fit of each NMR reaction |
| `v_tempgrad_fits`, `v_tempgrad_points` | Arrhenius or melt curve; temperature point |
| `v_result_uses` | use of one result by another |

Each value view has an `_all` form with every version. `nerd db schema` lists
every column with its meaning and units.

## In Python

The store files are SQLite. For a notebook, run the query through nerd and
read its CSV:

```python
import io, subprocess, pandas as pd
out = subprocess.run(["nerd", "query", "SELECT * FROM v_timecourse_rates", "--csv", "--limit", "100000"],
                     capture_output=True, text=True, check=True, cwd="/path/to/experiment").stdout
rates = pd.read_csv(io.StringIO(out))
```

Or open a store file read-only in any SQLite tool; the views exist only in
`nerd query`, which reads every file together.

**Reference:** [Stores, status and queries](../cli/db-and-query.md),
[export](../cli/export.md).
