# `nerd run probe_timecourse`

`nerd run probe_timecourse` fits chemical probing time-course data stored in `probe_fmod_values`, producing per-nucleotide parameters (free fits, global deg fits, constrained refits). Results are written to `probe_tc_fit_runs`/`probe_tc_fit_params` and JSON artifacts for each reaction group.

Full key reference: [reference/probe_timecourse.md](../reference/probe_timecourse.md) (generated from the spec).

```
nerd run probe_timecourse PATH/TO/config.yaml
nerd run probe_timecourse PATH/TO/config.yaml --dry-run   # groups, sites and points it would fit
```

The project database (`.nerd/nerd.sqlite`, found from the config's location) is used unless `--db` is given.

---

## Configuration Layout

```yaml
run:
  label: probe_tc_demo

probe_timecourse:
  engine: python_baseline
  rounds:
    - round1_free
    - round2_global
    - round3_constrained
  reaction_groups: [101, 102]   # ids or labels
  valtype:
    - modrate
    - GAmodrate
  min_points: 3
  overwrite: true

  engine_options:
    global_selection: ac_only
    global_filters:
      r2_threshold: 0.75
    initial_kdeg: 0.0025
```

### Key Fields

| Field | Description |
|-------|-------------|
| `engine` | Registered timecourse engine (`python_baseline` is the default). |
| `rounds` | Subset of the three-stage workflow (free, global, constrained). |
| `reaction_groups` | Reaction groups (ids or labels) to process; or set `missing_only: true`. |
| `valtype` | Which value type(s) to use. Provide a string for one, or a list (e.g., `[modrate, GAmodrate]`) to aggregate multiple. |
| `min_points` | Minimum points required per nucleotide (default 3). |
| `overwrite` | When true, existing fits in `probe_tc_fit_runs` are replaced. |
| `engine_options` | Engine options, checked against the engine's spec: `initial_kdeg`/`initial_log_kdeg`, `constrained_kdeg`, `global_selection`, `global_filters`, `initialize_kdeg_arrhenius`, and (python_baseline) the `global_profiled_bounds*` keys. |
| `global_metadata` | Free-form notes stored with each fit (analyst, notes). Engine settings placed here are errors that name `engine_options`. |

Additional selectors: `nt_ids`, `fmod_run_id`, `rt_protocol`, `done_by`, `outliers`, `include_dropped_samples`. The old keys `rg_ids`, `reaction_group_ids`, `rg`, `reaction_group` and `RT_protocol` are errors that name `reaction_groups` / `rt_protocol`. See the demo configs under `demo_folder/05_probe_tc_kinetics/`.

---

## Workflow Overview

1. **Round 1 (`round1_free`)** – independent per-nucleotide fits of κ, k_deg, and f_mod0; k_obs is derived as κ × k_deg.
2. **Round 2 (`round2_global`)** – global k_deg using filtered nucleotides (A/C only, R² threshold, etc.).
3. **Round 3 (`round3_constrained`)** – refit each nucleotide with k_deg fixed from round 2.

You can run any subset of rounds depending on the goal (e.g., skip global and only produce free fits by listing `round1_free`).

---

## Outputs

- Per-nucleotide parameters and diagnostics in `probe_tc_fit_params` (tall format).
- Run-level metadata in `probe_tc_fit_runs` (fit kind, rg_id, nt_id, timestamp).
- JSON summaries under `<output_dir>/<label>/probe_timecourse_latest/results/`.

---

## Examples

```bash
# Full three-round fit for the demo's reaction groups
nerd run probe_timecourse 05_probe_tc_kinetics/config.yaml

# Only run free fits (rounds: [round1_free])
nerd run probe_timecourse configs/probe_timecourse_free.yaml
```

Once fits are completed, downstream tasks (e.g., `tempgrad_fit` with `data_source: probe_tc`) can reuse the stored kinetics for Arrhenius analysis.

## Select pending reaction groups

```yaml
probe_timecourse:
  missing_only: true
  # Optional: restrict to these reaction-group IDs or labels.
  reaction_groups: [26, "my-group"]
```

Without a group selection, `missing_only: true` selects groups with mutation-rate
values and no rows in `probe_tc_fit_runs`. Any existing fit excludes the group,
regardless of engine or round. Dropped samples do not qualify a group unless
`include_dropped_samples: true` is set. Omit `missing_only` to explicitly refit
selected groups, subject to the normal overwrite settings.

Detached submissions plan one task per selected reaction group. Time-course
fitting currently executes in the submitting process; these tasks do not launch
parallel Slurm compute jobs.
