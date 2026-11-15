# `nerd nmr_create`

`nerd run nmr_create` registers NMR reactions and their trace files in the database, enabling the downstream `nmr_kinetic_fit` workflow. You can inline reactions in YAML or point to CSV sheets.

```
nerd nmr_create --config PATH/TO/config.yaml --db PATH/TO/nerd.sqlite
```

If `--db` is omitted, `<run.output_dir>/nerd.sqlite` is used.

---

## Configuration Layout

```yaml
run:
  label: nmr_create_deg

nmr_create:
  reactions:
    - reaction_type: deg
      temperature: 25
      replicate: 1
      probe: dms
      probe_conc: 0.01585
      buffer: Schwalbe_bistris
      substrate: none
      substrate_conc: 0
      num_scans: 64
      time_per_read: 5
      total_kinetic_reads: 96
      total_kinetic_time: 28800
      nmr_machine: A600
      trace_files:
        # Relative to this config file's directory.
        decay_trace: ../demo_data/nmr_degradation_data/dms_schwalbe_25C_rep1.csv
```

### Key Fields

| Field | Description |
|-------|-------------|
| `reactions` | List (or CSV filename) describing each NMR reaction to ingest. |
| `trace_files` | Mapping of trace roles (e.g., `decay_trace`, `peak_trace`, `dms_trace`) to file paths, relative to the config file. Can be `{path, species}` for adduction traces. nmr_create stores the resolved absolute path. |

Optional: `kinetic_data_dir`, `mnova_analysis_dir`, `raw_fid_dir` for bookkeeping.

---

## CSV Mode

If `reactions` is a string (e.g., `reactions: nmr_degradation_samples.csv`), NERD loads that CSV. Headers should match the YAML fields above.

`search_roots` was removed: a config that still sets it is rejected. Write each
trace path relative to the config file instead (search root `../data` plus
trace `nmr/a.csv` becomes `../data/nmr/a.csv`).

---

## Outputs

- Rows in `nmr_reactions` (temperature, replicate, buffer, construct association).
- Trace metadata in `nmr_trace_files` for each role/path/species.
- Run artifacts and logs under `<output_dir>/<label>/nmr_create_latest/`.

---

## Examples

```bash
# Import degradation reactions from CSV
nerd nmr_create --config examples/nmr_create/nmr_create_deg.yaml --db nerd.sqlite

# Inline adduction entries
nerd nmr_create --config configs/nmr_create_add.yaml --db nerd.sqlite
```

After `nmr_create`, run `nmr_kinetic_fit` with `fit_type: degradation` or `fit_type: adduction` to fit the registered reactions.
