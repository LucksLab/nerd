# `nerd run nmr_create`

`nerd run nmr_create` registers NMR reactions and their trace files in the database, enabling the downstream `nmr_kinetic_fit` workflow. You can inline reactions in YAML or point to CSV sheets.

Full key reference: [reference/nmr_create.md](../reference/nmr_create.md) (generated from the spec).

```
nerd run nmr_create PATH/TO/config.yaml
nerd run nmr_create PATH/TO/config.yaml --dry-run   # list the reactions and traces it would register
```

The project database (`.nerd/nerd.sqlite`, found from the config's location) is used unless `--db` is given.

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
      probe_solvent: etoh
      buffer: Schwalbe_bistris
      substrate: none
      substrate_conc: 0
      num_scans: 64
      time_per_read: 5
      total_kinetic_reads: 96
      total_kinetic_time: 28800
      nmr_machine: A600
      kinetic_data_dir: ../demo_data/nmr_degradation_data/dms_schwalbe_25C_rep1
      trace_files:
        # Relative to this config file's directory.
        decay_trace: ../demo_data/nmr_degradation_data/dms_schwalbe_25C_rep1.csv
```

### Key Fields

| Field | Description |
|-------|-------------|
| `reactions` | List of the NMR reactions to ingest (every field above except `trace_files` is required; give `buffer` or `buffer_id`). |
| `trace_files` | Mapping of trace roles (e.g., `decay_trace`, `peak_trace`, `dms_trace`) to file paths, relative to the config file. Can be `{path, species}` for adduction traces. nmr_create stores the resolved absolute path. |

Optional: `mnova_analysis_dir`, `raw_fid_dir` for bookkeeping. Unknown
reaction keys are errors with a did-you-mean suggestion.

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
nerd run nmr_create 01_create_samples/configs/create_nmr_deg_samples.yaml

# Inline adduction entries
nerd run nmr_create 01_create_samples/configs/create_nmr_add_samples.yaml
```

After `nmr_create`, run `nmr_kinetic_fit` with `fit_type: degradation` or `fit_type: adduction` to fit the registered reactions.
