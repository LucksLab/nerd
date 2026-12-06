# NMR reactions: the `nmr_create:` block

A create config's `nmr_create:` block registers NMR reactions and their trace
files in the experiment's inputs store, enabling the downstream `nmr_kinetic_fit`
workflow. `nerd create nmr` imports a config that holds one (it stops when
the config has none); `nerd create samples` also imports it beside a
`create:` block in the same config. You can inline reactions in YAML or point
to a CSV sheet. The old `nerd run nmr_create` exits 2 and names `nerd
create nmr`.

Full key reference: [reference/create.md](../reference/create.md#the-nmr_create-block) (generated from the spec).

```
nerd create nmr PATH/TO/config.yaml
nerd create nmr PATH/TO/config.yaml --dry-run   # list the reactions and traces it would register
```

As with every import, only the experiment owner can run it; see
[create](create.md).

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
| `reactions` | The NMR reactions to import: a list of mappings, or a CSV sheet. Each needs `reaction_type` (`deg` or `add`), `temperature`, `replicate`, `num_scans`, `time_per_read` (min), `total_kinetic_reads`, `total_kinetic_time` (s), `probe`, `probe_conc` (M), `probe_solvent`, `substrate`, `substrate_conc` (M), `buffer`, `nmr_machine` and `kinetic_data_dir`. |
| `trace_files` | Mapping of trace roles (e.g., `decay_trace`, `peak_trace`, `dms_trace`) to file paths, relative to the config file. Can be `{path, species}` for adduction traces. |

Optional: `mnova_analysis_dir`, `raw_fid_dir` for bookkeeping, and
`additives`. Unknown reaction keys are errors with a did-you-mean suggestion.
`probe` and `buffer` resolve like a sample's (see
[Registry entries](create.md#registry-entries-constructs-buffers-probes-additives)),
so the built-in `dms` probe needs no definition. A degradation reaction's
substrate is `none`.

Local paths (`kinetic_data_dir`, `mnova_analysis_dir`, `raw_fid_dir` and each
trace file) are stored relative to the experiment root, so the experiment works
from any labmate's copy of the synced folder. A path on another drive is
stored absolute, with a `path_not_portable` warning.

`search_roots` was removed: a config that still sets it is rejected. Write each
trace path relative to the config file instead (search root `../data` plus
trace `nmr/a.csv` becomes `../data/nmr/a.csv`).

---

## Outputs

- One NMR reaction per entry in the inputs store (temperature, replicate, buffer, probe, substrate), with its trace files (role, path, species). Importing the same reactions again changes nothing.
- `nerd status` lists the NMR reactions under "NMR reactions".
- `qc.json` and `report.html` in the run directory, `outputs/<label>/create/create_<time>__cfg-<hash>/`.

---

## Examples

```bash
# Import degradation reactions
nerd create nmr 01_create_samples/configs/create_nmr_deg_samples.yaml

# Import adduction reactions
nerd create nmr 01_create_samples/configs/create_nmr_add_samples.yaml
```

After the import, run `nmr_kinetic_fit` with `fit_type: degradation` or `fit_type: adduction` to fit the registered reactions.
