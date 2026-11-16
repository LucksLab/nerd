# `nerd run create`

`nerd run create` ingests metadata (constructs, buffers, sequencing runs, samples) into the project database. It is typically the first workflow you run when setting up a new analysis.

Full key reference: [reference/create.md](../reference/create.md) (generated from the spec).

````bash
nerd run create PATH/TO/config.yaml
nerd run create PATH/TO/config.yaml --dry-run   # show what would be imported; writes nothing
````

The project database (`.nerd/nerd.sqlite`, found from the config's location) is used unless `--db` is given.

---

## Configuration Layout

Every config has two top-level sections:

```yaml
run:
  label: create_all_samples         # used in output paths

create:
  buffers: buffers.csv
  constructs: constructs.csv
  sequencing_runs: sequencing_runs.csv
  samples: probing_samples.csv
  derived_samples: derived.csv      # optional
```

- **`run` block** – standard NERD metadata (label, output directory, execution backend, resources).
- **`create` block** – describes what to import, under the section keys `samples`, `constructs`, `buffers`, `sequencing_runs` and `derived_samples` (the singular spellings are errors). Values can be inline objects _or_ CSV filenames relative to the config. Paths inside a sheet (`fq_dir`, `nt_info`) are relative to the sheet.

### CSV Mode

When a value is a string (e.g., `samples: probing_samples.csv`), `nerd create` treats it as a sheet:

- `buffers.csv` → inserted into `meta_buffers`.
- `constructs.csv` → inserted into `meta_constructs` (optionally with `nt_info` paths).
- `sequencing_runs.csv` → inserted into `sequencing_runs`.
- `probing_samples.csv` → inserted into `sequencing_samples`, plus derived `probe_reactions`/`probe_reaction_groups`.

Columns should match the spreadsheet headers (see `examples/create_all_samples/to_import/`). Extra columns are ignored; missing required columns raise errors.

### YAML Mode

You can inline dictionaries instead of CSV files:

```yaml
create:
  buffers:
    - name: Schwalbe_bistris
      pH: 6.5
      composition: Tris/Bicine
      disp_name: pH6.5_A
  constructs:
    - family: HIV
      name: fourU_new
      version: 2
      sequence: ACTG...
      disp_name: 4U_wt
      nt_info: fourU_wt_nt.csv     # optional relative path
```

Inline mode is best for small test cases; CSV mode scales better for large studies.

---

## Sample Ingestion Details

When loading samples from CSV:

- `fq_source` selects `local`, `remote_hpc:<configured alias>`, or the reserved `sra` placeholder. Omitted values remain backward-compatible and default to `local`.
- Local FASTQ directories and both read files are checked on this computer. Remote HPC directories and reads are checked through their configured SSH alias.
- `sequencing_run_name` is used to look up (or create) sequencing runs.
- `construct` and `buffer` names are resolved against the database (using either `disp_name` or `name`). Missing references throw errors before any reactions are inserted.
- `reaction_group` labels are turned into `probe_reaction_groups`, and each sample becomes a row in `probe_reactions` with the associated metadata (`temperature`, `reaction_time`, etc.).

If you omit constructs or buffers in the sheet, you may supply defaults in the YAML; otherwise, `nerd create` requires every sample to specify a valid reference.

---

## Trace of Inserted Objects

The task writes two log files in the run directory:

- `created_objects.json`
- `created_objects.json` (and a human-readable `created_objects.log`)

Both summarize how many buffers, constructs, sequencing runs, and samples were created or updated. Use them to confirm the import before running downstream tasks.

---

## Common Flags

| Option | Description |
|--------|-------------|
| `CONFIG_PATH` | Path to the YAML config (required). |
| `--db` | SQLite database path; defaults to the project database. |
| `--dry-run` | Validate and list what would be imported, without writing. |
| `--verbose` | Enables DEBUG logging. |
| `--log-file` | Write logs to a custom path. |

Because `nerd run create` runs inside the CLI’s task framework, you can also set `threads`, `mem_gb` and `time` in the `run` section to scale the job.

---

## Examples

````bash
# Metadata (buffers, constructs, sequencing runs) from the demo project
nerd run create 01_create_samples/configs/create_meta.yaml

# Probing samples from a sheet
nerd run create 01_create_samples/configs/create_probing_samples.yaml
````

Once metadata is ingested, you’re ready to run `nmr_*` or `probe_timecourse` tasks on the same database.
