# `nerd create`

`nerd create` imports inputs (constructs, buffers, probes, sequencing runs, samples, reaction groups and NMR reactions) into the experiment's inputs store. It is the first thing you run in a new experiment.

Full key reference: [reference/create.md](../reference/create.md) (generated from the spec).

````bash
nerd create samples PATH/TO/config.yaml             # a create config
nerd create samples PATH/TO/config.yaml --dry-run   # show what would be imported; writes nothing
nerd create samples PATH/TO/samples.csv             # a sample sheet, without a YAML config
nerd create entries entries/                        # .construct, .buffer and .seqrun files (see entries.md)
nerd create nmr PATH/TO/nmr_config.yaml             # a config with an nmr_create: block
nerd create group LABEL --varies time --samples A,B # a new reaction group of imported samples
````

The inputs store is `.nerd/inputs.sqlite` in the experiment that contains the config (or `--experiment DIR`). Only the experiment owner imports inputs: for anyone else, `nerd create` stops with an error naming the owner. Everyone else records their results in their own results file (see [Stores, status and queries](db-and-query.md)).

`nerd create samples` imports everything in a create config, including an `nmr_create:` block beside the `create:` block. `nerd create nmr` is for a config that holds NMR reactions: it stops if the config has no `nmr_create:` block. See [NMR reactions](nmr_create.md) for that block.

An import runs on this computer, in the foreground; it has no `--detach`.

The old `nerd run create` and `nerd run nmr_create` exit 2 and name `nerd create samples` and `nerd create nmr`. A step config given to `nerd create samples` stops with a hint to run it with `nerd run STEP`.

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

- **`run` block** – standard NERD metadata (label, output directory, executor).
- **`create` block** – describes what to import, under the section keys `samples`, `constructs`, `buffers`, `probes`, `additives`, `sequencing_runs`, `reaction_groups` and `derived_samples` (the singular spellings are errors). Values can be inline objects _or_ CSV filenames relative to the config. Paths inside a sheet (`fq_dir`, `nt_info`) are relative to the sheet.

### CSV Mode

When a value is a string (e.g., `samples: probing_samples.csv`), `create` treats it as a sheet:

- `buffers.csv`, `constructs.csv` (optionally with `nt_info` paths) → registry definitions (see below).
- `sequencing_runs.csv` → the `sequencing_runs` table.
- `probing_samples.csv` → the `samples` table, plus the `reaction_groups` their `reaction_group` labels name.

Sample sheet columns: `sequencing_run_name`, `sample_name`, `fq_source`, `fq_dir`, `r1_file`, `r2_file`, `reaction_group`, `temperature`, `replicate`, `reaction_time`, `probe`, `probe_concentration`, `RT`, `treated`, `buffer`, `construct`, `done_by`, and the optional `additives` (e.g. `ZTP:1mM`) and `varies` (`time`, `temperature`, `probe_concentration` or `additive:<name>`). `nerd samples check SHEET` checks a sheet before you import it.

### YAML Mode

You can inline mappings instead of CSV files:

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
      sequence: ggtgtaAGGTTGAACTTTTGAATAGTGgtaaag
      disp_name: 4U_wt
      nt_info: fourU_wt_nt.csv     # optional relative path
```

Inline mode is best for small test cases; CSV mode scales better for large studies.

---

## Registry entries: constructs, buffers, sequencing runs, probes, additives

Constructs, buffers, sequencing runs, probes and additives are registry entries (a sequencing run's ID is `seq_` + a slug of its run name; runs imported by 0.3.6 and older keep their older IDs and are matched by run name). A sample names them (by `name`, `disp_name` or ID), and `create` resolves each reference, in order, against:

1. the definitions in this import;
2. the copies already in the experiment's inputs store;
3. your joined lab's registry (`nerd lab join`; see [lab](lab.md));
4. nerd's built-in entries: the probes `dms` and `etoh` (the untreated control).

So a new user can import without a lab: a sheet whose probes are `dms` and `etoh` needs no probe definitions. A lab's own entry always wins over a built-in one.

To bring constructs, buffers and sequencing runs over from an old database or another experiment, write them as entry files with `nerd export entries` and import them with `nerd create entries`; see [Entry files](entries.md).

Each used entry is copied into the experiment, so the experiment keeps working without the lab folder. With a lab joined, the import's own definitions are also added to the lab registry. Without one they stay in the experiment, with a warning; join a lab later and import again to add them. A definition that differs from the lab's entry with the same ID is an error: registry entries are never changed in place.

---

## Sample Ingestion Details

When loading samples:

- `fq_source` selects `local`, `remote_hpc:<configured alias>`, or the reserved `sra` placeholder. Omitted values default to `local`.
- Local FASTQ directories and both read files are checked on this computer (`check_files: false` skips this). Remote HPC directories and reads are checked through their configured SSH alias.
- `sequencing_run_name` must name a sequencing run in this import or already in the experiment.
- `construct`, `buffer` and `probe` are resolved as described above. Every missing reference is reported (with the rows that use it) before anything is written.
- `reaction_group` labels become reaction groups; a group's `varies` says which condition changes across its samples (time for a timecourse).
- Importing the same rows again changes nothing: they are reported as `unchanged`.

---

## What the import reports

`--dry-run` lists, per table, what would be new and what is unchanged, and every error and warning, and writes nothing. When it finds an error it exits 1 (as `nerd config validate` does), so a script can stop before the real import. A real run prints the same counts in its summary; `--json` puts the whole import report under `metrics.inputs`. The run directory holds `qc.json` and `report.html`.

---

## Reaction groups

A reaction group is a set of samples that differ in one condition, its `varies` (`time`, `temperature`, `probe_concentration` or `additive:<name>`). An import makes groups two ways:

- the `reaction_group` column of a sample sheet (or key of a sample) names the group the sample belongs to;
- a `reaction_groups` entry may list `samples:`, sample names or `smp_` IDs of the same import or already imported.

A sample can be in several groups. Either way, only the group's `varies` may differ among its treated samples (untreated controls are exempt); a group whose samples also differ in another condition is a `group_condition_differs` error.

`nerd create group` makes one new group of samples already imported, without writing a config:

````bash
nerd create group end120 --varies temperature --samples 017-fourU-WT-70c-a-5-p,030-fourU-WT-75c-a-6-p
nerd create group 70_3_late --varies time --from-group 70_3 --samples extra-sample --dry-run
````

`--samples` takes names or `smp_` IDs, comma-separated or repeated; `--from-group LABEL` starts from another group's samples. The label must be new. The import is recorded as a create task labelled `group_LABEL`.

---

## Options

| Option | Commands | Description |
|--------|----------|-------------|
| `SHEET_OR_CONFIG` / `CONFIG` | samples, nmr | The sample sheet (CSV/TSV) or create config (YAML). |
| `LABEL` | group | The new group's label. |
| `--varies` | group | The condition the group varies. |
| `--samples A,B` | group | Its samples (names or `smp_` IDs). |
| `--from-group LABEL` | group | Start from this group's samples. |
| `--label` | samples | `run.label` for a sample sheet (default: the sheet's file stem). Not for a YAML config. |
| `--experiment` | all | Experiment directory; defaults to the experiment that contains the config (or the current directory). |
| `--dry-run` | all | Validate and list what would be imported, without writing. |
| `--json` | all | Write only the JSON summary to stdout. |

`--verbose` and `--log-file` go before the command (`nerd --verbose create samples ...`).

---

## Examples

````bash
# Metadata (buffers, constructs, sequencing runs) from the demo experiment
nerd create samples 01_create_samples/configs/create_meta.yaml

# Probing samples from a sheet
nerd create samples 01_create_samples/configs/create_probing_samples.yaml

# NMR reactions
nerd create nmr 01_create_samples/configs/create_nmr_deg_samples.yaml
````

Once the inputs are imported, you're ready to run `mut_count`, `nmr_kinetic_fit`, `timecourse` and `tempgrad` on the same experiment (see [Run a step with flags](../guides/experiments-and-config.md#run-a-step-with-flags)).
