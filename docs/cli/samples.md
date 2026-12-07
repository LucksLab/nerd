# samples

`nerd samples` builds and checks the sample sheet that `nerd create samples`
imports, without the web UI. It uses the same code as the web UI's create
flow (FASTQ pairing, naming patterns, reaction groups, validation), so a
sheet that passes here passes there.

| Command | What it does |
|---|---|
| `nerd samples infer FASTQ_DIR -o SHEET.csv --pattern P` | Pair the FASTQs, parse each sample name, write the sheet. |
| `nerd samples check SHEET` | Report every problem create would hit. |
| `nerd samples tokens` | List the `[tokens]` a pattern can use. |
| `nerd create samples SHEET.csv` | Import a sheet directly, without a YAML config. |

## infer

```bash
nerd samples infer demo_data/probe_data -o configs/to_import/probing_samples.csv \
  --pattern '[id]_[construct_family]_[construct_name]_[temp]_[replicate]_[tp_num]_[treated]' \
  --pattern '[id]-[construct_family]-[construct_name]-[temp]-[replicate]-[tp_num]-[treated]' \
  --set probe=dms --set rt=MRT --set done_by=EKC \
  --ladder 0,30,60,120,240,480
```

1. Lists the FASTQs in `FASTQ_DIR` and pairs R1 with R2. The sample name is
   the file name up to the Illumina `_S<n>` index, so
   `066-fourU-WT-15c-a-6-p_S66_L001_R1_001.fastq.gz` becomes
   `066-fourU-WT-15c-a-6-p`.
2. Parses each name with the **first** `--pattern` that matches it. Give
   several patterns when a run mixes naming styles.
3. Sets every `--set COLUMN=VALUE` on all rows. Columns take create's header
   aliases (`rt`, `probe_conc`, `r1`, ...).
4. Groups rows into reaction groups (same buffer, replicate, temperature and
   construct) and labels them, e.g. `18_1`. With `--ladder`, the timepoint
   index `[tp_num]` is mapped to `reaction_time` in seconds: `tp1` is the
   first ladder entry, `tp2` the second, and so on. Values may carry units
   (`30s`, `5min`, `1h`).
5. Writes the CSV with the create columns. **`fq_dir` is written relative to
   the CSV**, because that is what it resolves against when create reads it.

It prints matched and unmatched counts per pattern, the names no pattern
matched, any text left over after a pattern, and FASTQs without a mate.
Columns the names do not carry (buffer, probe concentration, ...) stay empty
for you to fill in; `samples check` lists them.

| Option | Meaning |
|---|---|
| `--output`, `-o` | The sheet to write. Existing files are kept unless you pass `--force`. |
| `--pattern`, `-P` | A naming pattern; repeatable, first match wins. |
| `--source` | `local` (default) or `remote_hpc:<alias>` to list a directory on an `ssh_slurm` executor from `.nerd/experiment.toml`. A remote `fq_dir` is written as given. |
| `--set COLUMN=VALUE` | A constant column; repeatable. |
| `--ladder` | Reaction times by timepoint index. |
| `--tokens FILE` | A token vocabulary YAML instead of the built-in tokens and your own (`[tokens.NAME]` in your [user config](setup.md#the-user-config)). |
| `--json` | Only the JSON report on stdout. |

Exit codes: 0 every name matched, 3 some names unmatched or FASTQs unpaired
(the sheet is still written), 1 the directory cannot be read, 2 a usage
error (unknown token, unknown column, bad source, existing output).

### Pattern syntax

A pattern is literal text with `[token]`s in it. A token takes everything up
to the next literal character, so `[buffer]_` matches `0mM-THF`. Literals
must match exactly. Anything after the pattern (the `_S97` index, for
instance) is ignored and reported as trailing text. `[*]` skips a segment.
A token that reads a number may follow another token directly:
`[construct_name][temp]c` reads `WT10c` as `WT` and `10`.

With several `--pattern`s, each name is read by the first one that matches
it. The web UI's New samples page works the same way, shows which pattern
read each name and lists the names none reads; for one of those it can
suggest a pattern, edited from the nearest one.

`nerd samples tokens` lists the vocabulary. The most used:

| Token | Column | Notes |
|---|---|---|
| `[id]` | - | Tube number, parsed but not written. |
| `[construct]` | construct | Or `[construct_family]` + `[construct_name]`, written as `family_name`. |
| `[temp]` | temperature | `18c` gives 18. |
| `[replicate]` | replicate | |
| `[tp_num]` | - | Timepoint **index**; `--ladder` turns it into seconds. |
| `[time_min]` | reaction_time | Minutes in the name, written as seconds. |
| `[treated]` | treated | `p`/`plus` 1, `m`/`minus` 0. |
| `[buffer]`, `[probe]`, `[rt]`, `[doneby]` | buffer, probe, RT, done_by | |

## check

```bash
nerd samples check configs/to_import/probing_samples.csv
nerd samples check sheet.csv --constructs constructs.csv --buffers buffers.csv --runs runs.csv
```

It reads a CSV or TSV the way create reads it (UTF-8 with or without a BOM,
create's header aliases, blank rows skipped, a blank `fq_source` meaning
`local`) and reports **every** problem, not only the first:

- a required column empty on a row (`fq_source` and `sequencing_run_name`
  are optional);
- `temperature`, `reaction_time`, `probe_concentration` or `treated` not
  numeric;
- duplicate `sample_name`;
- `fq_dir` missing, or an R1/R2 file missing in it, with `fq_dir` resolved
  against the sheet;
- a `construct`, `buffer` or `sequencing_run_name` that names nothing in the
  experiment's inputs store, your joined lab's registry, or the
  `--constructs`/`--buffers`/`--runs` sheets. Outside an experiment and without
  those sheets, references are not checked and one warning says so;
- columns create does not know (warning).

Each issue names its file line. Up to 300 are listed; the counts are always
complete. Exit codes: 0 clean, 3 warnings only, 1 errors. `--no-files` skips
the FASTQ checks; `--json` prints the report as JSON.

## create samples SHEET.csv

```bash
nerd create samples configs/to_import/probing_samples.csv            # run.label = probing_samples
nerd create samples configs/to_import/probing_samples.csv --label plate7
```

A CSV or TSV given to `nerd create samples` is run as the config
`{run: {label: <file stem>}, create: {samples: SHEET}}`, read from the
sheet's directory, so experiment discovery and paths inside the sheet work as
for a YAML next to it. The constructs, buffers and sequencing runs it names
must already be in the experiment's inputs store (or, for constructs and
buffers, in your joined lab's registry); the probes `dms` and `etoh` are
built in. Only the experiment owner can import. `--label` overrides the label.
An import always runs on this computer; `nerd create` has no `--detach`.
A FASTQ folder is not a sheet: `nerd create samples FOLDER` exits 2 and
suggests `nerd samples infer`.

## config validate

`nerd config validate` now loads every sheet a create config names
(`samples`, `constructs`, `buffers`, `sequencing_runs`) and fails on the
same row problems `samples check` reports: empty required values,
non-numeric values, duplicates and missing FASTQs. Unknown construct,
buffer or run names do not fail it, because another config (such as
`create_meta.yaml`) may create them first; use `samples check` to see them.
