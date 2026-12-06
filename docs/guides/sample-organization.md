# Sample Organization & Store Layout

NERD keeps every piece of metadata, analysis setting and fit result in a
experiment's SQLite store files under `.nerd/`:

- `.nerd/inputs.sqlite`, the **inputs store**: constructs, buffers, probes,
  samples, reaction groups and NMR reactions. Only the experiment owner writes
  it, through `nerd create`.
- `.nerd/results/<netid>.sqlite`, one **results file** per person: every
  mut_count, timecourse, nmr_kinetic_fit and tempgrad result they made, and
  their task records. It is created by their first run.

A relational store gives us a few big wins:

- Transactions keep each import and each result consistent, even when several
  CLI tasks run in sequence.
- Foreign keys and global IDs model the lab reality: constructs, buffers,
  reaction groups and results link explicitly.
- The files are portable and safe to sync: each has one writer, so an experiment
  in a shared Dropbox folder can be analyzed by several people at once.

Think of the stores as the canonical record of an experiment. CSVs define
starting metadata, FASTQs supply raw reads, fits generate parameters, and the
store files tie everything together. Read them with `nerd status`,
`nerd query` and `nerd export`, which read every file together (see
[Stores, status and queries](../cli/db-and-query.md)). nerd 0.3 does not read
a 0.2 database (`.nerd/nerd.sqlite`) and has no migration: create a new
experiment and import its inputs again.

---

## Schema at a Glance

Tables are grouped by function:

- **meta** (every file) – `nerd_meta` (the file's role, owner, experiment and schema version) and the column and parameter dictionaries.
- **registry copies** (inputs) – constructs, nucleotides, buffers, additives, probes and people, copied from the lab registry or the built-ins.
- **inputs** (inputs) – sequencing runs, samples, derived samples, reaction groups, NMR reactions and trace files.
- **results** (results files) – the result headers, what each result uses, its QC checks, and the payload of each step.
- **core\_*** (inputs and results files) – task orchestration (`core_tasks`, `core_task_attempts`, ...).

Every row has a global string ID with a prefix that says what it is: `con_`
(construct), `buf_` (buffer), `prb_` (probe), `smp_` (sample), `grp_`
(reaction group), `nmr_` (NMR reaction), `res_` (result), `tsk_` (task),
`ppl_` (person), `exp_` (experiment). `nerd db schema` lists every table and view
with the meaning and units of each column.

---

## Registry copies

| Table | Key Columns | Notes |
|-------|-------------|-------|
| `constructs` | `id`, `disp_name`, `family`, `version`, `sequence` | Construct definitions. |
| `nucleotides` | `construct_id`, `site`, `base` | Per-nucleotide metadata; generated if not provided. |
| `buffers`, `buffer_components` | `id`, `name`, `pH`, components | Buffer recipes referenced by samples and reactions. |
| `additives`, `probes`, `people` | `id`, `name` | Ligands and metals, probes (built-in: `dms`, `etoh`), and the people named in `done_by`. |

Constructs, buffers, probes and additives are shared resources. When you
import samples, `create` resolves each name against the import's own
definitions, the experiment's copies, your lab's registry and the built-ins, in
that order, and copies what it uses into the experiment (see
[create](../cli/create.md#registry-entries-constructs-buffers-probes-additives)).

---

## Sample Creation & Organization

| Table | Purpose |
|-------|---------|
| `sequencing_runs` | One row per instrument run (MiSeq, NovaSeq, etc.). |
| `samples` | One probing reaction and its FASTQ pair: construct, buffer, probe, temperature, probe concentration, reaction time, treated, replicate, RT protocol, done_by. |
| `sample_additives` | The additives in each sample, with concentrations. |
| `derived_samples` | Virtual samples produced by subsampling/filtering operations. |
| `reaction_groups` | Labels that group related samples (e.g., time course replicates), with the condition that `varies` and the fixed conditions. |
| `reaction_group_members` | Which samples are in each group; a sample may be in several. |

Typical flow: `create` inserts sequencing runs and samples, and the
`reaction_group` column of the sample sheet makes the lab-defined grouping
(e.g., `65_1`). A group that varies `time` is a timecourse; one that varies
`temperature` is an endpoint series. Derived samples record how a `mut_count`
task generates filtered FASTQs; parent-child relationships let downstream
tasks trace provenance.

Each sample has an explicit `fq_source`:

- `local` means `fq_dir`, `r1_file`, and `r2_file` are checked on the controller computer and staged when a remote executor needs them. A local `fq_dir` is stored relative to the experiment root (`experiment:../demo_data/probe_data`), so the experiment works from any labmate's copy of the synced folder.
- `remote_hpc:<alias>` means the files already exist on that configured HPC. For example, `remote_hpc:quest` is checked through the `quest` profile and must be analyzed with that same executor; the large FASTQs are used in place rather than uploaded again.
- `sra` is reserved in the schema and helper, but automatic accession pulling is not implemented yet.

Sample sheets without `fq_source` default to `local`.

---

## Results

Every analysis step writes results to the results file of the person who ran
it. A result is the output of one step on one subject:

| Step | Subject | Payload tables |
|-------|---------|---------|
| `mut_count` | a sample (or derived sample) | `mut_count_details`, `mut_count_values` (per-site `fmod`, read depth, outlier) |
| `timecourse` | a reaction group | `timecourse_fits` (one per round and site, `is_best` on each site's chosen round), `timecourse_params` |
| `nmr_kinetic_fit` | an NMR reaction | `nmr_fits`, `nmr_params` (`k_value`, `k_error`, R², ...) |
| `tempgrad` | a temperature series | `tempgrad_fits` (the assembled points, then each fit), `tempgrad_params` (activation energy in kcal/mol, slope, intercept, ΔH, Tm, R²) |

Every result has a header row in `results`: step, subject, owner, version,
settings, status (`completed`, `completed_with_warnings`, `failed_qc`,
`failed`, `pending`, `running`) and the task that made it. `result_uses`
lists what it used: the inputs, the upstream results (for example the
mut_count result of each sample a timecourse fits) and the samples it
excludes (role `excluded`). `result_qc` holds its QC checks.

Results are versioned, never overwritten. Running a step again on the same
subject with other settings or other uses makes a new version; an identical
run is a cache hit. Reads take each subject's most recent usable result,
from anyone.

---

## NMR Experiments

| Table | Purpose |
|-------|---------|
| `nmr_reactions` | Experiment definition (reaction type, substrate, buffer, replicate info). |
| `nmr_reaction_additives` | The additives in each reaction. |
| `nmr_trace_files` | File registry per reaction and role (decay trace, peak trace, DMS trace). |

The workflow:

1. The `nmr_create:` block of a create config registers trace files and reaction metadata.
2. `nmr_kinetic_fit` reads the traces and executes the degradation or adduction plugin selected by `fit_type`.
3. Results land in your results file, one nmr_kinetic_fit result per reaction, with parameters in `nmr_params`.

---

## Navigating the Stores

Start from the `v_*` views rather than the tables: they join the files,
pick each subject's most recent usable result, and name columns with their
units (`kobs_per_s`, `ea_kcal_per_mol`, `tm_c`). A few orientation tips:

- **Start with `nerd status`** to see what ran, and `v_results` for every result with its owner, version and status.
- **Use the views**: `v_samples`, `v_reaction_groups`, `v_mut_count`, `v_timecourse_rates`, `v_nmr_rates`, `v_tempgrad_fits`, `v_tempgrad_points`, `v_result_uses`. Each value view has an `_all` form with every version.
- **Tall parameter tables** (`*_params`) include both numeric and text columns. Filter by `param_name` to extract specific values.
- **Run directories**. Each task writes `qc.json` and `report.html` in `outputs/<label>/<workflow>/<workflow>_<time>__cfg-<hash>/`; `core_artifacts` records their paths.

You can also open a store file in a SQLite viewer (DB Browser for SQLite,
Datasette, TablePlus), read-only: nerd keeps one writer per file.

With this structure your analyses are reproducible: rerunning a task makes a
new version instead of overwriting, and every parameter ties back to the
results, samples and constructs that produced it. Use the CLI to orchestrate;
use the stores to audit, explore, and share.
