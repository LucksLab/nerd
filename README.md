# NERD: Extensible Toolkit for Organization and Kinetic Analysis of Chemical Probing Data

NERD (**N**ucleic acid **E**nergetics from **R**eactivity **D**ata) is a reproducible, extensible analysis pipeline for transforming high-dimensional chemical probing datasets, such as kinetic time-courses and temperature-gradient experiments, into quantitative models with underlying RNA energetics. Designed to integrate every stage of analysis, from raw sequencing (FASTQ) or independent kinetic rate measurements to complex multi-parameter fits, NERD provides a unified framework for data curation, model fitting, and visualization.

Check out <https://luckslab.github.io/nerd/> for detailed CLI documentation and high-level description of key components.

---

## Why NERD?

- **Integrated data backbone** – every construct, buffer, condition, and fit is tracked in the experiment's SQLite stores: an inputs store the experiment owner imports into, and one results file per person, so labmates can analyze the same experiment side by side.
- **Pluggable fit engines** – swap between Python, R, or bespoke models without changing orchestration.
- **Scientist-friendly inputs** – CSV importers mirror bench sheets, while YAML configs capture analysis choices (outliers, filters, engine options) so decisions stay versioned and reproducible.

---

## How to install

One line, on a Mac or Linux computer. It needs no Python, git or virtual
environment: it installs [uv](https://docs.astral.sh/uv/) if missing, then nerd
with its own Python, and puts `nerd` in `~/.local/bin`.

```bash
curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
nerd --version
```

`nerd upgrade` installs the newest release (`nerd upgrade --check` only looks;
`--to v0.3.0` installs another). The web app (`nerd ui`) is part of every
install.

To work on nerd itself, use a checkout instead:

```bash
git clone https://github.com/LucksLab/nerd.git
cd nerd
uv venv && source .venv/bin/activate   # or python -m venv .venv
uv pip install -e ".[dev]"             # or pip install -e ".[dev]"
```

NERD ships with a lightweight dependency set (Typer, SQLite, NumPy, Pandas, lmfit). For heavy fits you can point the CLI at SLURM or SSH targets, but the default runs locally.

---

## Core Nerd CLI Functions

1. **Sample creation & organization** – `nerd create samples` imports constructs, buffers, reaction conditions and FASTQ paths (from a create config or a sample sheet), and `nerd create nmr` NMR reactions (an `nmr_create:` block), into the experiment's inputs store; `nerd create group` makes a reaction group of imported samples. Declare `derived_samples` in the same config to spin up subsampled or filtered sequencing inputs on the fly.
2. **NMR kinetic analysis** – `nerd run nmr_kinetic_fit` fits the NMR reactions `create` imported; select degradation or adduction fitting with `fit_type` in the config.
3. **Mutational counting pipeline** – `nerd run mut_count` stages the FASTQs, dispatches the selected counter (ShapeMapper supported today), and records one result per sample (counts plus QC metadata) in your results file, including any derived samples.
4. **Probe time-course fitting** – `nerd run timecourse` executes free, global, and constrained kinetic rounds; each reaction group gets one result linked to the mut_count results it used.
5. **Temperature-gradient analysis** – `nerd run tempgrad` consumes NMR or timecourse results to fit Arrhenius or two-state melt models across temperatures, one result per series.

Every command follows the same pattern:

```bash
nerd run <step> path/to/config.yaml
```

Once per computer, run the setup questions in a terminal:

```bash
nerd setup
```

It asks for your name and NetID, your lab's shared folder (a lab maintainer
creates it once with `nerd lab init PATH --name NAME`) and whether you run jobs
on Quest. For Quest it finds or adds your SSH alias, tests the connection, and
sets up your allocation, Singularity module and `/scratch` folders. It never
asks for or stores a password, and it changes `~/.ssh/config` or the shared
`lab.toml` only after you say yes. It ends with a short check and the next
command. Without a terminal (a script, or `--no-input`), give the answers as
flags:

```bash
nerd setup --name "Ada Lovelace" --netid abc123 --lab "$HOME/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"
nerd executor add quest --preset quest --netid abc123 --ssh-host quest --no-input
```

[Setting up for Quest](docs/guides/quest-setup.md) walks through setup on a
Mac, and [Starting a new experiment](docs/guides/quest-new-experiment.md)
through the first run on Quest, in the web app or the Terminal.

A lab is optional. nerd ships built-in registry entries for the probes `dms`
and `etoh` (the untreated control), so a new user can import samples before
joining a lab. The built-ins are used when no lab is joined and when the joined
lab lacks them; `nerd lab init` writes them into a new lab's registry.

Then create an experiment, named with its Lucks Lab experiment identifier:

```bash
nerd experiment new EKC.07.00.000   # the same command as `nerd init`
cd EKC.07.00.000
nerd config init create --output configs/create.yaml
nerd config validate configs/create.yaml
```

The directory name supplies the experiment name by default; use `--name` to
override it. Any non-empty name is accepted, while Lucks Lab members are
encouraged to follow the `XXX.00.00.000` convention. The experiment records you
as its owner and gets a global ID; `nerd experiment list` shows your recent
experiments. NERD discovers `.nerd/experiment.toml` from nested directories, so
`run` and `task` commands find the experiment without flags.

An experiment keeps its records in two kinds of SQLite file under `.nerd/`:

- `.nerd/inputs.sqlite`: constructs, buffers, samples, reaction groups and NMR
  reactions. Only the experiment owner writes it, with `nerd create`.
- `.nerd/results/<netid>.sqlite`: one per person, created on their first run.
  Every mut_count, timecourse, nmr_kinetic_fit and tempgrad result you make,
  and your task records, go in your own file.

Every read command (`status`, `query`, `export`, `db`) reads all of them
together. nerd 0.3 does not read 0.2 databases (`.nerd/nerd.sqlite`) and has
no migration: create a new experiment and re-import its samples.

Settings come from three levels: the lab's `lab.toml` (shared executor
settings such as the Quest allocation, analysis defaults, QC thresholds), your
user config (NetID, SSH alias, your own `/scratch` folders) and the experiment.
`nerd config where KEY` and `nerd executor show NAME` show each value and which
level it came from; `nerd executor test NAME` checks an executor, and
`nerd defaults show|set|edit` manage step defaults in the experiment or the lab.
See [setup](docs/cli/setup.md) and [lab](docs/cli/lab.md).

Long-running commands can instead be submitted to a durable executor and
reconciled by later CLI invocations:

```bash
nerd run mut_count path/to/config.yaml --detach --profile quest
nerd task show tsk_0193...
nerd task logs tsk_0193...
nerd task wait tsk_0193... --collect
```

Task IDs are strings that start with `tsk_`; `nerd task list` shows yours.

All scientific runs and task lifecycle views can emit a stable machine-readable
summary. JSON is the only standard-output content in this mode, so it can be
piped directly to other tools:

```bash
nerd run mut_count path/to/config.yaml --json > summary.json
nerd task show tsk_0193... --json
nerd task list --json
```

The human completion summary includes status, evidence-backed counts and
metrics, elapsed time, artifacts, logs, and next actions. See the
[output and JSON contract](docs/cli/output-contract.md) for the 2.0 schema and
nullable-field guarantees.

`run --detach` returns after the local process or Slurm job has been accepted. Slurm
jobs are not tied to the controller or SSH session. See the
[task scheduling guide](docs/guides/task-scheduling.md) for executor profiles,
state semantics, cancellation, and retries. Without `--detach`, `nerd run`
remains synchronous.

Each config shares a small `run` header for bookkeeping:

```yaml
run:
  label: baseline-import
```

Experiment-level output and executor defaults belong in `.nerd/experiment.toml`.
Add a workflow block (e.g., `create`, `mut_count`, `timecourse`) to declare
inputs and engine options, and NERD handles staging, logging, and recording the
results.

**One path rule:** a relative path resolves against the directory of the file
it is written in. A path in a YAML config is relative to that config; a path
inside a CSV sheet (`fq_dir`, `nt_info`) is relative to that sheet. The working
directory never matters. The inputs store keeps paths inside the experiment
relative to the experiment root, so every labmate's copy of the experiment resolves
them.
`nerd config show CONFIG --resolved` lists every path as nerd resolved it.

`nerd run` uses the experiment that contains the config (or, failing that, the
experiment around the working directory). Outside an experiment it refuses to run
unless you pass `--experiment PATH`; `nerd config validate` and `nerd config show`
work anywhere.

---

## Quick Start Workflow

The repository ships a small demo experiment in `demo_folder/`. Copy it and run
every command from inside the copy; each path below is relative to it.

1. **Copy the demo experiment**

   ```bash
   nerd demo nerd-demo
   cd nerd-demo
   ```

   `nerd demo` copies `demo_folder/` from your nerd checkout (it needs the
   editable install above) and makes the copy a NERD experiment you own: its
   inputs go in `.nerd/inputs.sqlite`, your results in
   `.nerd/results/<netid>.sqlite`, and run outputs in `outputs/`. No lab is
   needed: the demo uses the built-in `dms` and `etoh` probes.

2. **Register samples and metadata**

   Sequence-probing and NMR inputs are declared via YAML configs. Each import goes into the inputs store and creates a reproducible record of constructs, buffers, and raw inputs. Add `--dry-run` to any command to see what it would do without writing anything.

   ```bash
   # constructs, buffers and sequencing runs, then the probing samples
   nerd create samples 01_create_samples/configs/create_meta.yaml
   nerd create samples 01_create_samples/configs/create_probing_samples.yaml

   # NMR reactions and their traces (degradation & adduction)
   nerd create nmr 01_create_samples/configs/create_nmr_deg_samples.yaml
   nerd create nmr 01_create_samples/configs/create_nmr_add_samples.yaml
   ```

   The NMR configs hold an `nmr_create:` block. The old `nerd run create`
   exits 2 and names `nerd create samples`.

3. **Fit independent kinetic measurements (NMR)**

   Estimate degradation and adduction rate constants, then perform Arrhenius fits across temperatures:

   ```bash
   nerd run nmr_kinetic_fit 02_nmr_kinetics/fit_deg.yaml
   nerd run nmr_kinetic_fit 02_nmr_kinetics/fit_add.yaml

   # temperature dependence
   nerd run tempgrad 03_nmr_arrhenius/tempgrad_deg.yaml
   nerd run tempgrad 03_nmr_arrhenius/tempgrad_atp_c8.yaml
   ```

4. **Count mutations from sequencing data**

   ```bash
   nerd run mut_count 04_run_mutcounts/mutcount_1.yaml
   ```

   This runs the `shapemapper` on your PATH for the 70, 75 and 80 °C reaction
   groups. To use the pinned ShapeMapper container instead, delete the `bin`
   and `execution` lines in the config. `mutcount_1_slurm.yaml` is a template
   for running on a Slurm cluster.

5. **Fit chemical‑probe time‑courses**

   ```bash
   nerd run timecourse 05_probe_tc_kinetics/config.yaml
   ```

   Executes free, global, and constrained fits, one result per reaction group.
   `config_profiled.yaml` swaps in the profiled global round for large reaction groups.

   A step also runs from flags, with or without a config; `--dry-run` shows
   each value and where it came from (a default, the file or a flag):

   ```bash
   nerd run mut_count --missing --dry-run
   nerd run timecourse --groups 70_3 --set "rounds=[round1_free]" --set min_points=3
   ```

6. **Fit temperature gradients for probe data**

   ```bash
   nerd run tempgrad 06_probe_tempgrad_fit/config.yaml
   ```

   Makes one series per site from the timecourse fits at 60 °C and above, and
   performs a weighted Arrhenius analysis per nucleotide.

7. **Look at the results**

   ```bash
   nerd status                      # reaction groups by step, and NMR reactions
   nerd results list --step timecourse --group 70_3 --all-versions
   nerd results pick RESULT_ID      # mark the version you trust
   nerd export timecourse --all -o timecourse.csv
   nerd query "SELECT rg_label, site, kobs_per_s FROM v_timecourse_rates WHERE site = 5"
   ```

Each run writes `qc.json` and `report.html` into its run directory,
`outputs/<label>/<workflow>/<workflow>_<time>__cfg-<hash>/`, and a log in
`outputs/run_logs/`. `nerd db info`, `nerd db schema`, `nerd db summary` and
`nerd db check` describe the store files; see
[docs/cli/db-and-query.md](docs/cli/db-and-query.md) for the `v_*` views.

`scripts/run_demo.sh` runs these steps on a fresh copy, as CI does. It puts
a ShapeMapper stub on PATH that writes fixture profiles, so steps 4 to 6 run on
stub data there.

---

## Configuration Tips

- **Experiment vs analysis config**: `.nerd/experiment.toml` says where and how the
  NERD experiment operates. YAML and referenced CSV/TSV sheets say what scientific
  analysis runs. See the [experiment and config guide](docs/guides/experiments-and-config.md).

- **CSV vs YAML**: The `create` task automatically treats strings like `samples: to_import/probing_samples.csv` as sheets (relative to the config). It resolves constructs, buffers, and sequencing runs by name, and validates every reference before inserting reactions. Paths inside the sheet are relative to the sheet.
- **Trace metadata**: When registering NMR traces, you can tag species directly. Trace paths are relative to the config file (`search_roots` is no longer supported):

  ```yaml
  trace_files:
    peak_trace:
      path: ../../demo_data/nmr_ntp_adduction_data/ATP_peak_percentages/20_1_peak8.csv
      species: ATP_C8
    dms_trace:
      path: ../../demo_data/nmr_ntp_adduction_data/ATP_peak_percentages/20_1_peakDMS.csv
      species: ATP_DMS
  ```

- **Choosing series**: `tempgrad` makes one series per set of conditions. Its `filters` (`construct`, `buffer`, `probe`, `sites`, `temperature_min`, ...) choose which upstream results become series; naming `reaction_groups` or `nmr_reactions` instead fits exactly those.

---

## Getting Help & Contributing

- **Examples**: `demo_folder/` contains ready-to-run configs for NMR degradation, adduction, probe timecourse, and temperature-gradient fits.
- **Issues & enhancements**: File GitHub issues or PRs; the maintainers welcome field-specific engines (R, Bayesian) via the plugin registry.
- **Extending workflows**: workflows are declared once in `nerd/specs/workflows.py`; their tasks live in `nerd/tasks/` and their pure fitting steps in `nerd/steps/`.

## License & Copyright

NERD is released under the [Creative Commons Attribution–NonCommercial–ShareAlike 4.0 International License](LICENSE.md).  
© Lucks Lab, 2025. For attribution details and allowed uses, see `LICENSE.md`.
