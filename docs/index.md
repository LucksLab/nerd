# NERD

NERD (**N**ucleic acid **E**nergetics from **R**eactivity **D**ata) is a unified toolkit for extracting nucleotide-level thermodynamic and kinetic information from chemical probing experiments. It streamlines sample registration, mutation-count processing, and kinetic/melt-fit analysis, providing an organized path from raw sequencing data to time-course and temperature-gradient energetics.

## Quick Start

**1. Install** (on a Mac or Linux computer; no Python, git or virtual
environment needed):

```bash
curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
nerd --version
```

**2. Set up, once per computer.** `nerd setup` asks who you are, finds the
lab's shared folder in your Dropbox and connects you to Quest:
[Setting up nerd on a Mac for Quest](guides/quest-setup.md).

**3. Start an experiment.** Import samples, count mutations on Quest and fit
the timecourses, in the web app (`nerd ui`) or the Terminal:
[Starting a new experiment](guides/quest-new-experiment.md).

Working on Quest itself, with no Mac in the loop? Follow
[Running nerd while logged into Quest](guides/quest-local-user.md) instead.
To try every step on example data first, see the
[demo walkthrough](https://github.com/LucksLab/nerd#try-the-demo) in the README.

## Key Features

- SQLite stores linking constructs, buffers, reactions, fits, and artifacts: one inputs store per experiment (the owner's imports) and one results file per person
- CLI-based execution with consistent logging, caching, and reproducibility guarantees
- Pluggable fitting engines for probe timecourses, Arrhenius, and two-state melt models
- Rich filtering (construct, buffer, probe, sites, temperatures) and outlier management in configs
- Automated metadata ingestion from CSVs and lab notebooks
- Portable outputs (qc.json, report.html, logs, CSV exports, `v_*` SQL views) for downstream visualization
- Local and remote execution modes (local CPU, SLURM, SSH)
- Tutorial notebooks and guides for sample organization, NMR kinetics, probe analyses, and tempgrad fits

## Documentation Map

- **Getting Started**: [Setup on a Mac](guides/quest-setup.md), then [a new experiment](guides/quest-new-experiment.md); or [running on a Quest login node](guides/quest-local-user.md)
- **Sample sheets and create configs**: [Sample organization](guides/sample-organization.md)
- **Experiments & configuration**: [Settings levels, experiments, discovery, and config resolution](guides/experiments-and-config.md)
- **Setup and the lab**: [`nerd setup`, experiments, `config where`](cli/setup.md) and [`nerd lab`](cli/lab.md)
- **Guides**:
  - [Probe timecourse workflow](guides/probe-timecourse.md)
  - [NMR kinetics workflow](guides/nmr-kinetics.md)
  - [Temperature-gradient fitting](guides/tempgrad-fit.md)
- **CLI Reference**: `nerd create …`, `nerd run …`, `nerd results …`
  - [Output and JSON contract](cli/output-contract.md)
  - [create (`nerd create samples|nmr|group`)](cli/create.md)
  - [Entry files (`.construct`, `.buffer`, `.seqrun`)](cli/entries.md)
  - [Run a step with flags](guides/experiments-and-config.md#run-a-step-with-flags)
  - [mut_count](cli/mut_count.md)
  - [NMR reactions (nmr_create)](cli/nmr_create.md)
  - [nmr_kinetic_fit](cli/nmr_kinetic_fit.md)
  - [timecourse](cli/timecourse.md)
  - [tempgrad](cli/tempgrad.md)
  - [export](cli/export.md)
  - [Stores, status and queries (`nerd status`, `nerd results`, `nerd db`, `nerd query`)](cli/db-and-query.md)
- **Configuration & Workflow Guide**: See guides above plus example YAML in `demo_folder/`
- **Architecture Overview**: [Experiments and their store files](guides/experiments-and-config.md)
- **Examples**: Explore the `demo_folder/` configs (`nerd demo DIR` copies them into an experiment)

## How It Works
>
> _[Pipeline diagram here: sample CSVs & raw data → NERD CLI tasks → inputs store and results files → fit engines → JSON/plots]_

1. Register constructs, buffers, samples, reaction groups, and NMR reactions with `nerd create samples` and `nerd create nmr`.
2. Quantify sequencing or NMR data (`nerd run mut_count`, `nerd run nmr_kinetic_fit`).
3. Execute timecourse fits (`nerd run timecourse`) to derive kinetic parameters per nucleotide.
4. Run `nerd run tempgrad` to combine kinetics across temperatures with Arrhenius or two-state models.
5. Read the results with `nerd status`, `nerd results`, `nerd export` and `nerd query`, or your own data science stack.

## Example Output (Optional)

```
outputs/06_probe_tempgrad_fit/tempgrad/tempgrad_20261205_181305_445012__cfg-1a2b3c4/report.html
```

## Citation
>
> _Please cite the NERD pipeline as: [placeholder—add citation here]._

## Links

- [GitHub Repository](https://github.com/luckslab/nerd)
- [Issue Tracker](https://github.com/luckslab/nerd/issues)
- [License](https://github.com/luckslab/nerd/blob/main/LICENSE)
