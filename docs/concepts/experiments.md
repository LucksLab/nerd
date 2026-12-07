# Experiments, stores and settings

nerd keeps everything about one experiment in one folder: what was measured,
how each analysis was set up, every result, and who made it. This page
explains how that folder is organized, who may change what, and where
settings come from.

## An experiment is a folder

```text
EKC.07.00.000/
├── .nerd/
│   ├── experiment.toml          # name, owner, experiment ID, experiment settings
│   ├── inputs.sqlite            # the inputs store: what was measured
│   └── results/
│       ├── abc123.sqlite        # one results file per person
│       └── def456.sqlite
├── configs/                     # your YAML configs and sample sheets
└── outputs/                     # one run directory per run: report.html, qc.json, tool files
```

The **owner** (whoever ran `nerd experiment new`) is the one person who
imports inputs. Anyone else with the folder, the owner included, runs
analyses, and their results go to their own results file. So an experiment
in a shared Dropbox folder can be analyzed by several people at once: each
SQLite file has exactly one writer.

Inside nerd, only the computer you run commands on writes a store file.
Quest jobs write their output files and logs in a work folder; nerd copies
them back and records the results when it collects the task.

## The inputs store

`.nerd/inputs.sqlite` holds what was measured:

- **Samples**: one probing reaction and its FASTQ pair, with its construct,
  buffer, probe and concentration, temperature, reaction time, treated or
  untreated, replicate, RT protocol and who did it. A sample's FASTQs are
  `local` (on this computer, stored relative to the experiment so a
  labmate's copy works too) or `remote_hpc:<executor>` (already on Quest,
  used in place).
- **Reaction groups**: samples that differ in one condition, the group's
  `varies`. A group that varies `time` is a timecourse; one that varies
  `temperature` is an endpoint series. A sample may be in several groups.
- **Derived samples**: subsampled or filtered copies of a sample's reads,
  made before counting.
- **NMR reactions**: one reaction with its peak-integral trace files.
- **Registry copies**: the constructs (with their per-site numbering),
  buffers, probes, additives and sequencing runs the samples name.

Constructs, buffers, probes, additives and sequencing runs are shared across
experiments through the **lab registry**, in the lab folder. An import
resolves each name against its own new entries, then the experiment's
copies, then the lab registry, then nerd's built-ins (the probes `dms` and
`etoh`), and copies what it uses into the experiment, so the experiment
keeps working without the lab folder. Registry entries are never changed in
place: an entry with the same ID and different content is an error.

## The results files

Each step writes **results** to the results file of the person who ran it.
A result is one step applied to one subject (a sample, a reaction group, an
NMR reaction or a temperature series) and records what it used. See
[Results and versions](results.md).

Every row in either kind of file has a global ID whose prefix says what it
is: `smp_` (sample), `grp_` (reaction group), `nmr_` (NMR reaction), `con_`
(construct), `buf_` (buffer), `prb_` (probe), `res_` (result), `tsk_`
(task), `exp_` (experiment).

## Settings and configs

nerd separates two kinds of choices:

- **Settings** say who you are, where heavy jobs run, and which defaults and
  QC thresholds apply. They are stable across analyses.
- **Configs** (YAML, plus CSV sheets) say what scientific analysis runs:
  which samples, which model, which parameters. Flags on `nerd run` set the
  same keys for one run.

Settings live at three levels:

| Level | File | Holds |
|---|---|---|
| Lab | `<lab folder>/lab.toml`, synced to everyone | the shared Quest executor (allocation, module, ShapeMapper image), step defaults, QC thresholds, and the registry |
| You | `~/.config/nerd/config.toml` | your name and NetID, the lab you joined, your SSH alias and `/scratch` folders, recent experiments |
| Experiment | `.nerd/experiment.toml` | name, owner, ID, output folder, and overrides for this experiment |

The most specific level wins: a command-line flag, then an environment
variable, then the experiment, you, the lab, and nerd's built-in presets.
Your personal executor fields (SSH alias, NetID, `/scratch` folders, and an
allocation of your own) are the exception: yours win over the experiment's,
so they apply in any experiment you open, including a labmate's.

A step's config is merged the same way: the lab's and experiment's
`[defaults.<step>]`, then your config file, then flags. `nerd run STEP
--dry-run` shows each value with its source, and `nerd config where KEY`
explains any setting.

**Reference:** [Settings files and executors](../cli/settings-files.md),
[Running a step](../cli/run.md#how-a-steps-config-is-merged),
[Stores, status and queries](../cli/db-and-query.md).
