# Import samples

This page makes an experiment and imports its samples: the FASTQ pairs, the
constructs, buffers and sequencing runs they name, and the reaction groups
they form. It assumes you have done [Set up](setup.md) on this computer, including the
Quest connection test.

Every step from here on can be done in the **web app** (`nerd ui`) or in the
**Terminal**, and each page shows both. Both read and write the same
experiment folder, so you can switch between them at any point.

For what an experiment holds and who may change it, see
[Experiments, stores and settings](../concepts/experiments.md).

## 1. Create the experiment

Make one folder per experiment, outside the nerd source folder. Lucks Lab
members name it after the experiment identifier (`XXX.00.00.000`).

**Web app.** Start `nerd ui`; **New experiment** (on Home, or in the
sidebar) creates it: choose or drop a folder, check the name, and create.

**Terminal.**

```bash
nerd experiment new ~/nerd-work/EKC.07.00.000
cd ~/nerd-work/EKC.07.00.000
```

This creates `.nerd/experiment.toml` (with you as the owner), the inputs
store `.nerd/inputs.sqlite` and an `outputs/` folder. For a folder that
already has files, add `--existing`. Run the Terminal commands on the
following pages from inside the experiment folder, or pass `--experiment PATH`.

When you start `nerd ui` to work in an experiment, keep its Terminal window
open: the server is what talks to Quest.

## 2. Import the samples

Only the experiment owner imports samples. Your FASTQ files stay where they
are; nerd copies them to Quest when it submits a job.

**Web app.** An empty experiment says *No samples imported yet*: click
**New samples…** (or the **＋** next to the experiment's name in the sidebar,
or **New samples** in the menu under your name). The import opens as a window
over the experiment; ✕ or Esc closes it, and the draft is saved as you go.
Its **Lab registry** button shows the lab's constructs, buffers and
sequencing runs beside it. The import has five steps:

1. **Source.** Point it at the FASTQ folder. It lists the files and pairs R1
   with R2.
2. **Extract from names.** Write the filename pattern, for example
   `{id}-{construct_family}-{construct_name}-{temp}-{replicate}-{tp_num}-{treated}`,
   or let it suggest one, and check the preview.
3. **Fill details.** Fill the columns the names do not carry (construct,
   buffer, probe, sequencing run, who did it). Edit or paste the table, or
   label a run of sites at once.
    - A construct, buffer or sequencing run that is in neither the experiment
      nor the lab registry is listed with **＋ Create …**, which opens its
      form with the name filled in; **＋ Construct**, **＋ Buffer** and
      **＋ Sequencing run** open a blank one. A construct takes its sequence
      (lowercase primers, UPPERCASE target) and its numbering: **Number from
      the sequence** labels each base 0 (5' primer), 1 (target) or 2 (3'
      primer/RT) from the case, or **Copy** takes the sites and labels of
      another construct of the same length.
    - **Use an existing construct…** and **Use an existing buffer…** point a
      value at one nerd already knows (the lab's, this experiment's, one new
      in this import, or one from your other recent experiments).
    - **⇪ From files…** adds the entries of `.construct`, `.buffer` and
      `.seqrun` files, such as those `nerd export entries --from-db
      OLD/nerd.sqlite` writes from a 0.2 database ([Entry files](../cli/entries.md)).

    New entries are listed under **New in this import** (✕ removes one) and
    are created with the samples, and added to the lab registry. One already
    registered with other content is refused; one registered identically is
    simply used.
4. **Reaction groups.** **Find time courses** groups the samples into
   reaction groups. When the names carry only time-point numbers (tp1, tp2,
   …), give each group its reaction times: choose a saved time ladder, click
   **or type times** (`30s, 1min, 2min`, or bare seconds), or paste one line
   of times per group under **Paste times for many groups at once**. **New
   ladder** saves a named set of times for the whole lab, and **Fill the
   rest with the first ladder that fits** fills every group still without
   times.
5. **Create.** It checks everything; fix what it lists, then **Import**. The
   import is all or nothing. **Write config files** saves the same import in
   `configs/`, for `nerd create samples` or your records.

**Terminal.** Build a sample sheet from the FASTQ names, check it, and import
it:

```bash
nerd samples infer ~/data/EKC.07.00.000/fastq -o configs/samples.csv \
  --pattern '[id]-[construct_family]-[construct_name]-[temp]-[replicate]-[tp_num]-[treated]' \
  --set probe=dms --ladder 0,30,60,120,240,480
nerd samples check configs/samples.csv
nerd create samples configs/samples.csv --dry-run
nerd create samples configs/samples.csv
```

- `nerd samples infer` pairs the FASTQs, parses each name with the first
  `--pattern` that matches, and writes one row per sample, grouped into
  reaction groups. `--set COLUMN=VALUE` fills a column on every row;
  `--ladder` maps `[tp_num]` to reaction times. `nerd samples tokens` lists
  the pattern tokens.
- Fill in the columns the names do not carry; `nerd samples check` lists
  what is missing or wrong.
- `nerd create samples` checks the sheet against the lab registry and imports
  everything at once, or nothing. `--dry-run` shows what it would import.

A construct or buffer the lab does not have yet goes in an entry file
(`.construct`, `.buffer`, `.seqrun`) imported with `nerd create entries`, or
in a create config beside the sheet; see [Entry files](../cli/entries.md)
and [create](../cli/create.md#configuration-layout).

Either way, the samples go into `.nerd/inputs.sqlite`, and `nerd status`
lists the reaction groups.

## Add a reaction group later

A reaction group is a set of samples that differ in one condition. To group
samples already imported, for example an endpoint series across temperatures:

```bash
nerd create group end120 --varies temperature --samples 017-fourU-WT-70c-a-5-p,030-fourU-WT-75c-a-6-p
nerd create group 70_3_late --varies time --from-group 70_3 --samples extra-sample --dry-run
```

## Share the experiment

Anyone with the experiment folder (a shared Dropbox folder, say) can open it
with `nerd experiment open PATH` or `nerd ui --experiment PATH` and run
analyses into their own results file. Only the owner imports inputs.

Next: [Count mutations](mut-count.md).

**Reference:** [samples](../cli/samples.md) (patterns, options, exit codes),
[create](../cli/create.md) (sheet columns, create configs, registry
resolution), [`create` keys](../reference/create.md).
