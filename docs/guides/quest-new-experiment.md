# Starting a new experiment

This guide takes one chemical probing experiment from FASTQ files to accepted
timecourse fits: mutation counts on Quest, then the fits on your Mac. It
assumes you have done [Setting up nerd on a Mac for Quest](quest-setup.md)
once on this computer.

The first two steps happen in the Terminal. From step 3 on, every step can be
done in the **web app** (`nerd ui`) or in the **Terminal**, and each step below
shows both. Pick one or switch between them as you go: both read and write
the same experiment folder, so a sample imported in the web app is there for
`nerd run`, and a result made with `nerd run` shows up in the web app.

| Step | Web app | Terminal |
| --- | --- | --- |
| 1. Create the experiment | New experiment | `nerd experiment new PATH` |
| 2. Get Quest ready | (Terminal only) | `nerd executor test quest` (`nerd image prepare …` only outside the Lucks Lab) |
| **Split:** open the web app | `nerd ui` | keep going in the Terminal |
| 3. Import samples | Import: Source › Names › Details › Groups › Create | `nerd samples infer` · `check` · `nerd create samples` |
| 4. Count mutations on Quest | Mutation count › Not run › Run mutation count… › Quest | `nerd run mut_count --missing --detach` |
| 5. Follow the job, collect results | Tasks panel (collected for you) | `nerd task show` · `logs` · `collect` |
| 6. Review the counts | Mutation count page: QC, Accept, Drop from fits | `nerd status` · `nerd results list` · `pick` |
| 7. Fit the timecourses | Group fit › Run group fit… › This computer | `nerd run timecourse --missing` |
| 8. Review the fits | Check › Drop › Re-fit › Accept | `nerd results show` · `--exclude` · `pick` |

## 1. Create the experiment

Make one folder per experiment, outside the nerd source folder. Lucks Lab
members name it after the experiment identifier:

```bash
nerd experiment new ~/nerd-work/EKC.07.00.000
cd ~/nerd-work/EKC.07.00.000
```

This creates `.nerd/experiment.toml` (with you as the owner), the inputs store
`.nerd/inputs.sqlite` and an `outputs/` folder, and lists the experiment
first in your recent experiments. For a folder that already has files, add
`--existing`.

In the web app, **New experiment** (on Home, or in the sidebar) creates it:
choose or drop a folder, check the name, and create. It runs the same
`nerd experiment new`.

## 2. Get Quest ready

These are Terminal steps. Run them from inside the experiment folder.

### The ShapeMapper image

ShapeMapper runs from a prebuilt package (a container image). **In the Lucks
Lab there is nothing to prepare:** the lab's `lab.toml` points every Quest run
at the lab's shared copy,

```toml
[executors.quest]
container_sif = "/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif"
```

which everyone in the `b1044` allocation can read. It is the official
ShapeMapper2 v2.3 release, so its results match the lab's native install. You
need no GitHub access and no download. The check below shows it on its
`image` line, and each run records the file and its checksum.

#### Without the shared image

Outside the Lucks Lab, or in a lab whose `lab.toml` sets no `container_sif`,
nerd downloads the image once to your container folder on Quest and reuses it
in every later experiment. This image builds ShapeMapper from source with
newer Bowtie2 and BBMerge than the official release, and its read depths and
mutation counts differ slightly from the release's; don't mix its results
with results from the release in one analysis.

The image is still private. Ask the nerd maintainer to give your GitHub
account read access, then create a GitHub personal access token with only the
`read:packages` permission and log in on Quest:

```bash
ssh quest
module load singularityce/4.3.1-gcc-8.5.0   # the module you chose in setup
singularity registry login --username <github-username> docker://ghcr.io
exit
```

Paste the token only when Singularity asks for it. Never put the token in a
nerd file, a script or GitHub.

`nerd image prepare` reads a mut_count configuration. A minimal one is
enough; save it as `configs/image.yaml`:

```yaml
run:
  label: image
mut_count:
  plugin: shapemapper
  reaction_groups: ["any"]
  tool:
    execution: container
```

Then:

```bash
nerd image prepare shapemapper configs/image.yaml --profile quest
```

nerd downloads the exact tested image, checks it, and runs
`shapemapper --version`. A second run reuses the copy.

### Check Quest

```bash
nerd executor test quest
```

checks the SSH connection, the Slurm commands, your scratch folders,
Singularity and the ShapeMapper image, one line each. In the Lucks Lab the
image line names the shared copy:

```text
containers:
  OK    runtime: singularity-ce version 4.3.1
  OK    image: /projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif is readable
```

It exits 0 when everything is OK, 3 with warnings, and 1 when a check fails;
each warning or failure has a hint. It creates nothing on Quest. If it cannot
connect, run `ssh quest` once in another window to log in (see
[Troubleshooting](quest-setup.md#troubleshooting) in the setup guide).

If you will use the Terminal, also make Quest this experiment's default
executor, so `nerd run … --detach` sends jobs there:

```bash
nerd executor add quest --default
```

When the lab defines `quest`, this only records the experiment's default (it
asks whether to go through your Quest settings again; answer no). Without a
lab it asks the Quest questions, and the shared part (preset, allocation,
module) goes into `.nerd/experiment.toml`. The web app does not need this: its
run dialog asks where each run goes.

## Choose how to work from here

**Web app.** From the experiment folder, start it:

```bash
nerd ui
```

It opens `http://127.0.0.1:8424/` on this experiment. Keep that Terminal
window open while you work: the server is what talks to Quest, and closing it
(Ctrl-C) stops the web app. Everything from step 3 on is in the web app.
The **›_** button (top right) copies the command that does what the page you
are on does, and the run dialog shows its `nerd run` command, so you can
always switch to the Terminal.

**Terminal.** Keep going with the **Terminal** part of each step. Run the
commands from inside the experiment folder, or pass `--experiment PATH`.

## 3. Import your samples

The experiment owner imports the samples once. Labmates who open the
experiment can run analyses but not change its inputs. Your FASTQ files stay
on the Mac; nerd copies them to Quest when it submits a job.

**Web app.** Click the **＋** next to the experiment's name in the sidebar
(Add samples). The import has five steps:

1. **Source.** Point it at the FASTQ folder. It lists the files and pairs R1
   with R2.
2. **Extract from names.** Write the filename pattern, for example
   `{id}-{construct_family}-{construct_name}-{temp}-{replicate}-{tp_num}-{treated}`,
   or let it suggest one, and check the preview.
3. **Fill details.** Fill the columns the names do not carry (construct,
   buffer, probe, sequencing run, who did it). A construct, buffer or
   sequencing run the sheet names that is in neither the experiment nor the
   lab registry is listed with **＋ Create …**, which opens its form with
   the name filled in; **＋ Construct**, **＋ Buffer** and **＋ Sequencing
   run** open a blank one. A construct takes its sequence (lowercase primers,
   UPPERCASE target) and its numbering: **Number from the sequence** labels
   each base 0 (5' primer), 1 (target) or 2 (3' primer/RT) from the case, or
   **Copy** takes the sites and labels of another construct of the same
   length. Edit or paste the table, or label a run of sites at once. New
   entries are listed under **New in this import** (✕ removes one) and are
   created with the samples when you import. They also go into the lab
   registry then, so other experiments can use them: a sequencing run in the
   lab needs no form in the next experiment whose samples name it. Each one
   is checked against the lab registry when you add it: a construct's ID
   comes from its sequence, a buffer's from its name and a sequencing run's
   from its run name, so one already registered with other content (another
   name, pH, composition, site numbering, date, sequencer or run manager) is
   refused, and one registered identically is simply used. The Create step
   checks again, in case the lab changed meanwhile.

   A name need not mean the same construct or buffer in every run. For a
   construct or buffer value the lab does not know (or one you want to point
   elsewhere), **Use an existing construct…** and **Use an existing
   buffer…** list every one nerd knows: the lab's, this experiment's, those
   new in this import, and those in your other recent experiments. Pick one
   and the samples naming that value name it instead; one from another
   experiment is copied into this import (a construct with its numbering). **⇪ From files…** adds the entries of `.construct`, `.buffer`
   and `.seqrun` files, such as those `nerd export entries --from-db
   OLD/nerd.sqlite` writes from a 0.2 database ([Entry files](../cli/entries.md)).
4. **Reaction groups.** **Find time courses** groups the samples into
   reaction groups. When the names carry only time-point numbers (tp1, tp2,
   …), give each group its reaction times, in order: choose a saved time
   ladder, click **or type times** (`30s, 1min, 2min`, or bare seconds), or
   paste one line of times per group under **Paste times for many groups at
   once**. **New ladder** saves a named set of times for the whole lab (for
   you alone without a lab), and **Fill the rest with the first ladder that
   fits** gives every group still without times the first saved ladder long
   enough for it.
5. **Create.** It checks everything; fix what it lists, then **Import**. The
   import is all or nothing. **Write config files** saves the same import as
   files in `configs/`, for `nerd create samples` or your records.

The draft is saved as you go, so you can close the page and come back.

**Terminal.** Build a sample sheet from the FASTQ names, check it, and import
it:

```bash
nerd samples infer ~/data/EKC.07.00.000/fastq -o configs/samples.csv \
  --pattern '[id]-[construct_family]-[construct_name]-[temp]-[replicate]-[tp_num]-[treated]'
nerd samples check configs/samples.csv
nerd create samples configs/samples.csv --dry-run
nerd create samples configs/samples.csv
```

`nerd samples infer` reads the FASTQ names and writes one row per sample,
grouped into reaction groups; fill in the columns the names do not carry
(`nerd samples check` lists them; `nerd samples tokens` lists the pattern
tokens; see [samples](../cli/samples.md)). `nerd create samples` checks the
sheet against the lab registry and imports everything at once, or nothing if
anything is wrong; `--dry-run` shows what it would import. See the
[sample organization guide](sample-organization.md) and
[create](../cli/create.md).

Either way, the samples go into `.nerd/inputs.sqlite`.

## 4. Count mutations on Quest

**Web app.** Open **Mutation count** (the first tab along the top). Click the
**Not run** filter, tick the samples (the box in a group's header row ticks
the whole group), and click **Run mutation count…** in the bar at the bottom.
In the run dialog:

- **Where:** choose **Quest**. The dialog checks the connection first; **Run
  on Quest** stays disabled until the check passes.
- **Settings:** the ShapeMapper options, each with where its value comes
  from. A change here applies to this run only.
- The dialog shows what it will make (one result per sample) and the
  equivalent `nerd run` command. Anything that would stop the run (a bad
  value, nothing to count) is shown there before you submit.

Click **Run on Quest**.

**Terminal.** Look at what would run, then submit it:

```bash
nerd run mut_count --missing --dry-run
nerd run mut_count --missing --detach
```

`--missing` selects every sample that has no mut_count result yet; `--detach`
submits the work to the experiment's default executor (Quest) and returns
without waiting. nerd copies the inputs to Quest, submits the Slurm job and
prints the task ID (starting with `tsk_`) and Quest's Slurm job ID. You may
close the Terminal; the job keeps running on Quest.

### ShapeMapper's settings

The options come from the step defaults in the lab and the experiment.

**Web app.** Your name (lower left) › **Settings** lists each default with
where it comes from. Changing a value there saves it, as
`nerd defaults set` would.

**Terminal.**

```bash
nerd defaults show mut_count
nerd defaults set mut_count params.dms_mode=true params.n_proc=8
nerd defaults edit mut_count        # the same, as a form
```

Each key is checked; a typo gets a did-you-mean. `params.n_proc` should match
the CPUs per job from setup. Leave `tool.bin` and `tool.execution` unset:
then Quest runs the ShapeMapper image (the lab's shared copy, or the one you
prepared).

## 5. Follow the job and collect the results

When the job ends, nerd copies the outputs from Quest, checks that the
expected ShapeMapper files are there, and records one mut_count result per
sample in your results file, `.nerd/results/abc123.sqlite`. The task becomes
`completed` only after these checks pass.

**Web app.** The **Tasks** panel on the right shows the job's state (queued,
running, collecting, done); click a task to see its log. The web app collects
the results for you when the job ends, and the samples turn from "not run" to
their QC status. Collection needs the `nerd ui` server running. If you stop it
before the job ends, the task stays submitted; collect it later with
`nerd task wait <task-id> --collect` (or `nerd task collect <task-id>` once
Quest has finished).

**Terminal.**

```bash
nerd task list
nerd task show <task-id>
nerd task logs <task-id> --tail 200
```

Common states:

- `submitted` or `queued`: Quest is waiting to start the job;
- `running`: ShapeMapper is running;
- `awaiting_collection`: Quest finished and the results are ready to collect;
- `failed`: the job stopped with an error.

When the state is `awaiting_collection`:

```bash
nerd task collect <task-id>
```

(`nerd task wait <task-id> --collect` waits and collects in one command.) If
an expected result is missing, the attempt becomes `validation_failed`.

To stop or repeat a job, use `nerd task cancel <task-id>` and
`nerd task retry <task-id>`. `retry` works on failed, cancelled and
validation-failed tasks; nerd keeps the earlier attempt and its logs. In the
web app, run the samples again from the Mutation count page.

## 6. Review the counts

**Web app.** The Mutation count page lists each sample with its QC status;
open one to see read depth, the reactivity profile and its QC checks. A
sample that looks wrong (a failed sequencing run, low depth) can be left out
of every fit with **Drop from fits…**; **Undo** brings it back. Drops show on
the group pages as needing a re-fit.

**Terminal.**

```bash
nerd status                          # the QC matrix: reaction groups by step
nerd results list --step mut_count
nerd results show <result-id>
```

Each run directory under `outputs/` holds the ShapeMapper files,
`command.log` (messages from the remote job), `qc.json` and `report.html`
(QC checks and read-depth plots) and `.nerd-container-provenance.json` (the
exact image and Singularity version). To leave a sample out of the fits from
the Terminal, name it with `--exclude` in step 7.

## 7. Fit the timecourses

The timecourse fits are quick and run on your Mac.

**Web app.** Open **Group fit**, click **Not run**, tick the groups and
click **Run group fit…**. In the run dialog choose **This computer**, and
change any fit setting for this run. Click **Run**. A group's page shows the
result as soon as it is done.

**Terminal.**

```bash
nerd run timecourse --missing --dry-run
nerd run timecourse --missing
```

`--missing` fits every reaction group that has no timecourse result yet;
`--groups 70_3,75_3` names groups instead. `nerd defaults show timecourse`
lists the fit options; `--set KEY=VALUE` changes one for a single run, and
`--dry-run` shows where each value came from.

Each reaction group gets one timecourse result, linked to the mut_count
results it used.

## 8. Review and accept the fits

**Web app.** Each group page walks through **Check › Drop › Re-fit ›
Accept**:

- **Check:** the QC line, the k<sub>deg</sub> checks and any suggested
  outliers; the residual grid shows every site at every time point.
- **Drop:** click a time point in the residual grid to drop it at every
  site, or a cell to drop one point.
- **Re-fit:** **Re-fit without them** makes a new version; "What changed"
  compares it with the one before.
- **Accept:** **Accept** marks the version you trust. Accepted results are
  the ones the Interpret view and series fits use. **Next to review** moves
  to the next group.

**History** (top right) lists every accept, drop and re-fit.

**Terminal.**

```bash
nerd results list --step timecourse
nerd results show <result-id>
nerd run timecourse --groups 70_3 --exclude SAMPLE_NAME   # fit again without a sample
nerd results pick <result-id>                             # the version you trust
```

`nerd results reject` and `nerd results unpick` undo a choice. A pick in the
Terminal is an Accept in the web app, and the reverse.

## What next

- **Temperature series:** fit Arrhenius or melt models across groups with
  the **Series fit** tab, or `nerd run tempgrad` (see
  [Temperature gradients](tempgrad-fit.md)).
- **Interpret:** the **Interpret** switch (top left) compares accepted results
  across groups and labmates.
- **Export:** `nerd export mut_count|timecourse|tempgrad` writes CSV;
  `nerd query "SELECT ..."` runs SQL over the `v_*` views.
- **Labmates:** anyone with the experiment folder can open it with
  `nerd experiment open PATH` (or `nerd ui --experiment PATH`) and run
  their own analyses into their own results file.

## Reading nerd's Terminal output

### Completion summaries

Commands that run a workflow on the spot (importing samples, and any `nerd run`
without `--detach`) end with a short completion summary instead of stopping
after the last progress line:

```text
create: completed (task tsk_01a248c47d88774cb822badbe83d6316, my_experiment)
counts: nmr_reactions=0, nmr_trace_files=0, people=1, reaction_group_members=24,
reaction_groups=3, registry=4, samples=24, sequencing_runs=1
metrics: inputs, results (see --json)
qc: not_configured=3
qc: 3 check(s) have no threshold and only report their observed value; see qc.json in the run directory.
elapsed: 3.412s
log: /Users/you/nerd-work/my-experiment/outputs/run_logs/2026-08-19T10-14-02__cfg-a1b2c3d.log
store: /Users/you/nerd-work/my-experiment/.nerd/inputs.sqlite
artifacts: /Users/you/nerd-work/my-experiment/outputs/my_experiment/create/create_20260819_101402_118220__cfg-a1b2c3d, /Users/you/nerd-work/my-experiment/outputs/my_experiment/create/create_20260819_101402_118220__cfg-a1b2c3d/qc.json, /Users/you/nerd-work/my-experiment/outputs/my_experiment/create/create_20260819_101402_118220__cfg-a1b2c3d/report.html
next: nerd task show tsk_01a248c47d88774cb822badbe83d6316
```

`counts` and `artifacts` are each printed as one long line; they are wrapped
above only to fit this page.

Reading the summary:

- The first line gives the workflow, its final status, the nerd task ID, and the
  `run.label` from the configuration file.
- `counts` reports only numbers nerd can confirm from the run itself, sorted by
  name. For `create` they are the new rows per table; for the analysis
  workflows `attempted`, `succeeded`, `failed`, `skipped` and `cached` appear.
- `elapsed` is the wall-clock time for the run.
- `log` is the run log for this invocation, written under `run_logs` inside the
  experiment's output directory.
- `store` is the store file the task recorded in: the inputs store for
  `create`, your results file for the analysis workflows.
- `artifacts` lists the run directory first, then `qc.json` and `report.html`,
  then any other files the workflow produced.
- `next` suggests the command to run afterwards.

A `tool:` line appears only for workflows that drive an external program. A
`mut_count` run prints `tool: shapemapper 2.3`; `create` is pure nerd, so the
line is absent. Workflows that report extra measurements add a `metrics:` line,
and any problems appear as `warning [code]: ...` or `failure [code]: ...` lines.

Statuses you may see:

- `completed`: everything succeeded.
- `cached`: you already have an identical result for every subject (same
  settings, same inputs), so nothing was rerun. The counts show how many
  results were `cached`; `--force` (or `force: true` in the workflow block)
  reruns.
- `completed_with_warnings`: everything succeeded, but a QC check warned.
- `partial_success`: some items succeeded and some failed.
- `failed`: the workflow did not finish.

### Progress messages and the summary go to different places

Progress and diagnostic messages are written to standard error. The completion
summary is written to standard output. Redirecting standard output therefore
saves the summary without the progress text:

```bash
nerd create samples configs/samples.csv > create_summary.txt
```

### Output flags

These are global flags, so they come *before* the subcommand:

```bash
nerd --quiet create samples configs/samples.csv
```

| Flag | Effect |
| --- | --- |
| `-v`, `--verbose` | Show detailed DEBUG progress messages. |
| `-q`, `--quiet` | Show only warnings and errors. The summary is still printed. |
| `--no-color` | Plain text without color. Useful when saving a transcript. |
| `--log-file PATH` | Write the log to `PATH` instead of the automatic run log. |

The file log is written at the same level as the console, so `--quiet` also
reduces what is recorded in it. Use `--verbose` when you want a full DEBUG
record on disk. Note that `--log-file` replaces the automatic
`run_logs/<timestamp>__cfg-<hash>.log` file rather than adding to it, and the
summary's `log:` line names whichever file was used.

### Choosing the experiment

Every command needs to know which experiment to use. nerd resolves it in this
order:

1. `--experiment DIR`.
2. The experiment that contains the configuration file, for `nerd run`.
3. The nearest `.nerd/experiment.toml` in the current directory or any parent
   directory.
4. The `NERD_EXPERIMENT` environment variable.

So commands run anywhere inside the experiment folder find the experiment. From
elsewhere, pass `--experiment`, or set it once per session:

```bash
nerd task list --experiment ~/nerd-work/my-experiment
export NERD_EXPERIMENT=~/nerd-work/my-experiment
```

To see the experiment's store files and what they contain:

```bash
nerd db info
nerd db summary
```

Neither creates a store file. 0.2's `--db` option is gone.

### Machine-readable output

Add `--json` to get one JSON document on standard output and nothing else. This
works with `nerd run`, `nerd task show`, `nerd task list`, `nerd task wait`, and
the `collect`, `cancel`, and `retry` commands, as well as `nerd plugin doctor`
and `nerd image inspect` / `nerd image prepare`:

```bash
nerd run mut_count --missing --detach --json
nerd task show <task-id> --json
nerd task list --json
```

`nerd task logs` has no `--json`; it prints the log text as-is.

The fields are stable within schema version 2.x. See the
[output and JSON contract](../cli/output-contract.md) for the full schema.

### Exit codes

A synchronous `nerd run` exits with:

- `0` when the workflow completed or was cached.
- `3` when it completed with QC warnings.
- `2` on partial success.
- `1` on failure (including `failed_qc`).

A detached `nerd run ... --detach` exits `0` once the job is submitted; it does
not wait for the result. `nerd plugin doctor` and `nerd image inspect` exit `1`
when the environment is not ready. Passing `--profile` without `--detach` is
rejected with exit code `2`.

This makes nerd usable inside a shell script (or a Slurm batch script) without
parsing its text output.

### Older command names

Earlier notes may use the flat command names. They are gone (`nerd doctor CONFIG` now runs the experiment checks of [doctor](../cli/doctor.md)); use these:

| Old | Use instead |
| --- | --- |
| `nerd run create CONFIG` | `nerd create samples CONFIG` |
| `nerd run nmr_create CONFIG` | `nerd create nmr CONFIG` |
| `nerd submit WORKFLOW CONFIG` | `nerd run WORKFLOW CONFIG --detach` |
| `nerd ls` | `nerd task list` |
| `nerd status <task-id>` (removed; `nerd status` now shows the experiment QC matrix) | `nerd task show <task-id>` |
| `nerd logs <task-id>` | `nerd task logs <task-id>` |
| `nerd cancel` / `collect` / `retry` | `nerd task cancel` / `collect` / `retry` |
| `nerd doctor CONFIG` | `nerd plugin doctor shapemapper CONFIG` |
| `nerd prepare-image CONFIG` | `nerd image prepare shapemapper CONFIG` |

## Troubleshooting

For connection, Singularity and allocation problems, see
[Troubleshooting](quest-setup.md#troubleshooting) in the setup guide.

### `nerd executor test quest` says the image is not readable

The lab's shared image is readable only by the `b1044` group. Check with
`ssh quest id` that your groups include `b1044`; if not, ask a lab member to
have you added to the allocation. If the path in the message does not exist,
the lab's `lab.toml` names an image that was moved: tell the nerd maintainer.

### Image preparation says `unauthorized` or `denied`

This happens only when you prepare the image yourself (no shared image). The
package is still private. Confirm that the maintainer gave your
GitHub account read access, that your token has the `read:packages`
permission, and that you ran `singularity registry login` on Quest, not on
your Mac.

### The run dialog will not run on Quest

The dialog runs the same check as `nerd executor test quest` and shows its
message. Usually Quest needs a fresh login: run `ssh quest` in a Terminal,
then reopen the dialog. See the connection problems in the
[setup guide](quest-setup.md#troubleshooting).

### The web app shows a task as submitted long after Quest finished

The `nerd ui` server was stopped before the job ended, so nothing collected
it. Run `nerd task collect <task-id>` (or `nerd task wait <task-id>
--collect`) in the experiment folder; the web app shows the results after a
reload.

### The job finishes but collection fails

```bash
nerd task logs <task-id> --tail 200
```

(or click the task in the web app's Tasks panel). Look near the end for a
missing FASTQ, a memory error, a ShapeMapper error or a missing output. Send
the task ID, the Slurm job ID and the log to a lab member when asking for
help.

### A file disappeared from Quest scratch

Scratch files are temporary and normally expire after 30 days without use.
Your collected results on the Mac (the `outputs/` folder) and the experiment's
`.nerd/` store files are the copies to keep.
