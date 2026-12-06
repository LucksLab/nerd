# Running nerd on Quest from a Mac

This guide is for a Mac user who already has access to Northwestern's Quest
computing system and uses the Lucks Lab Quest allocation:

```text
account: b1044
partition: buyin
```

You run nerd on your Mac. nerd sends the slow ShapeMapper work to Quest,
checks on it, and brings the results back. You do not need ShapeMapper,
Docker or Singularity on your Mac.

The whole first run, in order:

```bash
nerd setup                                     # once per computer: you, the lab, Quest
nerd lab join ~/Dropbox/LucksLab/nerd-lab      # only if you skipped the lab in setup
nerd experiment new ~/nerd-work/EKC.07.00.000  # one folder per experiment
cd ~/nerd-work/EKC.07.00.000
nerd samples infer FASTQ_DIR -o samples.csv --pattern ...  # a sample sheet
nerd create samples samples.csv                # import samples (experiment owner)
nerd run mut_count --missing --detach          # count mutations on Quest
nerd task collect <task-id>                    # bring the results back
nerd run timecourse --missing                  # fit the timecourses on your Mac
```

The sections below go through each step.

## Before you begin

You need:

- your Northwestern NetID and password (and Duo);
- a Mac with the Terminal application (`Applications > Utilities > Terminal`);
- your FASTQ files on the Mac;
- Python 3.12 or newer.

## 1. Install nerd on your Mac

nerd is installed from its GitHub repository into an ordinary Python
environment:

```bash
python3 --version          # 3.12 or newer
git clone https://github.com/LucksLab/nerd.git
cd nerd
git switch dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
nerd --help
```

If `python3` or `git` is not found, ask a lab member for help installing it.
Whenever you open a new Terminal window, reactivate the environment:

```bash
source /path/to/nerd/.venv/bin/activate
```

## 2. Log into Quest once

Replace `abc123` with your lowercase NetID:

```bash
ssh abc123@login.quest.northwestern.edu
```

The first connection asks whether you trust the Quest computer. Compare the
message with Northwestern's
[Quest login instructions](https://rcdsdocs.it.northwestern.edu/systems/quest/user-guide/login/login-quest.html),
then enter `yes`. Enter your password (it does not appear while you type) and
approve the Duo request. Then return to your Mac with `exit`.

## 3. Run `nerd setup`

```bash
nerd setup
```

`nerd setup` asks a few questions. Press Enter to keep the value shown in a
question; Ctrl-C stops at any point. A session looks like this:

```text
nerd setup: who you are, your lab, and Quest. Press Enter to keep a shown value.
? Your full name (as labmates know you) Ada Lovelace
? Your NetID abc123
? Lab folder (the shared Dropbox folder with lab.toml; empty to skip) ~/Dropbox/LucksLab/nerd-lab
Joining Lucks Lab: the quest executor (account b1044, partition buyin); a registry of ...
? Do you run jobs on Quest? Yes

Quest: nerd sends long jobs to Quest over SSH, as you, with your own ssh. It never asks for or stores your password.
No Host in /Users/ada/.ssh/config reaches login.quest.northwestern.edu. nerd can add this one:

Host quest
    HostName login.quest.northwestern.edu
    User abc123
    ServerAliveInterval 60
    ServerAliveCountMax 3
    ControlMaster auto
    ControlPath ~/.ssh/nerd-%C
    ControlPersist 15m

It holds no password. You log in yourself, once; ControlMaster then reuses that login for 15 minutes, so nerd's own connections need no password.
? Add this block to /Users/ada/.ssh/config? Yes
nerd could not connect to quest without a prompt: abc123@login.quest.northwestern.edu: Permission denied (...)
Open another Terminal window and run `ssh quest` once: log in with your password (and Duo). ...
? Try the connection again? Yes
nerd connected to quest.
? Use the allocation account b1044, partition buyin? Yes
? CPUs per job 8
? Memory per job (e.g. 32G) 32G
? Time limit per job (HH:MM:SS) 04:00:00
quest offers singularityce/4.3.1-gcc-8.5.0, singularity/3.8.1, apptainer/1.1.9; the newest is singularityce/4.3.1-gcc-8.5.0.
? Singularity module to load before each job singularityce/4.3.1-gcc-8.5.0
nerd keeps each task's work in one folder on Quest, and the ShapeMapper image in another. /scratch is not backed up; nerd copies results back.
? Folder for task work on Quest /scratch/abc123/nerd-runs
? Folder for container images on Quest /scratch/abc123/nerd-container-cache
? Create these folders on Quest now (mkdir -p)? Yes
Created (or found) /scratch/abc123/nerd-runs, /scratch/abc123/nerd-container-cache on quest.

Saved to /Users/ada/.config/nerd/config.toml.
  You: Ada Lovelace (abc123)
  Lab: Lucks Lab (/Users/ada/Dropbox/LucksLab/nerd-lab)
  Jobs: connected to quest; sbatch, squeue, sacct and scancel are available
  Folders: /scratch/abc123/nerd-runs exists and is writable; ...
  Containers: the ShapeMapper image is not prepared yet (hint: Run `nerd image prepare shapemapper CONFIG --profile quest` once (a large download).)
next: nerd experiment new PATH
```

What each question does:

- **Lab folder.** The lab's shared folder in Dropbox, with `lab.toml`. It
  brings the Quest allocation, analysis defaults, QC thresholds and the
  registry of constructs, buffers and probes. Leave it empty to skip (a lab is
  optional; see step 4).
- **SSH alias.** nerd connects to Quest with your Mac's own `ssh`, through a
  `Host` alias in `~/.ssh/config`. If you already have one that reaches
  `login.quest.northwestern.edu`, nerd lists it. Otherwise it shows the block
  above and adds it only when you say yes. The `ControlMaster` lines let one
  login (with your password and Duo) cover every nerd connection for 15
  minutes. Never put your password in `~/.ssh/config` or in a nerd file.
- **Connection test.** nerd runs `ssh -o BatchMode=yes quest true`, which
  fails rather than asks for a password. When it fails, open another Terminal
  window, run `ssh quest`, log in, and answer yes to "Try the connection
  again?". You can also skip and run `nerd executor test quest` later.
- **Allocation and resources.** The lab's account and partition, and the
  CPUs, memory and time limit each job asks Slurm for. The starting values
  are fine for a first run.
- **Singularity module.** Singularity is how Quest runs the packaged
  ShapeMapper. nerd lists the modules Quest has and offers the newest.
  Choosing a different module than the lab's changes the shared `lab.toml`,
  so nerd asks before writing it (the default is no).
- **Scratch folders.** One folder for task work and one for the ShapeMapper
  image, under `/scratch/abc123`. Quest's `/scratch` is not backed up and
  removes files after 30 days without use; nerd copies the results back to
  your Mac.

Your answers go to your user config (`~/.config/nerd/config.toml`): your
name, NetID, lab, SSH alias and folders. Nothing in it is a password. Run
`nerd setup` again at any time: it shows your saved answers and asks whether
to go through Quest again.

Without a terminal (in a script), `nerd setup` asks nothing; give the answers
as flags:

```bash
nerd setup --name "Ada Lovelace" --netid abc123 --lab ~/Dropbox/LucksLab/nerd-lab
nerd executor add quest --preset quest --netid abc123 --ssh-host quest --no-input
```

## 4. Join the lab

If you skipped the lab folder in `nerd setup`, join it now:

```bash
nerd lab join ~/Dropbox/LucksLab/nerd-lab
```

If the lab defines the Quest executor and you have not answered the Quest
questions yet, run `nerd executor add quest`: it asks only for your own
part (SSH alias, connection test, folders) and never changes the lab.

A lab is optional: the probes `dms` and `etoh` are built in. Without a lab,
the Quest settings go into each experiment (step 5). A lab maintainer creates the
lab once with `nerd lab init PATH --name "Lucks Lab"` (see [lab](../cli/lab.md)).

## 5. Create an experiment

Make one folder per experiment, outside the nerd source folder. Lucks Lab
members name it after the experiment identifier:

```bash
nerd experiment new ~/nerd-work/EKC.07.00.000
cd ~/nerd-work/EKC.07.00.000
```

This creates `.nerd/experiment.toml` (with you as the owner), the inputs store
`.nerd/inputs.sqlite` and an `outputs/` folder. Run later commands from inside
the experiment folder so nerd finds it. For a folder that already has files, add
`--existing`.

Send this experiment's jobs to Quest by default, then check that Quest is ready:

```bash
nerd executor add quest --default
nerd executor test quest
```

When the lab defines `quest`, `executor add quest --default` only records the
experiment's default executor (it asks whether to go through your Quest settings
again; answer no). Without a lab it asks the Quest questions, and the shared
part (preset, allocation, module) goes into `.nerd/experiment.toml`.

`nerd executor test quest` checks the SSH connection, the Slurm commands, your
scratch folders, Singularity and the ShapeMapper image, one line each. It
exits 0 when everything is OK, 3 with warnings, and 1 when a check fails;
each warning or failure has a hint. It creates nothing on Quest. Before step
6, the image line is a warning:

```text
containers:
  OK    runtime: singularity-ce version 4.3.1
  WARN  image: the ShapeMapper image is not prepared yet
```

## 6. Prepare the ShapeMapper image (once)

ShapeMapper comes as a prebuilt package (a container image). nerd downloads
it once to your container folder on Quest and reuses it.

The current test package is private. Ask the nerd maintainer whether it has
become public. If it is still private, the maintainer gives your GitHub
account read access; then create a GitHub personal access token with only the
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
`shapemapper --version`. A second run reuses the copy. `nerd executor test
quest` now reports the image as prepared.

## 7. Import your samples

The experiment owner imports the samples once. First build a sample sheet
from the FASTQ names, then check it and import it:

```bash
nerd samples infer ~/data/EKC.07.00.000/fastq -o configs/samples.csv \
  --pattern '[id]-[construct_family]-[construct_name]-[temp]-[replicate]-[tp_num]-[treated]'
nerd samples check configs/samples.csv
nerd create samples configs/samples.csv --dry-run
nerd create samples configs/samples.csv
```

`nerd samples infer` reads the FASTQ names and writes one row per sample,
grouped into reaction groups; fill in the columns the names do not carry
(`nerd samples check` lists them, see [samples](../cli/samples.md)).
`nerd create samples` checks the sheet against the lab registry and imports
everything at once, or nothing if anything is wrong; `--dry-run` shows what it
would import. See the [sample organization guide](sample-organization.md) and
[create](../cli/create.md). The samples go into `.nerd/inputs.sqlite`.
Labmates who open the experiment can run analyses but not change its inputs.

Your FASTQ files stay on the Mac; nerd copies them to Quest when it submits a
job.

## 8. Count mutations on Quest

First look at what would run, then submit it:

```bash
nerd run mut_count --missing --dry-run
nerd run mut_count --missing --detach
```

`--missing` selects every sample that has no mut_count result yet; `--detach`
submits the work to the experiment's default executor (Quest) and returns
without waiting. nerd copies the inputs to Quest, submits the Slurm job and
prints the task:

- the task ID, starting with `tsk_` (for example
  `tsk_01a248c49aac742c8ec53b31e2017baf`): nerd's name for the job;
- the scheduler ID: Quest's Slurm job ID.

You may close Terminal; the job keeps running on Quest. `nerd task list` shows
your tasks again later.

ShapeMapper's options come from the step defaults in the lab and the experiment.
See them, with where each value comes from:

```bash
nerd defaults show mut_count
```

Change one for this experiment (each key is checked; a typo gets a
did-you-mean):

```bash
nerd defaults set mut_count params.dms_mode=true params.n_proc=8
nerd defaults edit mut_count        # the same, as a form
```

`params.n_proc` should match the CPUs per job from setup. Make sure
`tool.execution` is `container`, so Quest runs the prepared image.

## 9. Check progress and logs

```bash
nerd task show <task-id>
nerd task logs <task-id> --tail 200
nerd task list
```

Common states:

- `submitted` or `queued`: Quest is waiting to start the job;
- `running`: ShapeMapper is running;
- `awaiting_collection`: Quest finished and the results are ready to collect;
- `failed`: the job stopped with an error.

## 10. Collect the results

When the state is `awaiting_collection`:

```bash
nerd task collect <task-id>
```

nerd copies the outputs from Quest, checks that the expected ShapeMapper
files are there, and records one mut_count result per sample in your results
file, `.nerd/results/abc123.sqlite`. The task becomes `completed` only after
these checks pass; if an expected result is missing, the attempt becomes
`validation_failed` instead.

`nerd status` shows what has been counted. Each run directory under
`outputs/` holds the ShapeMapper files, `command.log` (messages from the
remote job), `qc.json` and `report.html` (QC checks and read-depth plots) and
`.nerd-container-provenance.json` (the exact image and Singularity version).

## 11. Fit the timecourses

The timecourse fits are quick and run on your Mac:

```bash
nerd run timecourse --missing --dry-run
nerd run timecourse --missing
```

`--missing` fits every reaction group that has no timecourse result yet;
`--groups 70_3,75_3` names groups instead. (To make `--missing` the default,
run `nerd defaults set timecourse missing_only=true`; then `nerd run
timecourse` alone does the same.) Each reaction group gets one timecourse
result, linked to the mut_count results it used. `nerd defaults show
timecourse` lists the fit options; `--set KEY=VALUE` changes one for a single
run, and `--dry-run` shows where each value came from.

`nerd results list --step timecourse` lists the results; after running a
group again with other settings, `nerd results pick RESULT_ID` marks the
version you trust.

## 12. Cancel or retry a job

```bash
nerd task cancel <task-id>
nerd task retry <task-id>
```

`retry` works on failed, cancelled and validation-failed tasks. nerd keeps the
earlier attempt and its logs.

## Setting up Quest by hand

`nerd setup` does all of this for you; this section explains what it writes,
for when you prefer to do it yourself.

### The SSH alias

The block in `~/.ssh/config` (the folder `~/.ssh` should be `chmod 700` and
the file `chmod 600`):

```sshconfig
Host quest
    HostName login.quest.northwestern.edu
    User abc123
    ServerAliveInterval 60
    ServerAliveCountMax 3
    ControlMaster auto
    ControlPath ~/.ssh/nerd-%C
    ControlPersist 15m
```

`quest` here is a local name. nerd's executor field `host` names it:

```text
nerd executor host: quest
        -> ~/.ssh/config: Host quest
        -> abc123@login.quest.northwestern.edu
```

Any name works (for example `quest-nerd`, when you already use `quest` for
something else); tell nerd yours with `nerd executor add quest --ssh-host
quest-nerd`. Your alias goes in your user config, so it applies in every
experiment, including labmates' experiments, without changing them. On one
computer, `NERD_SSH_HOST_QUEST=quest-login` overrides it for the executor
named `quest`.

Test an alias the way nerd uses it:

```bash
ssh -o BatchMode=yes -o RemoteCommand=none -T quest hostname
```

It should print the name of a Quest login node. nerd turns off configured
remote commands and terminal allocation for its own SSH and rsync calls, and
never prompts for a password, so log in once first (or load a key into
`ssh-agent`). nerd rejects passwords and key paths in its files: SSH logins
stay in `~/.ssh/config`.

### The executor

The `quest` preset holds what is true for everyone on Quest (an `ssh_slurm`
executor, the alias `quest`, Singularity, `/scratch/{user}/...` folders, where
`{user}` becomes each person's NetID). The lab's `lab.toml` adds the
allocation:

```toml
[executors.quest]
preset = "quest"
account = "b1044"
partition = "buyin"
```

`nerd executor show quest` lists every field with where it comes from, and
`nerd config where executors.quest.account` explains one. To set fields
yourself:

```bash
nerd executor add quest --ssh-host quest-nerd --no-input           # your alias
nerd executor add quest --module singularity/3.8.1 --scope experiment --no-input
ssh quest 'mkdir -p /scratch/$USER/nerd-runs /scratch/$USER/nerd-container-cache'
```

Find the available Singularity modules with `ssh quest module spider
singularity`.

## Reading NERD output

### Completion summaries

Commands that run a workflow on your Mac (importing samples, and any `nerd run`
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

- The first line gives the workflow, its final status, the NERD task ID, and the
  `run.label` from the configuration file.
- `counts` reports only numbers NERD can confirm from the run itself, sorted by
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
`mut_count` run prints `tool: shapemapper 2.3`; `create` is pure NERD, so the
line is absent. Workflows that report extra measurements add a `metrics:` line,
and any problems appear as `warning [code]: ...` or `failure [code]: ...` lines.

Statuses you may see:

- `completed`: everything succeeded.
- `cached`: you already have an identical result for every subject (same
  settings, same inputs), so nothing was rerun. The counts show how many
  results were `cached`; `force: true` in the workflow block reruns.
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

Every command needs to know which experiment to use. NERD resolves it in this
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

This makes NERD usable inside a shell script without parsing its text output.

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

### nerd cannot connect to Quest

`nerd executor test quest` says `cannot connect`. nerd never types a
password, so log in once yourself, in another Terminal window:

```bash
ssh quest
```

then run `nerd executor test quest` again. If `ssh quest` itself fails, try
the full address, `ssh abc123@login.quest.northwestern.edu`, and check that
the NetID is lowercase and the `Host quest` block is in `~/.ssh/config`.
`nerd executor show quest` shows which alias nerd uses and where it was set.
For account or password problems, contact Quest support at
`quest-help@northwestern.edu`.

### nerd asks for the Quest password repeatedly

nerd itself never asks; your `ssh` does. Check that the `ControlMaster`,
`ControlPath` and `ControlPersist` lines are in the `Host` block. A new login
after the 15-minute reuse period is expected.

### Singularity is not found

`nerd executor test quest` fails on `runtime`. Run `nerd executor add quest`
again: it lists the modules Quest has now. Or set one yourself, for this
experiment:

```bash
nerd executor add quest --module singularityce/4.3.1-gcc-8.5.0 --scope experiment --no-input
```

### Quest rejects the job account or partition

```bash
nerd config where executors.quest.account
nerd config where executors.quest.partition
```

show the values and where they come from. If they read `b1044` and `buyin`,
ask a lab member to confirm that your Quest user has access to the Lucks Lab
allocation. To use an allocation of your own, `nerd executor add quest
--account bXXXX --no-input` (it goes in your user config).

### Image preparation says `unauthorized` or `denied`

The package may still be private. Confirm that the maintainer gave your
GitHub account read access, that your token has the `read:packages`
permission, and that you ran `singularity registry login` on Quest, not on
your Mac.

### The job finishes but collection fails

```bash
nerd task logs <task-id> --tail 200
```

Look near the end for a missing FASTQ, a memory error, a ShapeMapper error or
a missing output. Send the task ID, the Slurm job ID and the log to a lab
member when asking for help.

### A file disappeared from Quest scratch

Scratch files are temporary and normally expire after 30 days without use.
Your collected results on the Mac (the `outputs/` folder) and the experiment's
`.nerd/` store files are the copies to keep.
