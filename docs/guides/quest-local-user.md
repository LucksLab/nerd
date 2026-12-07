# Running NERD while logged into Quest

This guide is for someone who:

- Is already logged into Quest with SSH.
- Has FASTQ files stored in a Quest directory.
- Wants to install and run NERD directly on Quest.
- Uses the Lucks Lab Quest allocation:

```text
account: b1044
partition: buyin
```

NERD runs on a Quest login node, but the time-consuming ShapeMapper analysis
runs as a scheduled Quest job. Do not run ShapeMapper directly on a login node.

## How this workflow works

```text
Quest login node
    -> NERD and the experiment's store files (.nerd/)
    -> Quest job queue
    -> Quest compute node
    -> Singularity and ShapeMapper
    -> results stored on Quest
```

Because the FASTQ files are already on Quest, NERD can use them in place. It
does not need to copy them from another computer.

## 1. Log into Quest

From your computer, replace `abc123` with your lowercase Northwestern NetID:

```bash
ssh abc123@login.quest.northwestern.edu
```

Enter your Northwestern password when prompted. The password does not appear
while you type.

All remaining commands in this guide run on Quest unless stated otherwise.

If you instead want NERD to stay on your Mac and send work to Quest, follow
[Setting up nerd on a Mac for Quest](quest-setup.md). That guide explains how a local
`~/.ssh/config` profile becomes the `host` used by a NERD `ssh_slurm` executor.

## 2. Check your FASTQ location

Find the directory containing the FASTQ files:

```bash
pwd
ls -lh /path/to/fastq-folder
```

Replace `/path/to/fastq-folder` with the real Quest path. Use complete paths
that begin with `/projects`, `/scratch`, or `/home` in the sample sheet. For
example:

```text
/projects/b1044/my-data/experiment-01/fastq
```

The files must be readable from Quest compute nodes. Files under `/projects`,
`/scratch`, and `/home` are normally visible from both login and compute nodes.

## 3. Choose where NERD will store its files

For an initial test, create a personal working directory under Quest scratch.
Replace `abc123` with your NetID:

```bash
mkdir -p /scratch/abc123/nerd-work/my-experiment/configs
mkdir -p /scratch/abc123/nerd-container-cache
cd /scratch/abc123/nerd-work/my-experiment
```

Quest scratch is fast but temporary. It is not backed up, and files are
normally removed after 30 days without use. For long-term storage, use a lab
folder under `/projects/b1044` if one has been assigned to you.

## 4. Create a Python environment for NERD

Quest's built-in Python is too old for NERD, so load Quest's supported Mamba
module and create a separate Python environment:

```bash
module purge
module load mamba/24.3.0
mamba create --prefix "$HOME/.conda/envs/nerd" -c conda-forge python=3.12 pip --yes
eval "$(conda shell.bash hook)"
conda activate "$HOME/.conda/envs/nerd"
python --version
```

The final command should report Python 3.12.

You only create the environment once. After a future login, reactivate it with:

```bash
module purge
module load mamba/24.3.0
eval "$(conda shell.bash hook)"
conda activate "$HOME/.conda/envs/nerd"
```

## 5. Install NERD on Quest

Store the NERD source code in your home directory, where it will not be removed
with scratch files:

```bash
mkdir -p "$HOME/software"
cd "$HOME/software"
git clone https://github.com/LucksLab/nerd.git
cd nerd
git switch dev
python -m pip install --upgrade pip
python -m pip install -e .
nerd --help
```

If the final command displays the NERD command list, installation succeeded.

To update NERD later:

```bash
cd "$HOME/software/nerd"
git switch dev
git pull --ff-only
python -m pip install -e .
```

## 6. Check the Quest Singularity module

Singularity opens the packaged ShapeMapper software on Quest:

```bash
module spider singularity
module load singularityce/4.3.1-gcc-8.5.0
singularity --version
```

If that exact module version is unavailable, copy the current name displayed by
`module spider singularity`. Use the same name in the NERD configuration below.

## 7. Prepare the experiment information

Return to the experiment directory:

```bash
cd /scratch/abc123/nerd-work/my-experiment
```

Replace `abc123` with your NetID.

Tell NERD who you are (once per computer), then make the experiment directory
a NERD experiment. Replace the name and NetID with yours:

```bash
nerd setup --name "Ada Lovelace" --netid abc123
nerd experiment new . --name my-experiment --existing
```

`--existing` allows the experiment in a directory that already has files (the
`configs/` folder). This creates:

```text
/scratch/abc123/nerd-work/my-experiment/.nerd/experiment.toml
/scratch/abc123/nerd-work/my-experiment/.nerd/inputs.sqlite
/scratch/abc123/nerd-work/my-experiment/outputs/
```

You own the experiment, so you are the one who imports its samples. A lab folder
is optional: the probes `dms` and `etoh` are built in. If the lab has a shared
folder, join it with `nerd lab join PATH` (see [lab](../cli/lab.md)).

Prepare the sample sheet and `configs/create.yaml` described in the
[sample organization guide](sample-organization.md). FASTQ directories in the
sample sheet should use their complete Quest paths.

Use the same experiment name in every configuration:

```yaml
run:
  label: my_experiment
```

Register the samples and experiment information:

```bash
nerd create samples configs/create.yaml --dry-run   # what it would import
nerd create samples configs/create.yaml
```

The command finishes with a completion summary naming the task ID, what was
imported, and where the log and store live. See
[Reading NERD output](#reading-nerd-output) if the summary is unfamiliar.

The samples go into the experiment's inputs store, `.nerd/inputs.sqlite`. Your
analysis results and task history go into your own results file,
`.nerd/results/abc123.sqlite`, which your first analysis run creates.

## 8. Create the ShapeMapper configuration

Create `configs/mut_count_quest.yaml` with this template. Replace:

- `abc123` with your NetID.
- `my_experiment` with your experiment name.
- `<reaction-group>` with the reaction group registered in the previous step.
- The Singularity module if Quest showed a different current version.

```yaml
run:
  label: my_experiment
  executor: quest_login
  threads: 8
  mem_gb: 32
  time: "04:00:00"

executors:
  quest_login:
    type: slurm
    shared_filesystem: true
    container_runtime: singularity
    container_cache_dir: /scratch/abc123/nerd-container-cache
    preamble:
      - module load singularityce/4.3.1-gcc-8.5.0
    resources:
      account: b1044
      partition: buyin
      cpus: 8
      memory: 32G
      time: "04:00:00"

mut_count:
  plugin: shapemapper
  reaction_groups: ["<reaction-group>"]
  tool:
    execution: container
  params:
    dms_mode: true
    amplicon: true
    n_proc: 8
    output_N7: false
    per_read_histograms: true
```

`shared_filesystem: true` tells NERD that the FASTQs are already on Quest and
are visible to its compute nodes. NERD uses the existing files rather than
making another copy.

## 9. Check the setup

Run:

```bash
nerd plugin doctor shapemapper configs/mut_count_quest.yaml --profile quest_login
```

NERD checks that Quest can find its job commands, Singularity, the container
folder, and the correct ShapeMapper package information. It does not submit an
analysis.

Each check prints on its own line, prefixed `OK` or `NOT READY`, and the last
line reads `ready: yes` or `ready: no`:

```text
execution_host: local
executor: quest_login (slurm)
OK  scheduler: sbatch, squeue, sacct, and scancel are available
OK  architecture: x86_64 (supported: x86_64)
OK  runtime: singularity: singularity version 4.3.1
OK  cache: /scratch/abc123/nerd-container-cache is writable
OK  image: immutable image identity configured: ghcr.io/edr-choi/nerd-shapemapper2@sha256:192732b1...
ready: yes
```

Correct any `NOT READY` check before continuing. The command exits non-zero
when a check fails, and accepts `--json` if you want the result in a script.

## 10. Prepare the ShapeMapper package

NERD downloads the packaged ShapeMapper software once and reuses it for later
jobs.

The current test image may still be private. Ask the NERD maintainer whether it
is public. If it is public, skip the login command below.

For a private image, the maintainer must give your GitHub account read access.
Create a GitHub personal access token with only `read:packages`, then run:

```bash
module load singularityce/4.3.1-gcc-8.5.0
singularity registry login --username <github-username> docker://ghcr.io
```

Paste the token only when Singularity asks for it. Do not put the token in a
NERD configuration or script.

Prepare and test ShapeMapper:

```bash
nerd image prepare shapemapper configs/mut_count_quest.yaml --profile quest_login
```

NERD downloads the exact tested image, stores it in your container cache, and
runs `shapemapper --version`. After the readiness lines it prints `sif:` and
`sif_sha256:`, the location and checksum of the prepared file. Repeating this
command should reuse the existing file.

## 11. Submit the analysis

Submit the job to Quest:

```bash
nerd run mut_count configs/mut_count_quest.yaml --detach --profile quest_login
```

NERD prints the task and where it went. The two identifiers to note are:

- the task ID, a string that starts with `tsk_` (for example
  `tsk_01a248c49aac742c8ec53b31e2017baf`): NERD's name for the analysis;
- the scheduler ID: Quest's Slurm job ID.

The other lines give the task's state, attempt and executor.

Write down the task ID; `nerd task list` shows it again later. Adding `--json` prints the same information as a single
JSON document, which is easier to capture in a script.

The command returns after submission; it does not wait
for ShapeMapper to finish. You may log out of Quest, and the job will continue:

```bash
exit
```

## 12. Return later and check progress

Log into Quest again, activate the environment, and return to the experiment:

```bash
ssh abc123@login.quest.northwestern.edu
module purge
module load mamba/24.3.0
eval "$(conda shell.bash hook)"
conda activate "$HOME/.conda/envs/nerd"
cd /scratch/abc123/nerd-work/my-experiment
```

Check the task:

```bash
nerd task show <task-id>
nerd task logs <task-id> --tail 200
```

Run these from the experiment directory (or anywhere inside it), so NERD finds
the experiment. `<task-id>` is the full `tsk_...` ID.

Common states are:

- `submitted` or `queued`: the job is waiting to start.
- `running`: ShapeMapper is running.
- `awaiting_collection`: ShapeMapper finished and NERD needs to check the
  results.
- `failed`: the job stopped with an error.

List every recorded task with:

```bash
nerd task list
```

## 13. Collect and check the results

When the task reports `awaiting_collection`, run:

```bash
nerd task collect <task-id>
```

Because NERD and the job are both using Quest storage, collection does not need
to transfer the results to another computer. NERD checks the expected
ShapeMapper output files and records one mut_count result per sample in your
results file, `.nerd/results/abc123.sqlite`.

The task becomes `completed` only after those checks pass. If an expected file
is missing, the attempt becomes `validation_failed` instead.

Check what was counted:

```bash
nerd status
```

Important files include:

- ShapeMapper outputs under the run directory in `outputs/my_experiment/mut_count/`.
- `command.log`, containing messages from the Quest job.
- `qc.json` and `report.html`, the run's QC checks and read-depth plots.
- `.nerd-container-provenance.json`, recording the exact ShapeMapper package
  and Singularity version.
- `.nerd/inputs.sqlite` and `.nerd/results/abc123.sqlite`, containing the
  experiment information, the results and the analysis history.

Copy important final results out of `/scratch` to the appropriate lab project
directory or another backed-up location.

## 14. Cancel or retry

Cancel a submitted or running attempt:

```bash
nerd task cancel <task-id>
```

Retry a failed, cancelled, or validation-failed task:

```bash
nerd task retry <task-id>
```

NERD keeps the earlier attempt and its logs.

## Reading NERD output

### Completion summaries

Commands that run a workflow on the spot — `nerd create`, and any `nerd run`
without `--detach` — end with a short completion summary instead of stopping
after the last progress line:

```text
create: completed (task tsk_01a248c47d88774cb822badbe83d6316, my_experiment)
counts: nmr_reactions=0, nmr_trace_files=0, people=1, reaction_group_members=24,
reaction_groups=3, registry=4, samples=24, sequencing_runs=1
metrics: inputs, results (see --json)
qc: not_configured=3
qc: 3 check(s) have no threshold and only report their observed value; see qc.json in the run directory.
elapsed: 3.412s
log: /scratch/abc123/nerd-work/my-experiment/outputs/run_logs/2026-08-19T10-14-02__cfg-a1b2c3d.log
store: /scratch/abc123/nerd-work/my-experiment/.nerd/inputs.sqlite
artifacts: /scratch/abc123/nerd-work/my-experiment/outputs/my_experiment/create/create_20260819_101402_118220__cfg-a1b2c3d, /scratch/abc123/nerd-work/my-experiment/outputs/my_experiment/create/create_20260819_101402_118220__cfg-a1b2c3d/qc.json, /scratch/abc123/nerd-work/my-experiment/outputs/my_experiment/create/create_20260819_101402_118220__cfg-a1b2c3d/report.html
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
nerd create samples configs/create.yaml > create_summary.txt
```

### Output flags

These are global flags, so they come *before* the subcommand:

```bash
nerd --quiet create samples configs/create.yaml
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

So commands run anywhere inside the experiment directory find the experiment.
From elsewhere, pass `--experiment`, or set it once per session:

```bash
nerd task list --experiment /scratch/abc123/nerd-work/my-experiment
export NERD_EXPERIMENT=/scratch/abc123/nerd-work/my-experiment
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
nerd run mut_count configs/mut_count_quest.yaml --detach --profile quest_login --json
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

This makes NERD usable inside a Slurm batch script or a shell loop without
parsing its text output.

### Older command names

Earlier notes may use the flat command names. They are gone (`nerd doctor CONFIG` now runs the experiment checks of [doctor](../cli/doctor.md)); use these:

| Old | Use instead |
| --- | --- |
| `nerd submit WORKFLOW CONFIG` | `nerd run WORKFLOW CONFIG --detach` |
| `nerd ls` | `nerd task list` |
| `nerd status <task-id>` (removed; `nerd status` now shows the experiment QC matrix) | `nerd task show <task-id>` |
| `nerd logs <task-id>` | `nerd task logs <task-id>` |
| `nerd cancel` / `collect` / `retry` | `nerd task cancel` / `collect` / `retry` |
| `nerd doctor CONFIG` | `nerd plugin doctor shapemapper CONFIG` |
| `nerd prepare-image CONFIG` | `nerd image prepare shapemapper CONFIG` |

## Troubleshooting

### `nerd` is not found after logging in again

Reactivate the Python environment:

```bash
module purge
module load mamba/24.3.0
eval "$(conda shell.bash hook)"
conda activate "$HOME/.conda/envs/nerd"
```

### Doctor cannot find Singularity

Run:

```bash
module spider singularity
```

Copy the exact available module name into the executor's `preamble` line.

### Quest rejects the job account or queue

Confirm that the configuration contains:

```yaml
account: b1044
partition: buyin
```

If those values are present, ask a lab member to confirm your access to the
Lucks Lab allocation.

### NERD cannot find a FASTQ file

- Use complete Quest paths in the sample sheet.
- Confirm each path with `ls -lh /complete/path/to/file.fastq.gz`.
- Confirm the file is readable by your Quest user.
- Keep `shared_filesystem: true` in the local Slurm profile.

### Image preparation reports `unauthorized` or `denied`

- Confirm the maintainer granted your GitHub account read access.
- Use a token with `read:packages` only.
- Run `singularity registry login` on Quest.

### The Quest job finishes but collection fails

Read the end of the job log:

```bash
nerd task logs <task-id> --tail 200
```

Look for a missing file, memory error, or ShapeMapper error. Send the task ID,
Slurm job ID, and log to a lab member when asking for help.
