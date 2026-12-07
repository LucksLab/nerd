# Running NERD while logged into Quest

Most Lucks Lab members run nerd on a Mac and let it send ShapeMapper jobs to
Quest: follow [Setting up nerd on a Mac for Quest](quest-setup.md), then
[Starting a new experiment](quest-new-experiment.md). That path has the web
app and the lab's shared settings.

This guide is the alternative, for someone who:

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
cd /scratch/abc123/nerd-work/my-experiment
```

Quest scratch is fast but temporary. It is not backed up, and files are
normally removed after 30 days without use. For long-term storage, use a lab
folder under `/projects/b1044` if one has been assigned to you.

## 4. Install NERD on Quest

Quest's own Python is too old for NERD, but you do not need it: the installer
brings its own Python. Run it once, in your Quest home directory:

```bash
curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
```

It installs uv and NERD under your home directory (`~/.local/bin` and
`~/.local/share/uv`), where scratch cleanup does not reach. It takes under a
minute. An older NERD you installed with pip or conda is replaced in
`~/.local/bin`; stop activating its conda environment, or that environment's
`nerd` comes first. [Install nerd](quest-setup.md#1-install-nerd-on-your-mac)
in the setup guide covers upgrades, pinning a release and uninstalling; they
work the same on Quest.

## 5. Check that NERD runs

Log out and back in (or run `source ~/.bashrc`), then:

```bash
nerd --version
```

If it prints the version, installation succeeded. There is no environment to
activate after a later login. To update NERD, run `nerd upgrade`;
`nerd upgrade --check` only says whether a newer release is out.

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
nerd setup --name "Jay Bee Ell" --netid abc123
nerd experiment new . --name my-experiment --existing
```

`--existing` allows the experiment in a directory that already has files (the
`configs/` folder). This creates:

```text
/scratch/abc123/nerd-work/my-experiment/.nerd/experiment.toml
/scratch/abc123/nerd-work/my-experiment/.nerd/inputs.sqlite
/scratch/abc123/nerd-work/my-experiment/outputs/
```

You own the experiment, so you are the one who imports its samples. The lab's
shared folder lives in Dropbox, which Quest does not have, so this guide joins
no lab: the probes `dms` and `etoh` are built in, and the configuration below
names the lab's Quest settings itself.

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
    container_sif: /projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif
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

`container_sif` is the lab's shared ShapeMapper image: the official
ShapeMapper2 v2.3 release, readable by everyone in the `b1044` allocation, so
there is nothing to download (see
[The executor](quest-setup.md#the-executor) in the setup guide). Outside the
Lucks Lab, remove that line and see
[Without the shared image](quest-new-experiment.md#without-the-shared-image);
add `container_cache_dir: /scratch/abc123/nerd-container-cache` and run
`nerd image prepare shapemapper configs/mut_count_quest.yaml --profile quest_login`
once before submitting.

## 9. Check the setup

Run:

```bash
nerd plugin doctor shapemapper configs/mut_count_quest.yaml --profile quest_login
```

NERD checks that Quest can find its job commands, Singularity and the
ShapeMapper image. It does not submit an
analysis.

Each check prints on its own line, prefixed `OK` or `NOT READY`, and the last
line reads `ready: yes` or `ready: no`:

```text
execution_host: local
executor: quest_login (slurm)
OK  scheduler: sbatch, squeue, sacct, and scancel are available
OK  architecture: x86_64 (supported: x86_64)
OK  runtime: singularity: singularity version 4.3.1
OK  cache: not required because a preinstalled SIF is configured
OK  image: preinstalled SIF configured
OK  sif: /projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif (sha256:...)
ready: yes
```

Correct any `NOT READY` check before continuing. The command exits non-zero
when a check fails, and accepts `--json` if you want the result in a script.

## 10. Submit the analysis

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

## 11. Return later and check progress

Log into Quest again and return to the experiment:

```bash
ssh abc123@login.quest.northwestern.edu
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

## 12. Collect and check the results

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

## 13. Cancel or retry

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

Completion summaries, statuses, output flags, `--json`, exit codes and how
NERD finds the experiment work the same on Quest as on a Mac: see
[Reading nerd's Terminal output](quest-new-experiment.md#reading-nerds-terminal-output).
On Quest, `--json` and the exit codes make NERD usable inside a Slurm batch
script or a shell loop without parsing its text output.

## Troubleshooting

### `nerd` is not found after logging in again

The installer adds `~/.local/bin` to your shell's startup file; a new login
picks it up. If it is still missing, add it yourself and reinstall if needed:

```bash
export PATH="$HOME/.local/bin:$PATH"
nerd --version || curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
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

### Doctor says the SIF is not readable

Check that you are in the `b1044` group (`groups` lists it) and that
`ls -l /projects/b1044/Software/nerd-containers/shapemapper2/` shows the file.
If the file has moved, ask a lab member for its new path.

### The Quest job finishes but collection fails

Read the end of the job log:

```bash
nerd task logs <task-id> --tail 200
```

Look for a missing file, memory error, or ShapeMapper error. Send the task ID,
Slurm job ID, and log to a lab member when asking for help.
