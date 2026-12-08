# Count mutations

This page counts mutations in each imported sample with ShapeMapper on
Quest, follows the job, and reviews the counts. Each sample gets one
mut_count result: its per-site mutation rates and read depths. For what
ShapeMapper measures and how nerd runs it, see
[Mutation counting](../concepts/mutation-counting.md).

Before you start: [samples are imported](import-samples.md), and
[setup](setup.md) connected you to Quest.

## 1. Check Quest

Check that nerd still reaches Quest before you submit (the login from setup
lasts 15 minutes; run `ssh quest` again in the Terminal when it has run out).

**Web app.** The Run dialog checks the connection when you choose **Quest**
and says *Quest connected as abc123*; **Run on Quest** stays off until it
does. For everything at once, use **Settings** (the menu under your name) ›
**Quest** › **Full check**.

**Terminal.** From inside the experiment folder:

```bash
nerd executor test quest
```

It checks the SSH connection, the Slurm commands, your scratch folders,
Singularity and the ShapeMapper image, one line each, and creates nothing on
Quest. It exits 0 when everything is OK, 3 with warnings, and 1 when a check
fails; each warning or failure has a hint. In the Lucks Lab the image line
names the lab's shared copy, so there is nothing to download:

```text
containers:
  OK    runtime: singularity-ce version 4.3.1
  OK    image: /projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif is readable
```

If you will use the Terminal, make Quest this experiment's default executor,
so `nerd run … --detach` sends jobs there:

```bash
nerd executor add quest --default
```

When the lab defines `quest`, this only records the experiment's default
(answer no when it asks whether to go through your Quest settings again).

## 2. Choose ShapeMapper's settings

The options come from the step defaults of the lab and the experiment; the
starting values suit a first run.

**Web app.** Your name (lower left) › **Settings** › **Mutation count**
lists each ShapeMapper option (DMS mode, amplicon, N7 counts, mutations per
read, …) with what it does and where its value comes from. Pick **Lab** or
**Experiment** at the top for where a change goes; a switch or a field saves
as you change it, and **reset** puts the level below back.

**Terminal.**

```bash
nerd defaults show mut_count
nerd defaults set mut_count params.dms_mode=true params.n_proc=8
nerd defaults edit mut_count        # the same, as a form
```

`params.n_proc` should match the CPUs per job from setup. Leave `tool.bin`
and `tool.execution` unset, so Quest runs the ShapeMapper image. Every key is
listed in the [mut_count keys](../reference/mut_count.md).

## 3. Submit

**Web app.** Open **Mutation count** (the first tab along the top). Click the
**Not run** filter, tick the samples (the box in a group's header row ticks
the whole group), and click **Run mutation count…**. In the run dialog choose
**Quest** under **Where**: the dialog checks the connection first, and **Run
on Quest** stays disabled until the check passes. **Settings** changes an
option for this run only. The dialog shows what it will make and the
equivalent `nerd run` command. Click **Run on Quest**.

**Terminal.**

```bash
nerd run mut_count --missing --dry-run
nerd run mut_count --missing --detach
```

`--missing` selects every sample without a mut_count result yet;
`--groups 70_3,75_3` or `--samples A,B` name them instead. `--dry-run` shows
the samples and the exact ShapeMapper command for each, and writes nothing.
`--detach` copies the inputs to Quest, submits one Slurm job per reaction
group, prints the task ID (`tsk_…`), and returns. You may close the Terminal;
the jobs keep running.

## 4. Follow the job and collect the results

When a job ends, nerd copies the outputs back, checks that the expected
ShapeMapper files are there, and records one mut_count result per sample in
your results file. The task becomes `completed` only after these checks pass.

**Web app.** The **Tasks** panel shows each job's state (queued, running,
collecting, done) and, for a job on Quest, where each sample is: job
started, ShapeMapper aligning, ShapeMapper counting, fetching results, done.
With `output_N7` there is one more step after counting, ShapeMapper counting
N7 (G→A): ShapeMapper makes a second set of profiles from G→A mutations only.
The Mutation count table shows the same stage on each sample's row. Click a
task for its log; while the task runs, the log follows it. The web app
collects the results itself when the job ends, as long as the `nerd ui`
server is running (a server started later picks the job up again).

**Terminal.**

```bash
nerd task list
nerd task show <task-id>
nerd task logs <task-id> --tail 200
nerd task collect <task-id>          # once the state is awaiting_collection
nerd task wait <task-id> --collect   # or: wait, then collect
```

The states you will see are `submitted` or `queued` (waiting for Quest),
`running`, `awaiting_collection` (finished, ready to collect) and `failed`.
`nerd task cancel` stops a job; `nerd task retry` reruns a failed, cancelled
or validation-failed one and keeps the earlier attempt's logs. See
[task](../cli/task.md) for every command and state.

### When a sample fails

A job runs its samples one after another, and one sample's failure does not
stop the ones after it. Each sample's exit code goes to
`.nerd-exit/<sample>` in the run directory. A failed sample is recorded as a
failed result whose message says why: ShapeMapper's own error lines from its
log (for example `ShapeMapper failed for S1 (exit 1): ERROR: target sequence
contains invalid characters`), or that it failed before ShapeMapper wrote a
log (`command.log` then has its output). The task ends `partial_success`
when some samples failed, and `failed` only when all of them did.

To read why:

- **Web app:** the sample's line in the Tasks panel turns red with the
  reason; the task's log has the full output.
- **Terminal:** `nerd results list --step mut_count --sample S1 --all-versions`
  then `nerd results show RESULT_ID`; or `nerd task logs <task-id>`; or the
  sample's `<sample>_shapemapper_log.txt` in the run directory.

With `per_read_histograms`, the sample's page also plots mutations per read
(every mutation, and G→A only with `output_N7`).

A sample that finished with ShapeMapper's quality warning ("possible poor
quality reactivity profile") is counted, not failed; its QC says the rest.

### Cancel the rest of a job

**Web app:** **Cancel** on your running task in the Tasks panel.
**Terminal:** `nerd task cancel <task-id>`. The Slurm job is stopped
(`scancel`). The samples it had already counted are fetched and recorded;
the others are recorded as failed, saying they did not run. Count them again
later by selecting them (the Not run filter) and running again.

## 5. Review the counts

**Web app.** The Mutation count page lists each sample with its QC status;
open one for read depth, the reactivity profile and its QC checks. **Drop
from fits…** leaves a sample that looks wrong (a failed run, low depth) out
of every fit; **Undo** brings it back.

**Terminal.**

```bash
nerd status                          # the QC matrix: reaction groups by step
nerd results list --step mut_count
nerd results show <result-id>
```

Each run directory under `outputs/` holds the ShapeMapper files,
`command.log`, `qc.json` and `report.html` (QC checks and read-depth plots).
To leave a sample out from the Terminal, name it with `--exclude` when you
[fit the timecourses](timecourse.md#3-refit).
The checks and their thresholds are in [QC checks](../cli/qc.md#mut_count).

## Count again

Results are never overwritten. Counting a sample again with other settings
makes a new version; an identical run is a cache hit, and `--force` makes a
new version anyway (for example after a ShapeMapper upgrade). The next
timecourse fit uses each sample's most recent result; until then
`nerd status` marks the old fit stale (`*`).

To count with one read of each pair, set `params.unpaired_mode` to `R1` or
`R2`:

```bash
nerd run mut_count --groups 37_1 --set params.unpaired_mode=R1 --force --detach
```

For settings you reuse, write a config file (`nerd config init mut_count -o
configs/mut_count.yaml`) and run `nerd run mut_count configs/mut_count.yaml`.

## On a Quest login node

With nerd [installed on Quest](setup.md#on-a-quest-login-node) and the
`quest_login` executor in your config, check the environment, then submit:

```bash
nerd plugin doctor shapemapper configs/mut_count_quest.yaml --profile quest_login
nerd run mut_count configs/mut_count_quest.yaml --detach --profile quest_login
```

`plugin doctor` prints one `OK` or `NOT READY` line per check and ends with
`ready: yes`; fix any `NOT READY` line first. Collection needs no transfer,
since nerd and the job share Quest's storage. Follow the task with the same
`nerd task` commands as above.

Next: [Fit timecourses](timecourse.md).
