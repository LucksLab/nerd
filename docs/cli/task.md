# `nerd task`

`nerd run STEP --detach` prepares a task on this computer (the controller),
submits its external command without waiting, and `nerd task` follows it in
later invocations. The controller is the only process that writes the
experiment's store files: your
tasks and results go to your results file (`.nerd/results/<netid>.sqlite`),
and the owner's create tasks to the inputs store. Local and remote workers
write command output and small status files in their work directory; they
never open a store file.

`nerd run WORKFLOW CONFIG` runs synchronously. Add `--detach` for a durable
asynchronous attempt managed through the `nerd task` command group.

Executors (`local`, `slurm`, `ssh_slurm`) and how one is chosen are
described in [Settings files and executors](settings-files.md#executors).

## Lifecycle commands

Submission prints the durable task ID and scheduler ID. Task IDs are strings
that start with `tsk_`:

```bash
nerd run mut_count configs/mut_count.yaml --detach --profile quest
```

Later commands need the same experiment. nerd first honors an explicit
`--experiment`, then discovers the nearest `.nerd/experiment.toml` from the working
directory, then checks `NERD_EXPERIMENT`. Inspection commands never create a
missing store file. The selectors work naturally after the command:

```bash
nerd task list --experiment EKC.07.00.000 --state failed --limit 20
nerd task show tsk_01a248b26dab771c96a7c944c640aade
nerd task logs tsk_01a248b26dab771c96a7c944c640aade --tail 200
nerd task watch tsk_01a248b26dab771c96a7c944c640aade
nerd task wait tsk_01a248b26dab771c96a7c944c640aade --collect --experiment EKC.07.00.000
nerd task cancel tsk_01a248b26dab771c96a7c944c640aade --experiment EKC.07.00.000
nerd task collect tsk_01a248b26dab771c96a7c944c640aade --experiment EKC.07.00.000
nerd task retry tsk_01a248b26dab771c96a7c944c640aade --experiment EKC.07.00.000
```

| Command | What it does |
| --- | --- |
| `task list` | Your tasks, newest first (the experiment owner also sees create tasks). Filter with `--state`, `--workflow`, `--label`; `--limit` (default 50). |
| `task show TASK_ID` | Reconcile one task with its executor and show its status, QC checks and next actions; `--details` adds internal IDs and paths. |
| `task logs TASK_ID` | The latest attempt's command log (`--tail N`, default 100); for a batch task, `--unit KEY` or `--failed`. A task that ran inside nerd without an external command (create, NMR fits) has none, and says so. |
| `task wait TASK_ID` | Poll until the executor finishes; `--collect` collects successful output before returning. |
| `task watch TASK_ID` | Foreground progress; `--collect` collects work units as they finish. |
| `task collect TASK_ID` | Collect a finished job's output and record its results. |
| `task cancel TASK_ID` | Request cancellation. |
| `task retry TASK_ID` | Retry a failed or cancelled task. |

An argument without the `tsk_` prefix (such as 0.2's `42`) is a usage error
(exit 2). `task show`, `task list`, `task logs`, and `task watch` ask Slurm
(or the local executor) and record the observed state in your results file.
Use `task list --no-refresh` for a stored-state snapshot. There is no required daemon. An SSH or controller
disconnect does not stop a Slurm job; run `task watch` again after reconnecting
to catch up from `sacct`. `task wait` polls until the executor reaches a terminal
or collection-ready state; add `--collect` to import successful output before
returning.

`task watch` is the foreground progress view. It can be interrupted without
cancelling remote work. Add `--collect` to collect and validate successful work
units as they finish. Terminal failures always trigger a best-effort diagnostic
sync, including `command.log`, `failure.json`, and available tool logs. If the
transfer is interrupted, a later status command retries it.

Workflows may divide a durable request into independent work units. `mut_count`
does this when more than one `reaction_group` is selected: each group receives
its own task row, work directory, Slurm job, log, collection lifecycle, and retry
history beneath one parent task ID. The scheduler can run those jobs in parallel
as resources become available. Parent commands aggregate the children:

```bash
nerd task show tsk_01a248b26dab771c96a7c944c640aade
nerd task logs tsk_01a248b26dab771c96a7c944c640aade --unit 65_1
nerd task logs tsk_01a248b26dab771c96a7c944c640aade --failed
nerd task retry tsk_01a248b26dab771c96a7c944c640aade    # retries failed units only
nerd task cancel tsk_01a248b26dab771c96a7c944c640aade   # cancels active units
```

`task collect` is deliberately separate from scheduler completion. A successful
Slurm exit moves the task to `awaiting_collection`. Collection stages remote
files back when needed, records the results, and only then marks the
scientific task `completed` (or `completed_with_warnings`, `partial_success`
or `failed_qc`, from its QC checks). Missing or invalid output makes the
attempt `validation_failed`, even when Slurm reported success.

`task retry` is explicit and attempt-aware. It creates the next `try_index` for the
same task and is accepted only after a failed, cancelled, or validation-failed
attempt.

## Durable states and records

Task states summarize the scientific lifecycle: `pending`, `submitted`,
`running`, `awaiting_collection`, `collecting`, `cancel_requested`,
`completed`, `completed_with_warnings`, `partial_success`, `failed`,
`failed_qc`, `cancelled`, and `cached` (every result already existed). See
[the output contract](../cli/output-contract.md) for their exit codes.

Attempt states retain scheduler detail, including `submitting`, `queued`,
`running`, `scheduler_completed`, `scheduler_failed`, `submission_failed`,
`cancel_requested`, `cancelled`, `collecting`, `completed`,
`validation_failed`, and `unknown`.

The task's store file (your results file, or the inputs store for create)
records every attempt's profile, executor type, scheduler job ID, local and
remote work directories, command, resources, log path, timestamps, exit
information, and errors. A submitted configuration snapshot is kept in the run
directory so later collection and retry do not depend on the original YAML
remaining unchanged. `core_state_transitions` provides an append-only state
history, beside `core_tasks` and `core_task_attempts`. Each result records the
`tsk_` ID of the task that made it (`task_id` in every `v_*` view).

Relative path values in YAML, including `run.output_dir` and explicit input
path fields, are resolved from the configuration file's directory. The
submitted snapshot stores those normalized paths, so collection and retry are
independent of the shell working directory. Path normalization alone does not
change a result's settings, so it does not invalidate a cache hit.
