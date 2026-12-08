# Troubleshooting

Every nerd error prints one line and a hint; add `--verbose` (before the
command: `nerd --verbose run ...`) for the full traceback. `nerd doctor`
checks the experiment, its store files, executors, ShapeMapper, R and FASTQs
in one go.

## Connecting to Quest

### nerd cannot connect to Quest

`nerd executor test quest` (or **Settings › Quest › Test connection** in the web app) says `cannot
connect`. nerd never types a password, so log in once yourself, in another
Terminal window:

```bash
ssh quest
```

then test again. If `ssh quest` itself fails, try the full address,
`ssh abc123@login.quest.northwestern.edu`, and check that the NetID is
lowercase and the `Host quest` block is in `~/.ssh/config`
([Set up › SSH alias](howto/setup.md#setting-up-the-ssh-alias-by-hand)).
`nerd executor show quest` shows which alias nerd uses and where it was set.
For account or password problems, contact Quest support at
`quest-help@northwestern.edu`.

### nerd asks for the Quest password repeatedly

nerd itself never asks; your `ssh` does. Check that the `ControlMaster`,
`ControlPath` and `ControlPersist` lines are in the `Host` block. A new login
after the 15-minute reuse period is expected.

### The web app's run dialog will not run on Quest

The dialog runs the same check as `nerd executor test quest` and shows its
message. Usually Quest needs a fresh login: run `ssh quest` in a Terminal,
then reopen the dialog.

## Quest jobs

### Singularity is not found

`nerd executor test quest` (or `nerd plugin doctor`) fails on `runtime`. Run
`nerd executor add quest` again: it lists the modules Quest has now. Or set
one yourself, for one experiment:

```bash
nerd executor add quest --module singularityce/4.3.1-gcc-8.5.0 --scope experiment --no-input
```

On a Quest login node, copy the name `module spider singularity` shows into
the executor's `preamble` line.

### The ShapeMapper image is not readable

The lab's shared image is readable only by the `b1044` group. Check with
`ssh quest id` (or `groups` on Quest) that your groups include `b1044`; if
not, ask a lab member to have you added to the allocation. If the path in
the message does not exist, the lab's `lab.toml` names an image that was
moved: tell the nerd maintainer.

### Quest rejects the job account or partition

```bash
nerd config where executors.quest.account
nerd config where executors.quest.partition
```

show the values and where they come from. If they read `b1044` and `buyin`,
ask a lab member to confirm that your Quest user has access to the Lucks Lab
allocation. To use an allocation of your own:
`nerd executor add quest --account bXXXX --no-input` (it goes in your user
config).

### The job finishes but collection fails

```bash
nerd task logs <task-id> --tail 200
```

(or click the task in the web app's Tasks panel). Look near the end for a
missing FASTQ, a memory error, a ShapeMapper error or a missing output. Send
the task ID, the Slurm job ID and the log to a lab member when asking for
help. `nerd task retry <task-id>` runs it again and keeps the failed
attempt's logs.

### The web app shows a task as submitted long after Quest finished

The `nerd ui` server was stopped before the job ended, so nothing collected
it. Run `nerd task collect <task-id>` (or `nerd task wait <task-id>
--collect`) in the experiment folder; the web app shows the results after a
reload.

### A file disappeared from Quest scratch

Scratch files expire after 30 days without use. Your collected results (the
`outputs/` folder) and the experiment's `.nerd/` store files are the copies
to keep.

## Installing and inputs

### `nerd` is not found

The installer adds `~/.local/bin` to your shell's startup file; a new
Terminal window (or a new login, on Quest) picks it up. If it is still
missing, add it yourself and reinstall if needed:

```bash
export PATH="$HOME/.local/bin:$PATH"
nerd --version || curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
```

### nerd cannot find a FASTQ file

- A relative `fq_dir` resolves against the sample sheet's folder, never the
  working directory; the error names the path it tried.
- On Quest, use complete paths in the sheet and keep `shared_filesystem: true`
  in the Slurm executor.
- Confirm the file exists and is readable: `ls -lh /complete/path/to/file.fastq.gz`.

### An import is refused

Only the experiment owner imports inputs; for anyone else `nerd create` names
the owner. A construct, buffer or sequencing run whose ID is already in the
lab registry with other content is refused: use the registered one
(**Use an existing construct…** in the web app) or give yours another name.
