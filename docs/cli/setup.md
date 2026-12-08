# setup, experiments, and where settings come from

These commands manage **your** settings (the user config) and your experiments.
For the shared lab folder see [lab](lab.md); for how the three levels combine
see [Settings files and executors](settings-files.md#three-levels).

Each command takes flags and `--json` (only JSON on standard output; on
failure, `{"status": "failed", "error": ..., "hint": ...}` and exit code 1).
Errors are one line plus a hint.

## Installing and `nerd upgrade`

```bash
curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
```

installs uv (if missing), then `uv tool install --python 3.12 "nerd @
git+https://github.com/LucksLab/nerd"`: nerd in its own environment with its
own Python, the `nerd` command in `~/.local/bin`. It asks nothing. Environment
variables change it: `NERD_VERSION=v0.3.1` installs that tag or branch,
`NERD_SOURCE=URL|PATH` another git URL or a local checkout's committed code,
and `NERD_NO_MODIFY_PATH=1` leaves the shell's startup files alone. Running it
again reinstalls (a repair). It ends with `next: nerd ui`: right after
installing, `nerd ui` opens the web app's first-run setup, which asks what
`nerd setup` asks ([Set up](../howto/setup.md)).

```bash
nerd upgrade --check [--json]   # the installed and the newest version; changes nothing
nerd upgrade                    # uv tool upgrade nerd
nerd upgrade --to v0.3.0        # another release; --to latest follows main again
nerd upgrade --dry-run [--json] # the uv command, without running it
```

`nerd upgrade` reads how nerd was installed from uv's receipt
(`uv-receipt.toml` in the tool's environment). An install pinned to a tag
stays on it until `--to` moves it. A git checkout (`pip install -e .`) is not
upgraded: update it with `git pull`. Any other install gets the install line
as its hint. With `--json`, uv's messages go to standard error and standard
output holds one JSON object: how nerd was installed, the uv `command`, its
`exit_code`, and the `installed` version after it.

## When nerd asks questions

`nerd setup`, `nerd executor add` and `nerd defaults edit` ask for what their
flags leave out, but only in a terminal: when standard input and standard
output are both a terminal, and neither `--no-input` nor the environment
variable `NERD_NO_INPUT` (any value but empty, `0`, `false`, `no` or `off`) is
set. `--json` never asks either. Otherwise they ask nothing: a missing answer
is an error naming its flag (exit 2), so scripts and agents never hang on a
prompt. Ctrl-C stops the questions (exit 1); each answer is saved as the
step it belongs to finishes, so nothing after the last finished step is
written.

Writing the shared lab file (`lab.toml`) always needs a yes: in a terminal
nerd asks (the default is no, except when it adds an executor the lab does
not define yet: without that, your own settings for it are not used); without
one, pass `--yes` (`-y`), or the command stops with exit 2 and writes nothing.
The web app's first-run Quest step likewise adds `quest` to the lab, after a
yes, when the lab does not define it.

## `nerd setup`

```bash
nerd setup                                         # in a terminal: asks
nerd setup --name "Jay Bee Ell" --netid abc123
nerd setup --name "Jay Bee Ell" --netid abc123 --lab "$HOME/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"
```

| Option | Meaning |
|---|---|
| `--name NAME` | Your full name, as labmates know you. |
| `--netid NETID` | Your NetID, lower case (`abc123`). It fills `{user}` in executor paths and is recorded as the owner of experiments you create and as `added_by` on registry entries. |
| `--lab PATH` | Also join this lab folder (the same as `nerd lab join PATH`). Optional. |
| `--no-input` | Never ask; use the flags and the values already saved. |
| `--yes`, `-y` | Accept changes to the shared lab file without asking. |
| `--json` | Write only JSON to stdout (asks nothing). |

In a terminal, without `--name` or `--netid`, `nerd setup` asks, in order
(Enter keeps the value shown):

1. your name and NetID;
2. your lab folder: it previews what the lab brings (its executors, with the
   Quest account and partition, and the size of its registry). A folder that
   is not a lab can be swapped for another, made into a new lab (`nerd lab
   init`, done once by the lab maintainer) or skipped;
3. "Do you run jobs on Quest?" If yes, the Quest questions below;
4. a short check (the doctor checks for your settings and, with Quest, the
   executor), printed as plain lines (`You:`, `Lab:`, `Jobs:`, `Folders:`,
   `Containers:`), and one next step: `nerd experiment new PATH`, or
   `nerd create samples` inside an experiment.

With `--name` and `--netid`, or without a terminal, it asks nothing. A later
run without flags reuses the saved name and NetID (`nerd setup --no-input`).

It rewrites only `[user]` (and `[lab]`, and your `[executors.NAME]` fields
from the Quest questions) and keeps everything else in the file. When you
have joined a lab, it also adds you to the lab's `registry/people/`.

### The Quest questions

`nerd setup` and `nerd executor add quest` ask the same things. nerd connects
with your own `ssh`, as you; it never asks for or stores a password.

1. **SSH alias.** nerd lists the `Host` entries in `~/.ssh/config` that reach
   `login.quest.northwestern.edu`. With none, it shows the block it would add
   and appends it only after a yes:

   ```sshconfig
   # Added by nerd setup.
   Host quest
       HostName login.quest.northwestern.edu
       User abc123
       ServerAliveInterval 60
       ServerAliveCountMax 3
       ControlMaster auto
       ControlPath ~/.ssh/nerd-%C
       ControlPersist 15m
   ```

   (`quest-nerd` instead when you already have a `Host quest` for something
   else.) Say no and it asks which alias to use.
2. **Connection test:** `ssh -o BatchMode=yes ALIAS true`. When it fails,
   log in once in another terminal window (`ssh quest`, with your password
   and Duo; ControlMaster keeps that login open for 15 minutes) and try
   again, or skip and run `nerd executor test quest` later.
3. **Allocation:** the account and partition the lab sets (`Use the
   allocation account b1044, partition buyin?`), or your own.
4. **Resources per job:** CPUs, memory and time limit (8, `32G`,
   `04:00:00` to start).
5. **Singularity module:** nerd runs `module -t avail singularity` (and
   `apptainer`) on Quest and offers the newest; without a connection, the
   preset's module.
6. **ShapeMapper image:** a prepared `.sif` on Quest that everyone in the
   allocation can read, used instead of pulling an image (`container_sif`).
   Asked only when neither the experiment nor the lab sets one. Enter takes
   the Lucks Lab's shared image (below); clear the line to have nerd pull one
   into your container folder instead.
7. **Scratch folders** for task work and container images, under
   `/scratch/<netid>`, then `mkdir -p` on Quest after a yes.

Your alias, NetID, folders (and an account or resources of your own) go to
your user config. A new executor's shared part (preset, account, partition,
resources, module, ShapeMapper image) goes to the experiment (`.nerd/experiment.toml`) or, after a
yes, to the lab; inside an experiment with a lab, nerd asks which. A changed
module or image for an executor the lab defines is a lab change, so it also
needs a yes.

#### The Lucks Lab's ShapeMapper image

```text
/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif
```

The official ShapeMapper2 v2.3 release, unmodified, readable by everyone in
the `b1044` group, so results match the native install in
`/projects/b1044/Software/shapemapper2-2.3`. Setup offers it as the default;
in `lab.toml` it is

```toml
[executors.quest]
preset = "quest"
account = "b1044"
partition = "buyin"
container_sif = "/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif"
```

How it was built and how to rebuild it:
[The lab ShapeMapper image](settings-files.md#the-lab-shapemapper-image).
`nerd executor test quest` checks that the file is readable.

A lab is optional. nerd ships the probes `dms` and `etoh` as built-in
registry entries, so after `nerd setup` you can create an experiment and import
a sample sheet that uses them without joining a lab. `nerd create samples` uses
the built-ins when no lab is joined, and when the joined lab lacks them (see
[Built-in probes](lab.md#built-in-probes)).

## The user config

nerd reads the first of:

1. `$NERD_CONFIG`;
2. `$XDG_CONFIG_HOME/nerd/config.toml`;
3. `~/.config/nerd/config.toml`.

A missing file is an empty config: nerd works without one, and commands that
only read settings never create it.

```toml
[user]
name = "Jay Bee Ell"
netid = "abc123"

[lab]
path = "/Users/ada/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"

# Your personal fields for an executor the lab or experiment defines.
[executors.quest]
host = "quest-nerd"            # your OpenSSH Host alias, when it is not "quest"
# netid = "abc123"             # only when your login on this cluster differs from [user].netid
# remote_base_dir = "/scratch/abc123/nerd-runs"
# container_cache_dir = "/scratch/abc123/nerd-container-cache"
# account = "b1044"

[executors.quest.resources]
memory = "64G"

# Maintained by `nerd experiment new|open`; newest first, at most 20.
[[recent_experiments]]
path = "/Users/ada/work/EKC.07.00.000"
name = "EKC.07.00.000"
experiment_id = "exp_0193a5c2e1f07c3a9b5d2e4f6a8b0c1d"
opened_at = "2026-12-05T15:04:05Z"

# Your own sample-name tokens, beside nerd's built-in ones (the web UI's
# token editor writes these).
[tokens.tube]
match = "T\\d+"
description = "Tube label, read for context."

# Time ladders you saved while you had no lab (with a lab they go to the
# lab registry, for everyone).
[[ladders]]
name = "DMS 37C"
points_s = [30.0, 60.0, 120.0, 300.0]
saved_at = "2026-12-06T10:00:00Z"
```

| Table | Keys |
|---|---|
| `[user]` | `name`, `netid` |
| `[lab]` | `path` (a relative path is relative to this file) |
| `[executors.NAME]` | `host`, `netid`, `remote_base_dir`, `container_cache_dir`, `account`, `resources` (`account`, `partition`, `qos`, `constraint`, `time`, `cpus`, `memory`) |
| `[[recent_experiments]]` | `path`, `name`, `experiment_id`, `opened_at` |
| `[tokens.NAME]` | `maps_to` (a sheet column), `normalize` (`int`, `float`, `str`), `value_map` (a table: word read, value written), `scale`, `match` (a regular expression), `description`. One named like a built-in token replaces it for you. |
| `[[ladders]]` | `name`, `points_s` (seconds), `saved_at` |

Keys are strict: an unknown key is an error with a did-you-mean, and a key
that belongs in another file says so (`partition` is shared by the lab; `qc`
and `defaults` belong in `lab.toml` or `experiment.toml`). Credentials are
rejected everywhere: SSH logins stay in `~/.ssh/config` and `ssh-agent`.

An `[executors.NAME]` entry sets your fields of an executor that the lab or
the experiment defines; on its own it defines nothing (`nerd executor show`
notes such entries). Your values beat the experiment's, so they also apply in a
labmate's experiment that has its own literal `host` or `/scratch` folders,
without editing it. None of them enters the cache hash: two people running
the same analysis share one cache key.

nerd rewrites the file atomically and keeps your values, but not comments
you add.

## `{user}` in executor paths

Shared settings can write `/scratch/{user}/nerd-runs` once for everyone. nerd
replaces `{user}` itself, when an executor is used, with the first of:

1. `[executors.NAME].netid` in your user config;
2. `[user].netid`;
3. the `User` that `ssh -G HOST` reports for the executor's SSH alias (this
   reads your SSH config and makes no connection).

If none gives a value, using the executor fails with a hint to run
`nerd setup`. `${user}` (shell syntax) is left alone.

## Experiments

### `nerd experiment new PATH` (= `nerd init`)

```bash
nerd experiment new EKC.07.00.000
nerd experiment new analysis-root --name test --existing --json
```

The same command as `nerd init`, with the same options (`--name`,
`--existing`, `--output-dir`, `--json`). It writes `.nerd/experiment.toml` with
`owner` (your NetID, or your computer login when you have not run
`nerd setup`) and `experiment_id` (a global `exp_...` ID), the output folder,
`AGENTS.md`, and the empty inputs store (`.nerd/inputs.sqlite`), then lists
the experiment first in your recent experiments. The owner is the one person who
imports inputs into the experiment; everyone's results go to their own file
under `.nerd/results/` (see [Stores, status and queries](db-and-query.md)). Settings are read before anything is written, so a
broken user config or lab stops it with nothing created.

### `nerd experiment open [PATH]`

Checks that an experiment loads (with your user config and lab), lists it first
in your recent experiments, and prints its name, owner, ID, root, inputs store,
output folder, number of results files, default executor, executors and lab.
`PATH` defaults to the current directory and may be the experiment root or its
`.nerd/experiment.toml`. A 0.2 project (`.nerd/project.toml` and no
`.nerd/experiment.toml`) is refused with a hint, as every command refuses it:
nerd 0.3 has no migration, so create an experiment with `nerd experiment new`
and import its inputs again.

### `nerd experiment list`

Your recent experiments, newest first. An experiment whose folder no longer exists
is flagged `(missing)` (`"exists": false` in JSON).

## `nerd config where KEY`

```bash
nerd config where executors.quest.remote_base_dir
nerd config where qc.mut_count.read_depth_median.warn --json
nerd config where lab.name --lab ~/Dropbox/OtherLab/nerd-lab
```

Prints a setting's value, its source and file, what it was written as (when
it uses `{user}`, with the `{user}` value and where that came from), and the
lower layers it overrode:

```text
executors.quest.remote_base_dir = /scratch/abc123/nerd-runs
source: preset (packaged preset 'quest')
written: /scratch/{user}/nerd-runs
{user}: abc123 from user (/Users/ada/.config/nerd/config.toml [user].netid)
```

Sources, most specific first: `flag`, `env`, `experiment`, `user`, `lab`,
`preset` (and `ssh` for a `{user}` read from `ssh -G`), except that `user`
comes before `experiment` for the executor fields the user config may set.
Keys are dotted:
`user.netid`, `lab.path`, `lab.name`, `experiment.owner`,
`executors.NAME.FIELD` (`executors.quest.resources.cpus`),
`qc.WORKFLOW.CHECK.LEVEL`, `defaults.WORKFLOW.KEY...`. An unknown key is an
error with a did-you-mean; a key that names a table lists its keys.

| Option | Meaning |
|---|---|
| `--experiment PATH` | Use this experiment instead of the one around the working directory. |
| `--lab PATH` | Use this lab instead of the one in your user config (a `flag` source for `lab.path`). |
| `--json` | Write only JSON to stdout. |

## `nerd executor show NAME`

```bash
nerd executor show quest
nerd executor show quest --json
```

Every resolved field of one executor, each with its value, source and file,
then the `{user}` value and its source. Fields merge one by one across the
layers, so a single executor can show `type` from the preset, `account` from
the lab, `host` from your user config and `host` overridden again by
`NERD_SSH_HOST_QUEST`.

## `nerd executor add NAME`

```bash
nerd executor add quest                            # in a terminal: asks
nerd executor add quest --preset quest --netid abc123 --ssh-host quest --no-input
nerd executor add quest --default --no-input       # the lab defines quest; use it here
nerd executor add big --type slurm --partition long --scope lab --yes
```

Adds an executor, or your own settings for one the experiment or lab already
defines. Fields split by owner:

- **shared** (`preset`, `type`, `partition`, the module in `preamble`,
  `container_sif`) go to
  the experiment's `.nerd/experiment.toml` or the lab's `lab.toml` (`--scope`;
  default: the experiment inside one, else the lab). `account` and `resources`
  are shared when the executor is new;
- **personal** (`--ssh-host`, `--netid` when it differs from `[user].netid`,
  `--remote-base-dir`, `--container-cache-dir`, and `account` or resources
  for an executor that exists) go to your user config.

Values equal to what nerd already resolves are left out, so the files hold
only what differs; running the same command again reports `nothing to
change`. In a terminal it asks for what the flags leave out (for Quest, the
[Quest questions](#the-quest-questions)) and whether the experiment should use
the executor by default. Without one it writes only what the flags say and
connects to nothing.

| Option | Meaning |
|---|---|
| `--preset NAME` | Packaged preset (`quest`). A new executor needs a preset or `--type`; the name `quest` implies the preset. |
| `--type TYPE` | `local`, `slurm` or `ssh_slurm`. |
| `--ssh-host ALIAS` | Your OpenSSH `Host` alias (personal). |
| `--netid NETID` | Your login on the cluster, when it differs from your NetID (personal). |
| `--account`, `--partition` | Slurm account (allocation) and partition. |
| `--module NAME` | Singularity module loaded before each job (shared; replaces the `module load` line of the preamble). |
| `--container-sif PATH` | A ShapeMapper image (`.sif`) on the cluster, used instead of pulling one (shared). The Lucks Lab's is `/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif`. |
| `--cpus`, `--memory`, `--time` | Resources per job (`8`, `32G`, `04:00:00`). |
| `--remote-base-dir`, `--container-cache-dir` | Your folders on the cluster (personal). |
| `--scope experiment\|lab` | Where shared fields go. |
| `--default` / `--no-default` | Make it the experiment's default executor (or not). |
| `--experiment PATH`, `--no-input`, `--yes`, `--json` | As above. |

## `nerd executor list`

Every executor the experiment or lab defines, each field with its value and
source (as `nerd executor show`), then the experiment's default executor and any
`[executors.NAME]` entries in your user config that nothing defines.

## `nerd executor test NAME [--offline]`

```text
executors:
  OK    quest (ssh_slurm): sbatch, squeue, sacct and scancel are available
folders:
  OK    remote_base_dir: /scratch/abc123/nerd-runs exists and is writable
  OK    container_cache_dir: /scratch/abc123/nerd-container-cache exists and is writable
containers:
  OK    runtime: singularity-ce version 4.3.1
  WARN  image: the ShapeMapper image is not prepared yet
        hint: Run `nerd image prepare shapemapper CONFIG --profile quest` once (a large download).
```

Checks that an executor is usable: the SSH connection (BatchMode, so it never
prompts), the Slurm commands, that the remote folders exist and are writable,
the container runtime after the preamble, and whether the ShapeMapper image
is prepared. It creates nothing on the cluster. Exit 0 when everything is OK,
3 with warnings, 1 when a check fails. `--offline` skips every check that
connects.

## `nerd executor remove NAME`

```bash
nerd executor remove quest                  # from the experiment
nerd executor remove quest --scope user     # your own fields only
nerd executor remove big --scope lab --yes
```

Removes `[executors.NAME]` from the experiment (the default inside one), the lab
(needs a yes) or your user config (`--scope user`). When the experiment's
default executor goes away, the default becomes `local`. Comments elsewhere in
the file are kept.

## Step defaults: `nerd defaults`

Step defaults are `[defaults.STEP]` tables in `lab.toml` and
`.nerd/experiment.toml`, merged under each analysis YAML (the experiment's beat the
lab's, and the YAML beats both). Steps: `mut_count`, `timecourse`, `tempgrad`,
`nmr_kinetic_fit`.

### `nerd defaults show [STEP]`

```text
timecourse (engine python_baseline; its options are engine_options.*)
  engine                               python_baseline [default] Timecourse engine.
  rounds                               -              [default] Rounds to run, in order (...).
  valtype                              modrate        [default] fmod value type(s) to fit.
  min_points                           4              [lab] Skip sites with fewer time points.
  ...
```

Each option of the step's spec (and of its engine's options) with its value,
its source (`default`, `lab` or `experiment`) and its meaning. `--json` gives
type, units, choices and the default too.

### `nerd defaults set STEP KEY=VALUE... [--unset KEY]`

```bash
nerd defaults set mut_count params.dms_mode=true params.n_proc=8
nerd defaults set timecourse min_points=4 --scope lab --yes
nerd defaults set mut_count --unset params.n_proc
```

Keys are dotted, values are TOML (`true`, `4`, `1e-3`, `[1, 2]`, `"text"`;
bare text is a string). Each key is checked against the step spec before
anything is written: an unknown key is an error with a did-you-mean, and a
value outside its range is refused. `--scope experiment` (the default inside an
experiment) or `--scope lab` (needs a yes). The file keeps its comments outside
the table it changes.

### `nerd defaults edit STEP`

A form built from the step spec, in a terminal: each option shows its value,
where it comes from and its meaning; switches are yes/no, choices are a list,
numbers are typed. Only the options you change are saved, after the same
checks as `defaults set` (a refused value keeps the form open). `--scope lab`
asks before saving (or `--yes`). Without a terminal it stops (exit 2) and
names `nerd defaults set`.
