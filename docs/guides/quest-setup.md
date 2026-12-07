# Setting up nerd on a Mac for Quest

This guide is for a Mac user who already has access to Northwestern's Quest
computing system and uses the Lucks Lab Quest allocation:

```text
account: b1044
partition: buyin
```

You run nerd on your Mac. nerd sends the slow ShapeMapper work to Quest,
checks on it, and brings the results back. You do not need ShapeMapper,
Docker or Singularity on your Mac.

You set up **once per computer**. After that, follow
[Starting a new experiment](quest-new-experiment.md) for each experiment.
There you can work in the web app, in the Terminal, or both.
To run nerd on a Quest login node instead of a Mac, follow
[Running nerd while logged into Quest](quest-local-user.md).

The whole setup, in order:

```bash
curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
ssh abc123@login.quest.northwestern.edu        # log into Quest once, by hand
nerd setup                                     # you, the lab, Quest
nerd lab join                                  # only if you skipped the lab in setup
nerd ui                                        # check that the web app opens
```

`nerd setup` in the Terminal does all of it. The web app's first-run screens
(user menu › **First-run setup**) save your name and NetID, join the lab and
record your SSH alias, but do not add an SSH alias to `~/.ssh/config` or
create the Quest folders: run `nerd setup` for those.

## Before you begin

You need:

- your Northwestern NetID and password (and Duo);
- a Mac with the Terminal application (`Applications > Utilities > Terminal`).

You do not need Python, git or a virtual environment: the installer brings
its own.

## 1. Install nerd on your Mac

Paste this line into Terminal:

```bash
curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
```

It asks nothing and takes about a minute. It installs
[uv](https://docs.astral.sh/uv/), a small program that installs Python
apps, if your Mac does not have it yet. uv then installs nerd, with its own
copy of Python and everything nerd uses, kept apart from any other Python on
your Mac. The `nerd` command goes in `~/.local/bin`. Open a new Terminal
window, then check it:

```bash
nerd --version
```

The web app (`nerd ui`) is part of the install. You do not need Node.js, and
there is no environment to activate.

**Upgrading.** `nerd upgrade --check` says whether a newer release is out;
`nerd upgrade` installs it. To go back to an earlier release, run
`nerd upgrade --to v0.3.0`; `nerd upgrade --to latest` follows the newest
release again. The installer pins a release the same way:

```bash
curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | NERD_VERSION=v0.3.1 sh
```

Running the installer again repairs a broken install. To remove nerd,
`uv tool uninstall nerd` (your experiments and settings stay).

**Working on nerd itself.** If you change nerd's code, use a git checkout
instead: `git clone https://github.com/LucksLab/nerd.git`, then
`uv tool install --editable ./nerd` (or `pip install -e .` in a virtual
environment). Update it with `git pull`; `nerd upgrade` leaves a checkout
alone.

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
? Your full name (as labmates know you) Jay Bee Ell
? Your NetID abc123
Found the lab folder in your Dropbox: /Users/jbe/LucksLab Dropbox/LucksLab/DataDrop/nerd_main
? Lab folder (the shared Dropbox folder with lab.toml; empty to skip) /Users/jbe/LucksLab Dropbox/LucksLab/DataDrop/nerd_main
Joining Lucks Lab: the quest executor (account b1044, partition buyin); a registry of ...
? Do you run jobs on Quest? Yes

Quest: nerd sends long jobs to Quest over SSH, as you, with your own ssh. It never asks for or stores your password.
No Host in /Users/jbe/.ssh/config reaches login.quest.northwestern.edu. nerd can add this one:

Host quest
    HostName login.quest.northwestern.edu
    User abc123
    ServerAliveInterval 60
    ServerAliveCountMax 3
    ControlMaster auto
    ControlPath ~/.ssh/nerd-%C
    ControlPersist 15m

It holds no password. You log in yourself, once; ControlMaster then reuses that login for 15 minutes, so nerd's own connections need no password.
? Add this block to /Users/jbe/.ssh/config? Yes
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

Saved to /Users/jbe/.config/nerd/config.toml.
  You: Jay Bee Ell (abc123)
  Lab: Lucks Lab (/Users/jbe/LucksLab Dropbox/LucksLab/DataDrop/nerd_main)
  Jobs: connected to quest; sbatch, squeue, sacct and scancel are available
  Folders: /scratch/abc123/nerd-runs exists and is writable; ...
  Containers: the ShapeMapper image is not prepared yet (hint: Run `nerd image prepare shapemapper CONFIG --profile quest` once (a large download).)
next: nerd experiment new PATH
```

The ShapeMapper image is prepared with your first experiment (step 2 of
[Starting a new experiment](quest-new-experiment.md)). In the Lucks Lab there
is nothing to prepare: `lab.toml` points every run at the lab's shared copy
(see [The executor](#the-executor)), and this line reads `the ShapeMapper
image ... is readable`.

What each question does:

- **Lab folder.** The lab's shared folder in Dropbox, with `lab.toml`:
  `LucksLab/DataDrop/nerd_main` inside your Dropbox folder. When Dropbox
  syncs it, nerd finds it and offers it; press Enter. It brings the Quest
  allocation, analysis defaults, QC thresholds and the registry of
  constructs, buffers and probes. Leave it empty to skip (a lab is optional;
  see step 4).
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
- **ShapeMapper image.** Asked only when the lab's `lab.toml` (and the
  experiment) set no `container_sif`, so it is not in the transcript above.
  Press Enter for the Lucks Lab's shared image,
  `/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif`
  (see [The executor](#the-executor)); clear the line to have nerd pull an
  image into your container folder instead. It goes in the shared
  `lab.toml`, so nerd asks before writing it.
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
nerd setup --name "Jay Bee Ell" --netid abc123 --lab "$HOME/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"
nerd executor add quest --preset quest --netid abc123 --ssh-host quest --no-input
```

## 4. Join the lab

If you skipped the lab folder in `nerd setup`, join it now:

```bash
nerd lab join
```

The Lucks Lab folder is `LucksLab/DataDrop/nerd_main` inside your Dropbox
folder (usually `~/LucksLab Dropbox`). nerd finds it there; if it does not,
check that Dropbox syncs `LucksLab/DataDrop`, or give the folder:
`nerd lab join "$HOME/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"`.

If the lab defines the Quest executor and you have not answered the Quest
questions yet, run `nerd executor add quest`: it asks only for your own
part (SSH alias, connection test, folders) and never changes the lab.

A lab is optional: the probes `dms` and `etoh` are built in. Without a lab,
the Quest settings go into each experiment (see
[Starting a new experiment](quest-new-experiment.md)). A lab maintainer creates
the lab once with `nerd lab init PATH --name "Lucks Lab"` (see
[lab](../cli/lab.md)).

## 5. Check the web app

```bash
nerd ui
```

`nerd ui` starts a small server on your Mac and opens the web app at
`http://127.0.0.1:8424/`. The server runs only on your Mac, as you; other
computers cannot reach it. Its Home page lists the experiments you have
opened; it is empty until you make your first experiment. Stop the server with
Ctrl-C in its Terminal window.

In the web app:

- your name in the lower left opens a menu with **Settings**, which lists
  every step default and Quest setting and where each one comes from (the
  same as `nerd defaults show` and `nerd executor show quest`);
- **Settings › Test Quest** runs the same connection check as
  `nerd executor test quest`.

If the port is busy, choose another with `nerd ui --port 8431`.

Setup is done. Next: [Starting a new experiment](quest-new-experiment.md).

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
container_sif = "/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif"
```

`container_sif` is the lab's shared ShapeMapper image on Quest: the official
ShapeMapper2 v2.3 release, unmodified, with its own Bowtie2 and BBMerge, so its
results match the native install in `/projects/b1044/Software/shapemapper2-2.3`
file for file. Anyone in the `b1044` group can read it, so nobody needs
registry access or a copy of their own. Each run records the file and its
SHA-256 (`.nerd-container-provenance.json` and `core_container_provenance`).
The image is for use inside the lab only (see
`containers/shapemapper2/COMPLIANCE.md`).

To rebuild it (no root needed), on a Quest login node:

```bash
module load singularityce/4.3.1-gcc-8.5.0
containers/shapemapper2/build-reference-sif.sh /scratch/$USER/shapemapper2-v2.3-release.sif
```

then copy the file into `/projects/b1044/Software/nerd-containers/shapemapper2/`
under a new name (read-only), update the `README.txt` there, and change this
line. Leave the old file for the runs that recorded it.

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

## Troubleshooting

### nerd cannot connect to Quest

`nerd executor test quest` (or **Test Quest** in the web app) says `cannot
connect`. nerd never types a password, so log in once yourself, in another
Terminal window:

```bash
ssh quest
```

then test again. If `ssh quest` itself fails, try the full address,
`ssh abc123@login.quest.northwestern.edu`, and check that the NetID is
lowercase and the `Host quest` block is in `~/.ssh/config`.
`nerd executor show quest` shows which alias nerd uses and where it was set.
For account or password problems, contact Quest support at
`quest-help@northwestern.edu`.

### nerd asks for the Quest password repeatedly

nerd itself never asks; your `ssh` does. Check that the `ControlMaster`,
`ControlPath` and `ControlPersist` lines are in the `Host` block. A new login
after the 15-minute reuse period is expected.

### Singularity is not found

`nerd executor test quest` fails on `runtime`. Run `nerd executor add quest`
again: it lists the modules Quest has now. Or set one yourself, for one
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
