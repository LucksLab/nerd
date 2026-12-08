# Set up

Set up **once per computer**. This page is for a Mac user with access to
Northwestern's Quest who uses the Lucks Lab Quest allocation
(`account: b1044`, `partition: buyin`). You run nerd on your Mac; nerd sends
the slow ShapeMapper work to Quest, checks on it, and brings the results
back. You do not need ShapeMapper, Docker or Singularity on your Mac.

To run nerd on a Quest login node instead, see
[On a Quest login node](#on-a-quest-login-node).

Most people set up in the web app: install nerd, start it, and its first-run
screens ask what `nerd setup` asks in the Terminal. The Terminal works just as
well; see [Set up in the Terminal instead](#set-up-in-the-terminal-instead).

The whole setup, in order:

```bash
curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
nerd ui                                        # opens the first-run screens
```

Then, in the web app: **Who you are**, **Join the lab**, **Quest connection**
(an SSH alias, one login in the Terminal, a connection test) and the final
checks.

You need your Northwestern NetID and password (and Duo) and the Terminal
application (`Applications > Utilities > Terminal`). You do not need Python,
git or a virtual environment: the installer brings its own.

## 1. Install nerd

```bash
curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
```

It asks nothing and takes about a minute. It installs
[uv](https://docs.astral.sh/uv/) if your Mac does not have it, then nerd with
its own copy of Python, kept apart from any other Python on your Mac. The
`nerd` command goes in `~/.local/bin`, and the installer ends with
`next: nerd ui`. Open a new Terminal window (new windows find
`~/.local/bin`) and check it:

```bash
nerd --version
```

The web app is part of the install; there is no environment to activate.
`nerd upgrade` installs a newer release later; see
[Installing and `nerd upgrade`](../cli/setup.md#installing-and-nerd-upgrade)
for pinning a release, uninstalling and working from a git checkout.

## 2. Start the web app

```bash
nerd ui
```

`nerd ui` starts a small server on your Mac and opens the web app at
`http://127.0.0.1:8424/`. Only your Mac can reach it. The first time, before
nerd knows who you are, it opens the first-run screens (later: the menu
under your name › **First-run setup**). Keep the Terminal window open while
you use the web app; Ctrl-C stops it. If the port is busy, use
`nerd ui --port 8431`.

## 3. Who you are

Your full name, as labmates know you, and your lowercase NetID. They mark
every result you make, and the NetID fills `{user}` in Quest paths such as
`/scratch/{user}/nerd-runs`. **Continue** saves them to your user config
(`~/.config/nerd/config.toml`), as `nerd setup --name --netid` does.

## 4. Join the lab

The lab's shared folder in Dropbox, with `lab.toml`:
`LucksLab/DataDrop/nerd_main` inside your Dropbox folder. When Dropbox syncs
it, nerd finds it and fills it in; otherwise **Choose…** it. Joining brings
the Quest allocation (`account: b1044`, `partition: buyin`), the ShapeMapper
image, analysis defaults, QC thresholds and the registry of constructs,
buffers, sequencing runs and probes. If nerd does not find the folder, check
that Dropbox syncs `LucksLab/DataDrop`.

A lab is optional: the probes `dms` and `etoh` are built in, and without a
lab the Quest settings go into each experiment. A lab maintainer creates the
lab once with `nerd lab init PATH --name "Lucks Lab"` (see [lab](../cli/lab.md)).

## 5. Connect to Quest

nerd sends long jobs to Quest over SSH, as you, with your Mac's own `ssh`. It
never asks for or stores your password. The **Quest connection** screen has
three parts; do them in order.

1. **An SSH alias for Quest.** If a `Host` in `~/.ssh/config` already reaches
   `login.quest.northwestern.edu`, nerd lists it. Otherwise it shows the block
   it would add and adds it when you click **Add it to ~/.ssh/config**:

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

    It holds no password. The `ControlMaster` lines let one login cover every
    nerd connection for 15 minutes.

2. **Log in once, in the Terminal.** Open a Terminal window and run the
   command the screen shows (**Copy** copies it):

    ```bash
    ssh quest
    ```

    The first time, it asks whether you trust the Quest computer: compare the
    message with Northwestern's
    [Quest login instructions](https://rcdsdocs.it.northwestern.edu/systems/quest/user-guide/login/login-quest.html),
    then enter `yes`. Enter your password (it does not appear while you type)
    and approve the Duo request. Leave that window open (or `exit`; the login
    stays usable for 15 minutes).

3. **Check the connection.** Click **Test connection**. It saves your alias
   (and, when the lab does not define Quest yet, adds it to the lab after you
   confirm) and checks that nerd reaches Quest without a prompt. You should
   see **Connected to quest as abc123**. Otherwise:

    - *could not connect without a prompt*: the login from step 2 is missing
      or older than 15 minutes. Run `ssh quest` again, then test again.
    - *connected, but cannot list /scratch/abc123/nerd-runs*: your folders
      on Quest are not there yet. Click **Create them (mkdir -p)**; nerd makes
      `/scratch/abc123/nerd-runs` (task work) and
      `/scratch/abc123/nerd-container-cache` (container images) and tests
      again. Quest's `/scratch` is not backed up and removes files after 30
      days without use; nerd copies the results back to your Mac.

Do not skip the test: until it passes, nerd cannot send jobs to Quest.

## 6. The checks

**Continue** shows **You're set** with the checks `nerd setup` ends with,
one line each: you, the lab, the jobs (SSH and the Slurm commands `sbatch`,
`squeue`, `sacct`, `scancel`), your folders on Quest, and the ShapeMapper
image. Each should have a green mark; a red one says what to fix. **Check
again** runs them again.

You can run the same checks any time: **Settings** (the menu under your name)
› **Quest** › **Test connection** for a quick test, or **Full check** for all of
them (`nerd executor test quest` in the Terminal).

The web app keeps the lab's values for the per-job CPUs, memory and time
limit, the Singularity module and the folder locations. Change them in
**Settings**, or answer `nerd setup`'s questions for them in the Terminal.

Setup is done. Next: [Import samples](import-samples.md).

## Set up in the Terminal instead

Everything above also works in the Terminal, for those who prefer it or who
set up with an assistant such as Claude Code. `nerd setup` asks the same
questions, plus the per-job resources, the Singularity module and the folder
locations; then check the connection with `nerd executor test quest`.

```bash
nerd setup                                     # you, the lab, Quest
nerd lab join                                  # only if you skipped the lab in setup
nerd executor test quest                       # SSH, Slurm, folders, Singularity, the image
```

Press Enter to keep the value shown in a question; Ctrl-C stops at any
point. A session looks like this:

```bash
nerd setup
```

Press Enter to keep the value shown in a question; Ctrl-C stops at any
point. A session looks like this:

```text
nerd setup: who you are, your lab, and Quest. Press Enter to keep a shown value.

You
? Your full name (as labmates know you) Jay Bee Ell
? Your NetID abc123

Lab
  The lab's shared Dropbox folder, with lab.toml. Leave it empty to skip.
  Found it in your Dropbox.
? Lab folder ~/LucksLab Dropbox/LucksLab/DataDrop/nerd_main
  Joining Lucks Lab: the quest executor (account b1044, partition buyin); a registry of ...

Quest
? Do you run jobs on Quest? Yes

Quest login
  nerd sends long jobs to Quest over SSH, as you, with your own ssh. It never asks for or
  stores your password.
  No Host in ~/.ssh/config reaches login.quest.northwestern.edu. nerd can add this one:

    Host quest
        HostName login.quest.northwestern.edu
        User abc123
        ServerAliveInterval 60
        ServerAliveCountMax 3
        ControlMaster auto
        ControlPath ~/.ssh/nerd-%C
        ControlPersist 15m

  It holds no password. You log in yourself, once; ControlMaster then reuses that login for
  15 minutes, so nerd's own connections need no password.
? Add this block to ~/.ssh/config? Yes
  Added Host quest to ~/.ssh/config.
  nerd could not connect to quest without a prompt: abc123@login.quest.northwestern.edu: Permission denied (...)
  Open another Terminal window and run `ssh quest` once: log in with your password (and Duo). ...
? Try the connection again? Yes
  nerd connected to quest.

Quest jobs
? Use the allocation account b1044, partition buyin? Yes
? CPUs per job 8
? Memory per job (e.g. 32G) 32G
? Time limit per job (HH:MM:SS) 04:00:00

ShapeMapper on Quest
  quest has 3 Singularity modules; the newest is shown.
? Singularity module to load before each job singularityce/4.3.1-gcc-8.5.0

Folders on Quest
  nerd keeps each task's work in one folder on Quest, and the ShapeMapper image in another.
  /scratch is not backed up; nerd copies results back.
? Folder for task work on Quest /scratch/abc123/nerd-runs
? Folder for container images on Quest /scratch/abc123/nerd-container-cache
? Create these folders on Quest now (mkdir -p)? Yes
  Created (or found) /scratch/abc123/nerd-runs, /scratch/abc123/nerd-container-cache on quest.

Done
  Saved to ~/.config/nerd/config.toml.
  You: Jay Bee Ell (abc123)
  Lab: Lucks Lab (/Users/jbe/LucksLab Dropbox/LucksLab/DataDrop/nerd_main)
  Jobs: connected to quest; sbatch, squeue, sacct and scancel are available
  Folders: /scratch/abc123/nerd-runs exists and is writable; ...
  Containers: the ShapeMapper image ... is readable

next: nerd experiment new PATH
```

What each question does:

- **Lab folder.** The lab's shared folder in Dropbox, with `lab.toml`:
  `LucksLab/DataDrop/nerd_main` inside your Dropbox folder. When Dropbox
  syncs it, nerd finds it and offers it. It brings the Quest allocation,
  analysis defaults, QC thresholds and the registry of constructs, buffers
  and probes. Leave it empty to skip, and join later with `nerd lab join`.
- **SSH alias.** nerd connects to Quest with your Mac's own `ssh`, through a
  `Host` alias in `~/.ssh/config`. If you already have one that reaches
  `login.quest.northwestern.edu`, nerd lists it; otherwise it shows the block
  above and adds it only when you say yes. The `ControlMaster` lines let one
  login (with your password and Duo) cover every nerd connection for 15
  minutes. Never put your password in `~/.ssh/config` or in a nerd file.
- **Connection test.** nerd runs `ssh -o BatchMode=yes quest true`, which
  fails rather than asks for a password. When it fails, run `ssh quest` in
  another Terminal window, log in, and answer yes to "Try the connection
  again?". You can also skip and run `nerd executor test quest` later.
- **Allocation and resources.** The lab's account and partition, and the
  CPUs, memory and time limit each job asks Slurm for. The starting values
  are fine for a first run.
- **Singularity module.** Singularity is how Quest runs the packaged
  ShapeMapper. nerd lists the modules Quest has and offers the newest.
  Choosing a different module than the lab's changes the shared `lab.toml`,
  so nerd asks before writing it (the default is no).
- **ShapeMapper image.** Asked only when the lab sets no `container_sif`, so
  it is not in the transcript above. Press Enter for the Lucks Lab's shared
  image (see [Executors](../cli/settings-files.md#the-lab-shapemapper-image)).
- **Scratch folders.** One folder for task work and one for container images,
  under `/scratch/abc123`. Quest's `/scratch` is not backed up and removes
  files after 30 days without use; nerd copies the results back to your Mac.

Your answers go to your user config (`~/.config/nerd/config.toml`). Nothing
in it is a password. Run `nerd setup` again at any time: it shows your saved
answers and asks whether to go through Quest again.

If you skipped the lab folder in `nerd setup`, join it with `nerd lab join`
(nerd looks for `LucksLab/DataDrop/nerd_main` in your Dropbox, or give it:
`nerd lab join "$HOME/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"`). If you
have not answered the Quest questions yet, `nerd executor add quest` asks
only for your own part (SSH alias, connection test, folders) and never
changes the lab.

**Check Quest.** Whichever way you set up, finish with:

```bash
nerd executor test quest
```

It checks the SSH connection, the Slurm commands, your scratch folders,
Singularity and the ShapeMapper image, one line each, and creates nothing on
Quest. It exits 0 when everything is OK, 3 with warnings and 1 when a check
fails; each warning or failure has a hint.

**With an assistant, or in a script**, `nerd setup` asks nothing when given
flags (or with `--no-input`), so an assistant can run it for you. Two things
stay yours: the `Host quest` block in `~/.ssh/config` (see
[Setting up the SSH alias by hand](#setting-up-the-ssh-alias-by-hand); the
web app or plain `nerd setup` adds it for you), and logging into Quest once
(`ssh quest`, with your password and Duo), which an assistant cannot answer.

```bash
nerd setup --name "Jay Bee Ell" --netid abc123 --lab "$HOME/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"
nerd executor add quest --preset quest --netid abc123 --ssh-host quest --no-input
ssh quest 'mkdir -p /scratch/$USER/nerd-runs /scratch/$USER/nerd-container-cache'
nerd executor test quest
```

`AGENTS.md` in the nerd repository (and in each experiment folder) tells an
assistant how to drive nerd.

## On a Quest login node

Instead of a Mac, you can run nerd on Quest itself, when your FASTQs are
already on Quest. nerd runs on the login node and submits ShapeMapper as a
Slurm job (never run ShapeMapper on a login node). There is no web app and no
lab folder (Quest has no Dropbox); the experiment's own settings name the
allocation.

1. **Install** in your Quest home directory, where scratch cleanup does not
   reach. Quest's own Python is too old, but the installer brings its own:

    ```bash
    curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh
    ```

    Log out and back in (or `source ~/.bashrc`), then `nerd --version`. An
    older nerd in a conda environment you activate comes first on your
    `PATH`; stop activating it.

2. **Say who you are and make the experiment.** Work under `/scratch` for a
   test, or a lab folder under `/projects/b1044` for anything you keep:

    ```bash
    nerd setup --name "Jay Bee Ell" --netid abc123
    mkdir -p /scratch/abc123/nerd-work/my-experiment/configs
    cd /scratch/abc123/nerd-work/my-experiment
    nerd experiment new . --name my-experiment --existing
    ```

3. **Find the Singularity module**: `module spider singularity`, then
   `module load` the name it shows and check `singularity --version`.

4. **Define a Slurm executor** in your mut_count config (or in
   `.nerd/experiment.toml`). `shared_filesystem: true` uses the FASTQs where
   they are instead of copying them:

    ```yaml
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
    ```

Then follow [Import samples](import-samples.md) (Terminal parts, with full
Quest paths such as `/projects/b1044/...` in `fq_dir`) and
[Count mutations › On a Quest login node](mut-count.md#on-a-quest-login-node).
Copy the results you keep out of `/scratch`.

## Setting up the SSH alias by hand

`nerd setup` writes this block to `~/.ssh/config` (the folder `~/.ssh`
should be `chmod 700` and the file `chmod 600`):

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

Any alias works (for example `quest-nerd`, when `quest` is taken); tell nerd
with `nerd executor add quest --ssh-host quest-nerd --no-input`. Test it the
way nerd uses it:

```bash
ssh -o BatchMode=yes -o RemoteCommand=none -T quest hostname
```

It should print the name of a Quest login node. Create the Quest folders
with `ssh quest 'mkdir -p /scratch/$USER/nerd-runs /scratch/$USER/nerd-container-cache'`.
What each executor field means and where it may be set is in
[Settings files and executors](../cli/settings-files.md#executors).

Problems connecting? See [Troubleshooting](../troubleshooting.md#connecting-to-quest).
