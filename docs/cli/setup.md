# setup, projects, and where settings come from

These commands manage **your** settings (the user config) and your projects.
For the shared lab folder see [lab](lab.md); for how the three levels combine
see [Projects and configuration](../guides/projects-and-config.md#three-levels-of-settings).

None of these commands prompts. Each takes flags and `--json` (only JSON on
standard output; on failure, `{"status": "failed", "error": ..., "hint": ...}`
and exit code 1). Errors are one line plus a hint.

## `nerd setup`

```bash
nerd setup --name "Ada Lovelace" --netid abc123
nerd setup --name "Ada Lovelace" --netid abc123 --lab ~/Dropbox/LucksLab/nerd-lab
```

| Option | Meaning |
|---|---|
| `--name NAME` | Your full name, as labmates know you. Required. |
| `--netid NETID` | Your NetID, lower case (`abc123`). Required. It fills `{user}` in executor paths and is recorded as the owner of projects you create and as `added_by` on registry entries. |
| `--lab PATH` | Also join this lab folder (the same as `nerd lab join PATH`). Optional. |
| `--json` | Write only JSON to stdout. |

Run it once per computer; run it again to change your name or NetID. It
rewrites only `[user]` (and `[lab]` with `--lab`) and keeps everything else in
the file. When you have joined a lab, it also adds you to the lab's
`registry/people/`.

A lab is optional. nerd ships the probes `dms` and `etoh` as built-in
registry entries, so after `nerd setup` you can create a project and import
a sample sheet that uses them without joining a lab. `nerd run create` uses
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
name = "Ada Lovelace"
netid = "abc123"

[lab]
path = "/Users/ada/Dropbox/LucksLab/nerd-lab"

# Your personal fields for an executor the lab or project defines.
[executors.quest]
host = "quest-nerd"            # your OpenSSH Host alias, when it is not "quest"
# netid = "abc123"             # only when your login on this cluster differs from [user].netid
# remote_base_dir = "/scratch/abc123/nerd-runs"
# container_cache_dir = "/scratch/abc123/nerd-container-cache"
# account = "b1044"

[executors.quest.resources]
memory = "64G"

# Maintained by `nerd project new|open`; newest first, at most 20.
[[recent_projects]]
path = "/Users/ada/work/EKC.07.00.000"
name = "EKC.07.00.000"
project_uuid = "prj_0193a5c2e1f07c3a9b5d2e4f6a8b0c1d"
opened_at = "2026-12-05T15:04:05Z"
```

| Table | Keys |
|---|---|
| `[user]` | `name`, `netid` |
| `[lab]` | `path` (a relative path is relative to this file) |
| `[executors.NAME]` | `host`, `netid`, `remote_base_dir`, `container_cache_dir`, `account`, `resources` (`account`, `partition`, `qos`, `constraint`, `time`, `cpus`, `memory`) |
| `[[recent_projects]]` | `path`, `name`, `project_uuid`, `opened_at` |

Keys are strict: an unknown key is an error with a did-you-mean, and a key
that belongs in another file says so (`partition` is shared by the lab; `qc`
and `defaults` belong in `lab.toml` or `project.toml`). Credentials are
rejected everywhere: SSH logins stay in `~/.ssh/config` and `ssh-agent`.

An `[executors.NAME]` entry sets your fields of an executor that the lab or
the project defines; on its own it defines nothing (`nerd executor show`
notes such entries). Your values beat the project's, so they also apply in a
labmate's project that has its own literal `host` or `/scratch` folders,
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

## Projects

### `nerd project new PATH` (= `nerd init`)

```bash
nerd project new EKC.07.00.000
nerd project new analysis-root --name test --existing --json
```

The same command as `nerd init`, with the same options (`--name`,
`--existing`, `--output-dir`, `--json`). It writes `.nerd/project.toml` with
`owner` (your NetID, or your computer login when you have not run
`nerd setup`) and `project_uuid` (a global `prj_...` ID), the output folder,
`AGENTS.md`, and the empty inputs store (`.nerd/inputs.sqlite`), then lists
the project first in your recent projects. The owner is the one person who
imports inputs into the project; everyone's results go to their own file
under `.nerd/results/` (see [Stores, status and queries](db-and-query.md)). Settings are read before anything is written, so a
broken user config or lab stops it with nothing created.

### `nerd project open [PATH]`

Checks that a project loads (with your user config and lab), lists it first
in your recent projects, and prints its name, owner, ID, root, inputs store,
output folder, number of results files, default executor, executors and lab.
`PATH` defaults to the current directory and may be the project root or its
`.nerd/project.toml`. For a 0.2 project (one with `.nerd/nerd.sqlite`) it
reports `inputs_store_exists: no`, and every command that reads or writes the
stores refuses the project with a hint: nerd 0.3 has no migration, so create
a new project and import its inputs again.

### `nerd project list`

Your recent projects, newest first. A project whose folder no longer exists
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

Sources, most specific first: `flag`, `env`, `project`, `user`, `lab`,
`preset` (and `ssh` for a `{user}` read from `ssh -G`), except that `user`
comes before `project` for the executor fields the user config may set.
Keys are dotted:
`user.netid`, `lab.path`, `lab.name`, `project.owner`,
`executors.NAME.FIELD` (`executors.quest.resources.cpus`),
`qc.WORKFLOW.CHECK.LEVEL`, `defaults.WORKFLOW.KEY...`. An unknown key is an
error with a did-you-mean; a key that names a table lists its keys.

| Option | Meaning |
|---|---|
| `--project PATH` | Use this project instead of the one around the working directory. |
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
