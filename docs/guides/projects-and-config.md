# Projects and analysis configuration

NERD separates stable context from scientific analysis choices:

- **Settings** say who you are, where heavy jobs run, and which defaults and
  QC thresholds apply. They live at three levels: the lab, you, and the
  project.
- **YAML** plus referenced CSV/TSV sheets says **what scientific analysis
  runs**.

Samples, reaction selections, fit parameters, outliers, run labels, and
credentials never belong in a settings file.

## Three levels of settings

| Level | File | Holds | Written by |
|---|---|---|---|
| Lab | `<lab folder>/lab.toml` (a folder everyone syncs, e.g. in Dropbox) | shared executor fields (cluster type, Slurm account and partition, module lines, resources, container runtime), `[defaults.<workflow>]`, `[qc.<workflow>.<check>]` thresholds; plus the `registry/` and `saved/` folders | `nerd lab init`, then by hand |
| User | `$NERD_CONFIG`, else `$XDG_CONFIG_HOME/nerd/config.toml`, else `~/.config/nerd/config.toml` | your name and NetID, the lab you joined, your personal executor fields (SSH alias, your own `/scratch` folders), recent projects | `nerd setup`, `nerd lab join`, `nerd project new/open` |
| Project | `<project>/.nerd/project.toml` | name, owner, project ID, database and output paths, project-only overrides | `nerd project new` (= `nerd init`) |

**Precedence, most specific first:** command-line flag, environment
variable, project, user, lab, packaged preset. The exception is the executor
fields that are yours (`host`, `netid`, `remote_base_dir`,
`container_cache_dir`, `account`, `resources`): for those your user config
comes before the project (flag, environment, user, project, lab, preset), so
your SSH alias, `/scratch` and allocation apply in any project you open,
including a labmate's. Ask nerd where any value came from:

```bash
nerd config where executors.quest.remote_base_dir
nerd config where qc.mut_count.read_depth_median.warn
nerd executor show quest
```

Each prints the value, its source (`flag`, `env`, `project`, `user`, `lab`
or `preset`) and file, and the lower layers it overrode. Add `--json` for
scripts.

How each kind of setting combines:

- **Executors merge field by field.** `executors.quest.host` can come from
  your user config while `executors.quest.account` comes from the lab.
  `resources` (and `env`) merge key by key. An executor exists when the
  project or the lab defines it; an entry in your user config only sets your
  personal fields of one of those.
- **QC thresholds replace per check.** The lab's thresholds apply when the
  project sets none. A project's `[qc.mut_count.read_depth_median]` replaces
  the lab's whole entry for that check (both `warn` and `fail`); the lab's
  other checks still apply. A `qc:` block in the analysis YAML then merges
  level by level on top, as before.
- **Defaults merge key by key.** `[defaults.<workflow>]` from the lab, then
  the project, is merged under the workflow block of each analysis YAML for
  that workflow; the YAML wins. Defaults are checked against the workflow
  spec when loaded, are part of the scientific cache identity (as written),
  and never add a workflow section to a config for another workflow.
- Everything else: the most specific layer that sets a key wins.

## Set up once per computer

```bash
nerd setup --name "Ada Lovelace" --netid abc123
nerd lab join ~/Dropbox/LucksLab/nerd-lab
```

`nerd setup` writes `[user]` to your user config (pass `--lab PATH` to join a
lab at the same time). `nerd lab join` checks that the folder has a valid
`lab.toml`, records it, and adds you to the lab's `registry/people/`. Neither
command prompts. See [setup](../cli/setup.md) and [lab](../cli/lab.md).

nerd works without either: a missing user config is empty, and with no lab
joined the lab layer is empty. When the joined lab folder is missing or
cannot be read (Dropbox has not synced it yet), loading a project prints one
warning naming the path and goes on without the lab's executors, defaults
and QC thresholds. A `lab.toml` that is there but invalid is an error.

## Create a project

Project names may be any non-empty string. NERD uses the directory basename by
default, so informal names such as `test` work without additional options.
Lucks Lab members are encouraged to use uppercase three-letter researcher
initials and exact numeric groups: `XXX.00.00.000`.

```bash
nerd project new EKC.07.00.000
cd EKC.07.00.000
```

`nerd project new` and `nerd init` are the same command, with the same
options. Use `--name` to override the directory basename. For example:

```bash
nerd init analysis-root --name test --existing
```

`--existing` permits adding NERD assets to a non-empty directory but never
permits overwriting an existing project. Creating a project writes only:

- `.nerd/project.toml`, with `owner` (your NetID from `nerd setup`, or your
  computer login when you have not run it) and `project_uuid` (a global
  `prj_...` ID);
- the configured output directory;
- `AGENTS.md`, when there is none; and
- the initialized controller database.

It also lists the project first in your recent projects. Settings are read
before anything is written, so a broken user config or lab stops creation
with nothing left behind. Use `--json` for a machine-readable result.

```bash
nerd project list          # recent projects, newest first; missing folders are flagged
nerd project open PATH     # check a project, list it first, and summarize it
```

## Project file schema

The generated file is intentionally small:

```toml
[project]
name = "EKC.07.00.000"
owner = "abc123"
project_uuid = "prj_0193a5c2e1f07c3a9b5d2e4f6a8b0c1d"
default_executor = "local"

[paths]
database = ".nerd/nerd.sqlite"
output = "outputs"

[executors.local]
type = "local"
```

Projects created before 0.3 have no `owner` or `project_uuid`; they load and
run as before. The project file may also hold `[containers]`, project-only
`[qc.<workflow>.<check>]` thresholds and `[defaults.<workflow>]` tables.
Ordinary commands never rewrite it.

## Executors: shared and personal fields

An executor's fields split by who knows them:

- **Shared** (the lab, or a project): `type`, `preset`, `account`,
  `partition`, `qos`, `constraint`, `time`, `preamble`, `resources`,
  `container_runtime`, `container_sif`, `env`, `stage_out`,
  `shared_filesystem`, `ssh_options`, `port`.
- **Personal** (your user config): `host` (your SSH alias), `netid`,
  `remote_base_dir`, `container_cache_dir`, and optionally `account` and
  `resources`.

`remote_base_dir`, `container_cache_dir` and `host` may also be set once for
everyone in `lab.toml`. Write `{user}` where a path needs each person's NetID;
nerd fills it in itself (remote paths are shell-quoted, so `$USER` would never
expand). `{user}` comes from, in order: your user config's
`[executors.NAME].netid`, its `[user].netid`, then the `User` that
`ssh -G HOST` reports. A lab's Quest executor can then be:

```toml
# lab.toml
[executors.quest]
preset = "quest"
account = "b1044"
partition = "buyin"
```

The packaged `quest` preset fills in the rest: `type = "ssh_slurm"`,
`host = "quest"`, `remote_base_dir = "/scratch/{user}/nerd-runs"`,
`container_runtime = "singularity"`,
`container_cache_dir = "/scratch/{user}/nerd-container-cache"`, and the
Singularity module line. A preset applies only when a layer names it. If your
SSH alias is not `quest`, say so in your user config:

```toml
# ~/.config/nerd/config.toml
[executors.quest]
host = "quest-nerd"
```

The executor name (`quest` above) is the stable name saved with samples and
shared by the project. The SSH alias can differ from one computer to another.
Besides the user config, a computer can override it with an environment
variable, which wins over every file: convert the executor name to uppercase
and replace punctuation with underscores.

```bash
export NERD_SSH_HOST_QUEST=quest-login
nerd webui create
```

That computer will use `ssh quest-login` everywhere the `quest` executor is
used, including remote FASTQ listing and later analysis runs. A generic
`NERD_SSH_HOST` override is also available when a project has only one remote
executor; the profile-specific variable takes precedence when both are set.

Projects written before 0.3 may define an executor completely, with literal
personal values:

```toml
[executors.quest]
type = "ssh_slurm"
host = "quest"  # an OpenSSH Host alias in ~/.ssh/config
remote_base_dir = "/scratch/abc123/nerd-runs"
```

These keep working, and nobody needs to edit them: personal fields in your
user config beat the project's, so when you open a labmate's project your
`[executors.quest]` `host`, `remote_base_dir` and `container_cache_dir` are
used instead of theirs (`nerd executor show quest` shows each field's
source). Fields your user config does not set keep the project's values.
Replacing a literal NetID with `{user}`, or removing the personal keys, makes
the project work for people who have no user config yet.

Each `ssh_slurm` executor is also a FASTQ-location choice in the sample
helper, for FASTQs already stored on Quest or another HPC. Test each alias
first with
`ssh -o BatchMode=yes -o RemoteCommand=none -T quest hostname` (substitute the
alias). The
sample helper does not store passwords or key paths; authentication remains in
OpenSSH and `ssh-agent`. Restart/reconnect the helper after changing
settings so the new location appears in the dropdown.

NERD makes every SSH and rsync connection non-interactive: it disables remote
commands configured by an interactive alias, does not allocate a terminal, and
fails instead of displaying an authentication prompt. Therefore the executor
does not need `ssh_options` for `BatchMode` or `RequestTTY`. Authentication must
already work through `ssh-agent`, an unlocked key, or a reusable SSH control
connection.

Paths in `project.toml` are resolved relative to the project root; paths in
`lab.toml` defaults relative to the lab folder. Executor profiles may use
`local`, `slurm`, or `ssh_slurm`. SSH credentials and private keys are
rejected in every settings file; use OpenSSH configuration and `ssh-agent`.
Stable container runtime/cache options may be placed in `[containers]`, but
scientific tool choices that affect a run should stay in YAML (or
`[defaults]`) so provenance remains explicit.

`--project` accepts either the project root or the direct
`.nerd/project.toml` path.

## Discovery and precedence

Database context resolves in this order:

1. explicit `--db` or `--project`;
2. the project that contains the config file, when the command takes one;
3. the nearest `.nerd/project.toml` from the current directory or its parents;
4. `NERD_PROJECT`, then `NERD_DB`;
5. otherwise, an actionable error. `nerd run` outside a project fails with
   "No nerd project found for CONFIG; run `nerd init` or pass --db."

A config inside one project run from a directory inside another project is an
error; pass `--project` to choose. A loose `nerd.sqlite` in the current
directory or its parents is no longer picked up, and runs no longer create
`<output_dir>/nerd.sqlite`. Read-only
commands such as `task list`, `task show`, `task logs`, `db path`, `config
validate`, and `config show` do not create databases or output directories.

Because discovery starts at the current directory, synchronous runs, detached
runs, task inspection, logs, and collection all reach the same controller
database from nested directories.

## YAML paths and merge behavior

A relative path resolves against the directory of the file it is written in:
the analysis YAML for config values, and the CSV sheet for values inside a
sheet (`fq_dir`, `nt_info`). There is no other base: not the working
directory, the output directory, or `search_roots` (which is rejected). When a
path does not exist, the error names the value as written, the file it came
from, and the absolute path nerd tried. Explicit CLI paths keep their normal
caller-supplied meaning.

Configuration resolves as:

1. stable settings from the lab, your user config and `project.toml`, merged
   as described in [Three levels of settings](#three-levels-of-settings);
2. analysis YAML overrides;
3. explicit CLI overrides such as `--profile`.

The inherited keys are `run.output_dir`, `run.executor`, named `executors`,
stable `containers` settings, `qc` thresholds, and the `[defaults]` block for
the workflow the YAML selects. YAML cannot redefine project identity. A YAML
executor profile with the same name overrides that inherited executor field by
field, and an explicit `--profile` selects the final executor.

Project identity, root, and database location are excluded from the scientific
config hash, so moving a project does not cause arbitrary cache misses. The
selected effective executor profile, `[defaults]` and container runtime
settings remain in the hash/provenance inputs, except the executor fields a
person sets for themselves (`host`, `netid`, `remote_base_dir`,
`container_cache_dir`, `account`, `resources`, and the
`NERD_SSH_HOST_<NAME>` alias): they say where and on whose allocation a job
runs, not what it computes, so two people running the same analysis get the
same cache key. QC thresholds are not part of the hash either: they judge
results without changing them. Detached
submission writes a fully resolved YAML snapshot into the run directory, so
retry and collection do not depend on the original working directory.

## Validate, inspect, and generate configs

```bash
nerd config validate configs/create.yaml
nerd config show configs/create.yaml --resolved
nerd config show configs/create.yaml --resolved --json
nerd config init mut_count --output configs/mut_count.yaml
```

Validation checks the root shape, known sections and keys, workflow selection,
run label, executor references, bundled plugin/engine names, and direct input
paths where appropriate. Unknown keys include a likely correction when one is
available. Resolved output reports project ID/root, database, output directory,
config base, workflow and run label, executor, plugin/engine, resolved inputs,
authored values, and inherited defaults. Secret-shaped values are redacted.

`nerd config init create` also produces a companion CSV because repeated sample
records are clearer in a sheet than as hundreds of YAML entries. Other starter
configs keep scientific selections and model parameters in YAML. Templates do
not invent credentials or cluster allocations.

## Use the web interface

Install the optional web UI dependencies, then launch the helper anywhere
inside an initialized project:

```bash
pip install -e ".[webui]"
nerd webui create
```

The Web UI has four focused workspaces:

```bash
nerd webui create  # build sample sheets and create configurations
nerd webui edit    # correct supported existing database metadata
nerd webui view    # browse metadata without allowing database writes
nerd webui analyze # compare modification rates and inspect time courses
```

Each workspace has its own default local address, so they can run at the same
time: analyze uses port 8420, create 8421, edit 8422, and view 8423. Pass
`--port PORT` to any command when you need a different address.

Add `--project PATH` to any command when launching outside the project. Each
workspace reads the database and output directory from `.nerd/project.toml` and
opens already connected. Create mode writes generated configs under `configs/`.
Those configs inherit project output and executor defaults rather than copying
them into YAML. The displayed `nerd run create` commands retain the selected
project and any explicit database override.

Edit mode currently supports ID-preserving construct `base_region` corrections
and records changes in `.nerd/maintenance.jsonl`. Construct sequences are shown
read-only because changing a referenced biological sequence requires creating a
new construct revision. View and Analyze modes are read-only at both the
interface and API layers. Analyze mode compares up to three ShapeMapper runs in
a scrollable nucleotide bar plot and shows one to three reaction-group time
courses with optional stored kinetic fits.

Draft sample-sheet state is stored in `.nerd/sample-draft.json`. Existing
`.nerd_sample_draft.json` files are still loaded so an in-progress legacy draft
is not lost during migration. A folder without `project.toml` can still be
opened explicitly as a legacy project; it continues to use its existing
`nerd.sqlite` context.

## Migrating an existing project

Existing configs remain supported. To adopt project discovery without changing
scientific YAML:

1. run `nerd init PATH --name EKC.07.00.000 --existing`;
2. if preserving an existing database, edit `paths.database` once to point to
   it relative to the project root;
3. optionally move stable output/executor defaults from YAML into
   `project.toml`, and shared executor fields into the lab's `lab.toml`; and
4. run `nerd config show FILE --resolved` and `nerd executor show NAME` to
   verify the result.

Explicit `--db`, config-driven `run.output_dir`, and legacy `run.backend` remain
compatible. Direct scientific input flags are intentionally deferred: the
current run interface consumes a validated YAML file, and adding broad flag
parsing would duplicate task-specific normalization.
