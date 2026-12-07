# Experiments and analysis configuration

NERD separates stable context from scientific analysis choices:

- **Settings** say who you are, where heavy jobs run, and which defaults and
  QC thresholds apply. They live at three levels: the lab, you, and the
  experiment.
- **YAML** plus referenced CSV/TSV sheets says **what scientific analysis
  runs**.

Samples, reaction selections, fit parameters, outliers, run labels, and
credentials never belong in a settings file.

## Three levels of settings

| Level | File | Holds | Written by |
|---|---|---|---|
| Lab | `<lab folder>/lab.toml` (a folder everyone syncs, e.g. in Dropbox) | shared executor fields (cluster type, Slurm account and partition, module lines, resources, container runtime), `[defaults.<workflow>]`, `[qc.<workflow>.<check>]` thresholds; plus the `registry/` and `saved/` folders | `nerd lab init`, then by hand |
| User | `$NERD_CONFIG`, else `$XDG_CONFIG_HOME/nerd/config.toml`, else `~/.config/nerd/config.toml` | your name and NetID, the lab you joined, your personal executor fields (SSH alias, your own `/scratch` folders), recent experiments | `nerd setup`, `nerd lab join`, `nerd experiment new/open` |
| Experiment | `<experiment>/.nerd/experiment.toml` | name, owner, experiment ID, output path, experiment-only overrides | `nerd experiment new` (= `nerd init`) |

**Precedence, most specific first:** command-line flag, environment
variable, experiment, user, lab, packaged preset. The exception is the executor
fields that are yours (`host`, `netid`, `remote_base_dir`,
`container_cache_dir`, `account`, `resources`): for those your user config
comes before the experiment (flag, environment, user, experiment, lab, preset), so
your SSH alias, `/scratch` and allocation apply in any experiment you open,
including a labmate's. Ask nerd where any value came from:

```bash
nerd config where executors.quest.remote_base_dir
nerd config where qc.mut_count.read_depth_median.warn
nerd executor show quest
```

Each prints the value, its source (`flag`, `env`, `experiment`, `user`, `lab`
or `preset`) and file, and the lower layers it overrode. Add `--json` for
scripts.

How each kind of setting combines:

- **Executors merge field by field.** `executors.quest.host` can come from
  your user config while `executors.quest.account` comes from the lab.
  `resources` (and `env`) merge key by key. An executor exists when the
  experiment or the lab defines it; an entry in your user config only sets your
  personal fields of one of those.
- **QC thresholds replace per check.** The lab's thresholds apply when the
  experiment sets none. An experiment's `[qc.mut_count.read_depth_median]` replaces
  the lab's whole entry for that check (both `warn` and `fail`); the lab's
  other checks still apply. A `qc:` block in the analysis YAML then merges
  level by level on top, as before.
- **Defaults merge key by key.** `[defaults.<workflow>]` from the lab, then
  the experiment, is merged under the workflow block of each analysis YAML for
  that workflow; the YAML wins. Defaults are checked against the workflow
  spec when loaded, are part of the scientific cache identity (as written),
  and never add a workflow section to a config for another workflow.
- Everything else: the most specific layer that sets a key wins.

## Set up once per computer

[Setting up nerd on a Mac for Quest](quest-setup.md) walks through it:
`nerd setup` writes `[user]` to your user config and can join a lab and add
the Quest executor; `nerd lab join` joins a lab later. See
[setup](../cli/setup.md) and [lab](../cli/lab.md) for every option.

nerd works without either: a missing user config is empty, and with no lab
joined the lab layer is empty. When the joined lab folder is missing or
cannot be read (Dropbox has not synced it yet), loading an experiment prints one
warning naming the path and goes on without the lab's executors, defaults
and QC thresholds. A `lab.toml` that is there but invalid is an error.

## Create an experiment

[Starting a new experiment](quest-new-experiment.md) walks through a first
experiment end to end; this section gives the details.

Experiment names may be any non-empty string. NERD uses the directory basename by
default, so informal names such as `test` work without additional options.
Lucks Lab members are encouraged to use uppercase three-letter researcher
initials and exact numeric groups: `XXX.00.00.000`.

```bash
nerd experiment new EKC.07.00.000
cd EKC.07.00.000
```

`nerd experiment new` and `nerd init` are the same command, with the same
options. Use `--name` to override the directory basename. For example:

```bash
nerd init analysis-root --name test --existing
```

`--existing` permits adding NERD assets to a non-empty directory but never
permits overwriting an existing experiment. Creating an experiment writes only:

- `.nerd/experiment.toml`, with `owner` (your NetID from `nerd setup`, or your
  computer login when you have not run it) and `experiment_id` (a global
  `exp_...` ID);
- the configured output directory;
- `AGENTS.md`, when there is none; and
- the empty inputs store, `.nerd/inputs.sqlite`.

The owner is the one person who imports inputs (`nerd create`). Everyone
who runs an analysis in the experiment, the owner included, gets their own
results file, `.nerd/results/<netid>.sqlite`, at their first run. See
[Stores, status and queries](../cli/db-and-query.md).

It also lists the experiment first in your recent experiments. Settings are read
before anything is written, so a broken user config or lab stops creation
with nothing left behind. Use `--json` for a machine-readable result.

```bash
nerd experiment list         # recent experiments, newest first; missing folders are flagged
nerd experiment open PATH    # check an experiment, list it first, and summarize it
```

## Experiment file schema

The generated file is intentionally small:

```toml
[experiment]
name = "EKC.07.00.000"
owner = "abc123"
experiment_id = "exp_0193a5c2e1f07c3a9b5d2e4f6a8b0c1d"
default_executor = "local"

[paths]
output = "outputs"

[executors.local]
type = "local"
```

The store files are always under `.nerd/`; there is no database path to set.
A `[paths].database` left from 0.2 is read only to find a 0.2 database to
refuse: nerd 0.3 does not read or migrate one, so re-create the experiment with
`nerd experiment new` and import its inputs again with `nerd create samples`. The
experiment file may also hold `[containers]`, experiment-only
`[qc.<workflow>.<check>]` thresholds and `[defaults.<workflow>]` tables.
Ordinary commands never rewrite it.

## Executors: shared and personal fields

An executor's fields split by who knows them:

- **Shared** (the lab, or an experiment): `type`, `preset`, `account`,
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
shared by the experiment. The SSH alias can differ from one computer to another.
Besides the user config, a computer can override it with an environment
variable, which wins over every file: convert the executor name to uppercase
and replace punctuation with underscores.

```bash
export NERD_SSH_HOST_QUEST=quest-login
nerd ui
```

That computer will use `ssh quest-login` everywhere the `quest` executor is
used, including remote FASTQ listing and later analysis runs. A generic
`NERD_SSH_HOST` override is also available when an experiment has only one remote
executor; the profile-specific variable takes precedence when both are set.

An experiment file may also define an executor completely, with literal
personal values, as 0.2 project files did:

```toml
[executors.quest]
type = "ssh_slurm"
host = "quest"  # an OpenSSH Host alias in ~/.ssh/config
remote_base_dir = "/scratch/abc123/nerd-runs"
```

These keep working, and nobody needs to edit them: personal fields in your
user config beat the experiment's, so when you open a labmate's experiment your
`[executors.quest]` `host`, `remote_base_dir` and `container_cache_dir` are
used instead of theirs (`nerd executor show quest` shows each field's
source). Fields your user config does not set keep the experiment's values.
Replacing a literal NetID with `{user}`, or removing the personal keys, makes
the experiment work for people who have no user config yet.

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

Paths in `experiment.toml` are resolved relative to the experiment root; paths in
`lab.toml` defaults relative to the lab folder. Executor profiles may use
`local`, `slurm`, or `ssh_slurm`. SSH credentials and private keys are
rejected in every settings file; use OpenSSH configuration and `ssh-agent`.
Stable container runtime/cache options may be placed in `[containers]`, but
scientific tool choices that affect a run should stay in YAML (or
`[defaults]`) so provenance remains explicit.

`--experiment` accepts either the experiment root or the direct
`.nerd/experiment.toml` path.

## Discovery and precedence

The experiment resolves in this order:

1. explicit `--experiment`;
2. the experiment that contains the config file, when the command takes one;
3. the nearest `.nerd/experiment.toml` from the current directory or its parents;
4. `NERD_EXPERIMENT`;
5. otherwise, an actionable error. `nerd run` outside an experiment fails with
   "No NERD experiment found. Run 'nerd init PATH --name NAME' or pass --experiment PATH."

A config inside one experiment run from a directory inside another experiment is an
error; pass `--experiment` to choose. 0.2's `--db` and `NERD_DB` are gone. Read-only
commands such as `status`, `query`, `export`, `db info`, `task list`,
`task show`, `task logs`, `config validate`, and `config show` do not create
store files or output directories.

Because discovery starts at the current directory, synchronous runs, detached
runs, task inspection, logs, and collection all reach the same experiment's
stores from nested directories.

## YAML paths and merge behavior

A relative path resolves against the directory of the file it is written in:
the analysis YAML for config values, and the CSV sheet for values inside a
sheet (`fq_dir`, `nt_info`). There is no other base: not the working
directory, the output directory, or `search_roots` (which is rejected). When a
path does not exist, the error names the value as written, the file it came
from, and the absolute path nerd tried. Explicit CLI paths keep their normal
caller-supplied meaning.

Configuration resolves as:

1. stable settings from the lab, your user config and `experiment.toml`, merged
   as described in [Three levels of settings](#three-levels-of-settings);
2. analysis YAML overrides;
3. explicit CLI overrides: `nerd run` flags (see
   [Run a step with flags](#run-a-step-with-flags)) and `--profile`.

The inherited keys are `run.output_dir`, `run.executor`, named `executors`,
stable `containers` settings, `qc` thresholds, and the `[defaults]` block for
the workflow the YAML selects. YAML cannot redefine experiment identity. A YAML
executor profile with the same name overrides that inherited executor field by
field, and an explicit `--profile` selects the final executor.

Experiment identity and root are excluded from the scientific config hash, so
moving an experiment does not cause arbitrary cache misses. The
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

## Run a step with flags

`nerd run STEP` takes a config file, flags, or both:

```bash
nerd run mut_count --missing --dry-run
nerd run timecourse --groups 70_3,75_3 --set min_points=4
nerd run tempgrad configs/tempgrad.yaml --exclude 017-fourU-WT-70c-a-5-p --force
```

| Flag | Sets in the step's block | Steps |
|---|---|---|
| `--missing` | `missing_only: true` | mut_count, timecourse, nmr_kinetic_fit |
| `--groups A,B` | `reaction_groups` (labels or `grp_` IDs) | mut_count, timecourse, tempgrad |
| `--samples A,B` | `samples` (names or `smp_` IDs) | mut_count |
| `--exclude A,B` | `exclude` | mut_count, timecourse, tempgrad |
| `--uses SUBJECT=RESULT_ID` | `uses` (repeatable) | timecourse, tempgrad |
| `--force` | `force: true` | all |
| `--set KEY=VALUE` | any key: dotted for nested keys (`params.n_proc=8`), `run.KEY` for the run block (`run.label=retry`) | all |

A flag a step has no key for is an error (`--samples does not apply to
timecourse`). `--set` values are read as YAML (`true`, `4`, `1e-3`,
`[round1_free, round2_global]`); a value with an underscore between digits,
such as the group label `70_3`, stays a string. A named flag wins over
`--set` for the same key.

The step's config is merged in this order, later winning:

1. `[defaults.<step>]` from the lab, then the experiment (with the experiment's
   output folder and default executor);
2. the config file, when there is one;
3. the flags.

The merged config is checked exactly like a YAML file: an unknown key, from
the file or from `--set`, is an error with a did-you-mean. `--dry-run` prints
each value with its source (`lab default`, `experiment default`, `experiment`,
`file`, `flag` or `default`) before the selection; with `--json` they are
under `config` and `sources`. Without a config file, `run.label` defaults to
the step's name. Each real run writes its resolved config into the run
directory (`.nerd-submitted-config.yaml`), so a flags-only run can be read
back and repeated.

With no config file, something must choose what to work on: `--missing`,
`--groups`, `--samples`, a `--set` of a selection key, or an experiment default
(`nerd defaults set timecourse missing_only=true`). Otherwise the run stops
before anything is written; for mut_count the hint lists which reaction
groups are counted and which are not.

`--detach` submits the run to the experiment's default executor (or
`--profile NAME`); `--dry-run` and `--detach` do not go together.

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
available. Resolved output reports experiment ID/root, inputs store, output directory,
config base, workflow and run label, executor, plugin/engine, resolved inputs,
authored values, and inherited defaults. Secret-shaped values are redacted.

`nerd config init create` also produces a companion CSV because repeated sample
records are clearer in a sheet than as hundreds of YAML entries. Other starter
configs keep scientific selections and model parameters in YAML. Templates do
not invent credentials or cluster allocations.

## Use the web interface

The web app is part of every install. Start it anywhere inside an experiment:

```bash
nerd ui
```

It opens `http://127.0.0.1:8424/` and does every step from importing samples
to accepting fits, on the same experiment files as the Terminal. See
[Starting a new experiment](quest-new-experiment.md), which shows each step
in the web app and the Terminal, and [ui](../cli/ui.md) for its options.

### The older workspaces: `nerd webui`

`nerd webui` still serves the four 0.2 workspaces:

```bash
nerd webui create  # build sample sheets and import them into the experiment
nerd webui edit    # browse the experiment's inputs (read-only for now)
nerd webui view    # browse the experiment's inputs and results, read-only
nerd webui analyze # compare modification rates and inspect time courses
```

Each workspace has its own default local address, so they can run at the same
time: analyze uses port 8420, create 8421, edit 8422, and view 8423. Pass
`--port PORT` to any command when you need a different address.

Add `--experiment PATH` to any command when launching outside the experiment. Each
workspace reads the experiment's store files and output directory from
`.nerd/experiment.toml` and opens already connected; there is no database
override. Create mode writes generated configs under `configs/`. Those configs
inherit experiment output and executor defaults rather than copying them into
YAML. After Generate, the **Import into experiment** button runs the create task
on the generated configs (metadata first, then samples), as
`nerd create samples CONFIG` would, and shows what each import added and
any errors. Only the experiment owner can import; the same import runs from a
terminal with `nerd create samples CONFIG`.

Edit mode browses the experiment's inputs read-only. Editing inputs in place
returns in a later release; until then, fix the sheet or config and import it
again. View and Analyze modes are read-only at both the interface and API
layers. View mode shows the inputs and everyone's results. Analyze mode
compares up to three mut_count results in a scrollable nucleotide bar plot and
shows one to three reaction-group time courses with their stored best fits.

Draft sample-sheet state is stored in `.nerd/sample-draft.json`. Existing
`.nerd_sample_draft.json` files are still loaded so an in-progress older draft
is not lost. A 0.2 project is refused, as on the command line.

## Moving a 0.2 project to 0.3

nerd 0.3 does not read a 0.2 database and has no migration. To carry a 0.2
analysis forward:

1. create a new experiment: `nerd experiment new PATH --name EKC.07.00.000` (or
   `--existing` to add it to a folder that has your configs and data but no
   `.nerd/`);
2. import the inputs again with `nerd create samples` (and `nerd create nmr`)
   on the same create configs and sheets;
3. update the analysis configs: `nerd config validate FILE` names each 0.2
   key and workflow (`probe_timecourse`, `tempgrad_fit`, `overwrite`, ...)
   with its replacement; see `CHANGELOG.md` for the full list;
4. optionally move stable output/executor defaults from YAML into
   `experiment.toml`, and shared executor fields into the lab's `lab.toml`; and
5. run `nerd config show FILE --resolved` and `nerd executor show NAME` to
   verify the result, then rerun the analyses.

Config-driven `run.output_dir` and legacy `run.backend` remain compatible.
`nerd run create` and `nerd run nmr_create` exit 2 and name `nerd create
samples` and `nerd create nmr`.
