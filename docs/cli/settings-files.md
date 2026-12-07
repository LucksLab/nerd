# Settings files and executors

nerd's settings say who you are, where heavy jobs run, and which defaults
and QC thresholds apply. Samples, fit parameters and other scientific
choices belong in configs, never in a settings file. For the idea behind the
three levels, see [Experiments, stores and settings](../concepts/experiments.md#settings-and-configs).

## Three levels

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
  level by level on top.
- **Defaults merge key by key.** `[defaults.<workflow>]` from the lab, then
  the experiment, is merged under the workflow block of each analysis YAML for
  that workflow; the YAML wins. Defaults are checked against the workflow
  spec when loaded, are part of the scientific cache identity (as written),
  and never add a workflow section to a config for another workflow.
- Everything else: the most specific layer that sets a key wins.

## `experiment.toml`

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
The experiment file may also hold `[containers]`, experiment-only
`[qc.<workflow>.<check>]` thresholds and `[defaults.<workflow>]` tables.
Ordinary commands never rewrite it.

## `lab.toml` and the user config

See [lab](lab.md#labtoml) for `lab.toml` and its registry, and
[setup](setup.md#the-user-config) for `~/.config/nerd/config.toml`.

## Executors

An executor says where a step's heavy work runs. Executors are named (the
name, such as `quest`, is stored with samples and tasks) and may be defined
in `lab.toml`, `experiment.toml` or a config's `executors:` block. `nerd
executor show NAME` lists every field with its source; `nerd executor add`,
`test` and `remove` manage them (see [setup](setup.md#nerd-executor-add-name)).

| `type` | Runs |
|---|---|
| `local` | a detached process on this computer |
| `slurm` | `sbatch` on the current machine, for a cluster login node |
| `ssh_slurm` | stages files and runs `sbatch` over SSH, from a Mac or another computer |

```yaml
executors:
  quest_login:                  # on a Quest login node
    type: slurm
    shared_filesystem: true
    preamble:
      - module load singularityce/4.3.1-gcc-8.5.0
    container_runtime: singularity
    resources:
      account: b1044
      partition: buyin
      cpus: 8
      memory: 32G
      time: "04:00:00"

  quest:                        # from a Mac
    type: ssh_slurm
    host: quest                 # an OpenSSH Host alias
    remote_base_dir: /scratch/abc123/nerd-runs
    container_runtime: singularity
    container_cache_dir: /scratch/abc123/nerd-container-cache
    preamble:
      - module load singularityce/4.3.1-gcc-8.5.0
    stage_out:
      - artifacts/**
```

`run.executor` in a config, or `--profile NAME` with `--detach`, chooses one;
otherwise the experiment's `default_executor` is used. `preamble` lines run
before the job (the place for a `module load`). For `ssh_slurm`, FASTQs are
copied to Quest unless `shared_filesystem: true` says the paths this
computer sees are valid on the cluster too.

### Shared and personal fields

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

Each `ssh_slurm` executor is also a FASTQ location for samples whose
FASTQs are already on that cluster (`fq_source: remote_hpc:<executor>`).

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


## ShapeMapper in a container

By default mut_count runs ShapeMapper from a container image
(`tool.execution: container`) through the executor's `container_runtime`
(Apptainer or Singularity), so neither this computer nor the cluster needs
ShapeMapper installed. The image is either:

- `container_sif`: a SIF file already on the cluster (the Lucks Lab's, below);
  nerd records its SHA-256 and runs `shapemapper --version` before
  submitting; or
- `tool.container.image`: an OCI reference with a mandatory `@sha256:` digest,
  which `nerd image prepare shapemapper CONFIG --profile NAME` downloads once
  into `container_cache_dir` and reuses.

`nerd plugin doctor shapemapper CONFIG --profile NAME` checks the scheduler,
architecture, runtime, cache and image without submitting anything. A native
install also works:

```yaml
mut_count:
  reaction_groups: ["37_1"]
  tool:
    execution: native
    bin: /projects/my_lab/ShapeMapper/shapemapper
    version: "2.3"
```

Each run writes `.nerd-container-provenance.json` in its run directory and a
`core_container_provenance` row in your results file: the image and its
checksum, the runtime and its version, the ShapeMapper version, the exact
command, the host and timestamps.

### The lab ShapeMapper image

The Lucks Lab's `lab.toml` sets

```toml
[executors.quest]
preset = "quest"
account = "b1044"
partition = "buyin"
container_sif = "/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif"
```

The SIF is the official ShapeMapper2 v2.3 release, unmodified, with its own
Bowtie2 and BBMerge, so its results match the native install in
`/projects/b1044/Software/shapemapper2-2.3` file for file. Anyone in the
`b1044` group can read it. It is for use inside the lab only (see
`containers/shapemapper2/COMPLIANCE.md`).

To rebuild it (no root needed), on a Quest login node:

```bash
module load singularityce/4.3.1-gcc-8.5.0
containers/shapemapper2/build-reference-sif.sh /scratch/$USER/shapemapper2-v2.3-release.sif
```

then copy the file into `/projects/b1044/Software/nerd-containers/shapemapper2/`
under a new name (read-only), update the `README.txt` there, and change the
`container_sif` line. Leave the old file for the runs that recorded it.
