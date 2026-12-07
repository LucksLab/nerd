# `nerd run`

`nerd run STEP [CONFIG] [FLAGS]` runs one analysis step: `mut_count`,
`timecourse`, `nmr_kinetic_fit` or `tempgrad`. Importing inputs is not a
step: use `nerd create` (see [create](create.md)).

```bash
nerd run timecourse configs/timecourse.yaml --dry-run   # what it would do; writes nothing
nerd run timecourse configs/timecourse.yaml             # run here, and wait
nerd run mut_count --missing --detach                   # submit to the default executor
nerd run mut_count --missing --detach --profile quest   # or to a named one
```

- `--dry-run` validates the merged config and prints the selection
  (samples, reaction groups, sites, reactions, series, ShapeMapper commands)
  and each value's source. It writes no store row and no directory.
- Without `--detach`, the step runs on this computer and ends with a
  completion summary (see [Task output](output-contract.md#terminal-output)).
- `--detach` submits a durable task to the experiment's default executor, or
  to `--profile NAME`, and returns; follow it with [`nerd task`](task.md).
  `--dry-run` and `--detach` do not go together, and `--profile` needs
  `--detach`.
- `--json` writes one JSON summary to standard output.

Each step's keys are in the generated workflow reference
([mut_count](../reference/mut_count.md), [timecourse](../reference/timecourse.md),
[nmr_kinetic_fit](../reference/nmr_kinetic_fit.md),
[tempgrad](../reference/tempgrad.md)); `nerd describe STEP` prints them.

## Config, flags, or both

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

### How a step's config is merged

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


## Which experiment

The experiment resolves in this order:

1. explicit `--experiment`;
2. the experiment that contains the config file, when the command takes one;
3. the nearest `.nerd/experiment.toml` from the current directory or its parents;
4. `NERD_EXPERIMENT`;
5. otherwise, an actionable error. `nerd run` outside an experiment fails with
   "No NERD experiment found. Run 'nerd init PATH --name NAME' or pass --experiment PATH."

`--experiment` accepts either the experiment root or the direct
`.nerd/experiment.toml` path.

A config inside one experiment run from a directory inside another experiment is an
error; pass `--experiment` to choose. 0.2's `--db` and `NERD_DB` are gone. Read-only
commands such as `status`, `query`, `export`, `db info`, `task list`,
`task show`, `task logs`, `config validate`, and `config show` do not create
store files or output directories.

## Paths and inherited settings

A relative path resolves against the directory of the file it is written in:
the analysis YAML for config values, and the CSV sheet for values inside a
sheet (`fq_dir`, `nt_info`). There is no other base: not the working
directory, the output directory, or `search_roots` (which is rejected). When a
path does not exist, the error names the value as written, the file it came
from, and the absolute path nerd tried. Explicit CLI paths keep their normal
caller-supplied meaning.

Configuration resolves as:

1. stable settings from the lab, your user config and `experiment.toml`, merged
   as described in [Settings files and executors](settings-files.md#three-levels);
2. analysis YAML overrides;
3. explicit CLI overrides: `nerd run` flags (see
   [How a step's config is merged](#how-a-steps-config-is-merged)) and `--profile`.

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

## Validate, inspect and generate configs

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
