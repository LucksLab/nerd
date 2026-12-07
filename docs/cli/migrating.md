# Moving from 0.2

nerd 0.3 renamed the project to an *experiment*, split the database into an
inputs store and one results file per person, and renamed several steps and
keys. An old name is always an error that names its replacement, so
`nerd config validate FILE` lists everything a 0.2 config needs changed.

## Moving a project

nerd 0.3 does not read a 0.2 database (`.nerd/nerd.sqlite`) and has no
migration; every command refuses a 0.2 project with one line and a hint. To
carry a 0.2 analysis forward:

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

Constructs, buffers and sequencing runs can be carried over from a 0.2
`nerd.sqlite` as entry files: `nerd export entries --from-db OLD/nerd.sqlite
-o DIR`, then `nerd create entries DIR` (see [Entry files](entries.md)).

## Steps

| 0.2 | 0.3 |
|---|---|
| `nerd run create`, `nerd run nmr_create` | `nerd create samples`, `nerd create nmr` |
| `probe_timecourse` | `timecourse` |
| `tempgrad_fit` | `tempgrad` |
| `drop` | `exclude:` in the step's block (or `--exclude`) |

## Keys

Each workflow reference page ends with a table of the 0.2 keys it removed or
renamed: [create](../reference/create.md), [mut_count](../reference/mut_count.md),
[timecourse](../reference/timecourse.md), [nmr_kinetic_fit](../reference/nmr_kinetic_fit.md),
[tempgrad](../reference/tempgrad.md), [engines](../reference/engines.md).
The most common: `overwrite` and `force_run` are `force`; `rg_ids` and
`reaction_group` are `reaction_groups`; `nt_ids` is `sites`;
`RT_protocol` is `rt_protocol`; ShapeMapper options such as `threads` go under
`params` (`params.n_proc`); `search_roots` is gone (paths are relative to the
file they are written in); `fmod_run_id` is replaced by `uses`, and
`include_dropped_samples` by `exclude`. In tempgrad, `group_by` and `series`
are gone (every set of conditions is its own series), `filters.base` is
`filters.sites`, and `filters.melt_threshold_c` is `filters.temperature_min`.

## Store columns

In the views, `fit_run_id` and `fmod_run_id` are `result_id`; `nt_id` is gone
(a nucleotide is its construct and `site`); `to_drop` is gone (an excluded
sample is a use with role `excluded`); in `v_tempgrad_fits`, `rg_id` and
`tg_id` are `series_key`. `v_probe_modrates` and `v_probe_site_rates` keep
the 0.2 names and columns for old queries. 0.2's `--db` and `NERD_DB` are
gone; nerd finds the experiment (see [run](run.md#which-experiment)).

## Commands

The flat 0.2 command names are gone (`nerd doctor CONFIG` now runs the experiment checks of [doctor](doctor.md)); use these:

| Old | Use instead |
| --- | --- |
| `nerd run create CONFIG` | `nerd create samples CONFIG` |
| `nerd run nmr_create CONFIG` | `nerd create nmr CONFIG` |
| `nerd submit WORKFLOW CONFIG` | `nerd run WORKFLOW CONFIG --detach` |
| `nerd ls` | `nerd task list` |
| `nerd status <task-id>` (removed; `nerd status` now shows the experiment QC matrix) | `nerd task show <task-id>` |
| `nerd logs <task-id>` | `nerd task logs <task-id>` |
| `nerd cancel` / `collect` / `retry` | `nerd task cancel` / `collect` / `retry` |
| `nerd doctor CONFIG` | `nerd plugin doctor shapemapper CONFIG` |
| `nerd prepare-image CONFIG` | `nerd image prepare shapemapper CONFIG` |

## The 0.2 web workspaces: `nerd webui`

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
