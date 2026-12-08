# Changelog

## Unreleased

## 0.3.14 (2026-12-08)

### Changed

- After installing, the next step is `nerd ui`: the installer ends with
  `next: nerd ui`, the README and Quick Start go straight from the install line
  to `nerd ui`, and `nerd doctor`'s hint for a missing user config names the
  web app's first-run setup beside `nerd setup`.

## 0.3.13 (2026-12-08)

### Added

- The web app's first-run screens now ask what `nerd setup` asks, so a new
  user can start `nerd ui` right after installing:
  - the lab folder is found in your Dropbox, as `nerd setup` finds it;
  - Quest: the aliases in `~/.ssh/config` that reach Quest, or the Host block
    nerd would add, with **Add it to ~/.ssh/config**; the `ssh ALIAS` to run
    once in the Terminal (password and Duo); **Test connection** (it saves
    your alias first); and, when the folders on Quest are missing, **Create
    them (mkdir -p)**;
  - **You're set** runs the checks `nerd setup` ends with (you, the lab,
    SSH and Slurm, folders, the ShapeMapper image).
  - The web app opens the first-run screens when nerd does not know who you
    are yet.
  - API: `GET|POST /setup/quest-ssh`, `GET /setup/lab-folder`,
    `POST /setup/executor/{name}/folders`, `GET /setup/checks`.
- Settings is laid out as VS Code's or the Claude app's: a section list on
  the left in the order you meet them (You and the lab, Quest, Mutation
  count, Group fit, Series fit, Reaction fit), a search, and **Lab** /
  **Experiment** tabs for where a change goes. Each setting has a plain
  label, what it does (from the step's spec), a switch, menu or field, and
  where its value comes from (You, Experiment, Lab; Default otherwise), with
  **reset**. Quest has **Test connection** and **Full check**
  (`nerd executor test quest`); less used keys fold under Advanced. The API's
  settings and saves take `experiment` (null for the lab's).

### Changed

- The docs assume the web app: Quick Start and Set up start `nerd ui` after
  installing; `nerd setup` is under "Set up in the Terminal instead", with
  flags for assistants and scripts. Set up and Count mutations make the Quest
  connection check a step (Test connection, or `nerd executor test quest`).

## 0.3.12 (2026-12-08)

### Added

- The menu under your name (bottom left) is a small window, as in VS Code or
  Claude Code: this experiment's Task history and New samples, the lab's
  Saved results and Lab registry, then Settings, All experiments, Keyboard
  shortcuts and First-run setup.
- New samples opens as a window over the experiment (an import wizard): ✕,
  Esc or a click outside closes it, and the draft is kept. Its **Lab
  registry** button opens the registry beside it (constructs, buffers,
  sequencing runs, …; add an entry there too).
- An experiment with nothing imported says so ("No samples imported yet")
  on every step tab, with New samples for its owner.
- The sidebars resize: drag their inner edge (or focus it and use ← →);
  double-click it for the default width. The widths are remembered.

- A group fit's k_deg card shows a strip of each site's round-1 R²
  (coloured, with its number and base), the sites fitted with one k_deg
  outlined. The global round now records those sites (`global_sites`); for
  an older fit they are worked out from its settings, and the card says so.
  The API's `kdeg` gains `sites_used` and `sites_used_from`.

### Changed

- Run group fit starts with the global round on A and C sites only, with
  round-1 R² ≥ 0.5 (`engine_options.global_filters.bases=[A, C]`,
  `r2_threshold=0.5`); change either in Global fit sites, or "back to the
  defaults". A config or `nerd run timecourse` from the command line is
  unchanged.
- The k_deg card no longer warns when fewer than half the sites are in the
  global fit (the `global_sites_fraction` check is not judged there; the
  share is still shown, and the strip shows which).
- Mutation count table:
  - A sample left out of (dropped from) its group's fit keeps its count: its
    result, median depth and median mutation rate show, and QC says
    "dropped". It no longer counts as Not run. (The status's progress for an
    excluded sample now names its mut count result.)
  - A new **Aligned** column (% of reads aligned). The API's result list
    gives a mut count's `metrics`.
  - Reaction shows the construct's display name (e.g. C29G-G36C), not the
    first letters of the sample name; Sequencing sample shows the
    sequencing run's name and sequencer (261203_VH01990_96_AAGYHN5M5 ·
    NextSeq1k2k), not its date.
- The run tables say what they show with pills: with a group, reaction or
  series picked, the All pill becomes that subject with ✕ to show the whole
  experiment again (the "· in X · whole experiment" note is gone).
- The top bar's History button is now **Saved results** (the lab's accepted
  results); task history is in the menu under your name. The top bar's
  Tasks button is gone: the right sidebar's arrow opens the panel. The Lab
  page's first tab is called Saved results.

- Interpret compares any number of results, ticked in its sidebar (series,
  group and reaction fits, and each reaction's accepted mut count) or on the
  gallery cards, from any experiment you have open. Each kind is compared on
  its own, coloured A, B, C…; the settings table has a column per result
  (nested settings flattened, differences from A marked).
- Group fits in Interpret (a group's page and Compare) show Rates along the
  sequence beside the time courses, and several sites at once: shift-, ctrl-
  or ⌘-click a site on the rates chart (or add one from the menu) for one
  time-course chart per site, each with every compared fit. The sites are in
  the link (`?sites=12,15`). The rates chart stays in view as they scroll.

## 0.3.11 (2026-12-07)

### Changed

- A mut_count job's samples no longer stop at the first failure: each runs
  in its own subshell, and its exit code goes to `.nerd-exit/<sample>`. The
  job fails only when every sample failed; otherwise the task is
  `partial_success` and each failed sample has a failed result.

### Added

- Progress follows `--N7` runs: ShapeMapper counts every mutation and G→A in
  one pass over the reads, then makes the rate profiles twice (CalcProfile
  and NormProfile for all mutations, then for G→A only). A sample of an N7
  run has one more step in the Tasks panel, "ShapeMapper counting N7
  (G→A)" (stage `counting_n7`; its stage has `n7: true`). nerd now reads
  every stage line of each log (`Executor.matching_lines`, still one SSH
  call) and the log's `args:` line to tell.
- A mutation count run with `per_read_histograms` shows a Mutations per read
  bar plot on its page (log scale; every mutation, and G→A only with N7).
  The API's mut_count payload gains `histograms`, read from the run's
  `per_read_histogram.txt[ga]` or ShapeMapper's log.
- A failed sample's result says why: ShapeMapper's error lines from its log,
  with the exit code; or that it failed before ShapeMapper wrote a log; or
  that it did not run. The Tasks panel shows the reason on the sample's line
  (the API's task stages gain `message`).
- Cancel a running task from the Tasks panel (`POST /api/tasks/ID/cancel`,
  your own tasks only). A cancelled mut_count job keeps the samples it
  finished: nerd fetches and records them, and records the rest as not run
  (a new `not_run` stage).

### Fixed

- A group fit's page stuck on "Loading the fit…" with no plots when one
  site's fit could not pin its rate down (an s.e. of ln k_obs of 6.5×10⁸):
  the rates plot tried to draw hundreds of millions of decade ticks. An axis
  now has at most about 12 ticks, an error wider than 3 decades is drawn
  dashed to the axis's edge without setting the axis, and each part of the
  page is drawn on its own, so one that fails says so and the rest still
  shows.
- The k_deg flag in the review bar listed every check with its raw value
  ("kdeg_ci95_rel: null, global_sites_fraction: 0.297…, …"). It now names
  only the checks that warn, in words ("global fit uses 30 % of sites (warn
  below 50 %)"). The k_deg card says "no s.e." instead of "± 0×10⁰" and
  "± NaN %" when the global round reports no error.
- Mutation count progress marked a sample "failed" when ShapeMapper finished
  with a quality warning ("ShapeMapper run completed", not "successfully
  completed"), which a `--dms` run with QC checks always prints when a base
  fails them (with `--N7 --bypass_filters`, G usually does). It is "counted"; a sample marked failed that way is corrected
  at the next look.
- `NERD_NO_FOLLOW=1` keeps a second `nerd ui` from following submitted jobs.

## 0.3.10 (2026-12-07)

### Added

- The web app shows the nerd version next to "nerd" in the sidebar; `GET
  /api/me` gains `version`.
- The Mutation count table shows where each sample of a running Quest job
  is (waiting, started, aligning, counting, counted, fetching) instead of a
  bare "running".
- An open task log in the Tasks panel follows a running task: it is fetched
  again as the task changes and every 15 seconds, and for a Quest job shows
  the job's command log so far (nerd copies its tail at each look).
- Run group fit has a Global fit sites section: pick the bases whose sites
  share kdeg in the global round (A/C only, A/C/G, all four, or any set)
  and a minimum round-1 R². They become
  `engine_options.global_filters.bases` and `.r2_threshold` (shown in the
  command line). For each group it counts, from its most recent fit's round
  1, how many sites would pass, and warns when fewer than 3 would.

### Fixed

- 0.3.9's per-sample progress never reached the web app: it looked for the
  progress file in the experiment's outputs folder instead of the run
  directory, so the Tasks panel had no samples and its bar stayed empty.
- A Quest job started from the web app stopped being followed when `nerd ui`
  was restarted, and stayed "running" with no results. Listing tasks now
  follows again each of your submitted jobs that nothing follows (also those
  submitted with `nerd run --detach`).
- A run opened straight from its link (`?run=timecourse&on=...`) could stop
  the page loading, when the dialog asked for the step's settings before the
  app had connected.

## 0.3.9 (2026-12-07)

### Added

- The run tables (Mutation count, Group fit, Series fit, Reaction fit) have
  a select-all checkbox in the header: it selects every row shown that can
  be run (only those the filter shows, such as Not run), and clears them
  when all are selected. A reaction group's checkbox in Mutation count also
  selects only its rows shown.
- A mut_count job on Quest says where each sample is. While nerd follows the
  job (`nerd task wait`, or the web UI after a run), it reads the last stage
  line of each sample's ShapeMapper log on Quest in one SSH call, at most
  every 15 seconds, and writes `.nerd-progress.json` into the run directory.
  The task's message counts the samples at each stage ("On quest: 2 counted,
  1 aligning, 4 waiting"). The web app's Tasks panel lists each sample:
  started, ShapeMapper aligning, ShapeMapper counting, fetching results,
  done (or waiting for the samples before it, or failed). The API's task
  gains `stages`. The web UI follows a Quest task every 20 seconds (it was
  60).

### Fixed

- The sidebar: the experiment you are in, and the group of the row you are
  on, could not be collapsed (they opened again at once). They now open when
  you go to them and stay closed when you close them.
- Read pairs, Merged and Aligned of a mutation count were empty ("-") for
  results counted with ShapeMapper 2.3 (the Lucks Lab's Quest image): 2.3
  indents the BBMerge and bowtie2 boxes in its log, which nerd did not read.
  Median depth and median mutation rate (from the profile) were right.
  Results counted before this fix keep no read metrics; count them again
  with `--force` to record them.

### Changed

- The docs are reorganized into How-to (Set up, Import samples, Count
  mutations, Fit timecourses, Fit NMR kinetics, Fit temperature series, Query
  and export results), Concepts and Reference. `docs/guides/` is gone: the
  Quest walkthroughs are split across the how-to pages, the science moved to
  `docs/concepts/`, and the reference material to `docs/cli/` (new: `run.md`,
  `task.md`, `settings-files.md`, `migrating.md`) and `docs/troubleshooting.md`.
  The command pages no longer repeat the key tables of `docs/reference/`.
  mkdocs renders equations and no longer publishes `docs/design/`.

## 0.3.8 (2026-12-07)

### Added

- New samples › Fill details: **Use an existing buffer…**, like **Use an
  existing construct…**: the samples naming a buffer value name a buffer nerd
  already knows instead (the lab's, this experiment's, one new in this
  import, or one from your other recent experiments, copied into the import).
  New API route `GET .../draft/known/{construct|buffer}`; `POST
  .../draft/assign` takes `entity_type: buffer`.

### Fixed

- A construct's site numbers must increase along the sequence. nerd keeps
  nucleotides by site and writes ShapeMapper's reference in site order, so a
  0.2-style insertion numbered out of order (site 99 between 25 and 26) was
  accepted and then moved to the end of the reference. Entry files, nt_info,
  create configs and the New construct form now refuse it with the two sites
  that are out of order. `nerd export entries --from-db` reads 0.2 numbering
  in its stored order, so such a construct is skipped with that message
  instead of a misleading base mismatch.

## 0.3.7 (2026-12-07)

### Changed

- Sequencing runs are lab registry entries, like constructs and buffers
  (`registry/sequencing_runs/seq_<slug of run_name>.yaml`). An import adds
  the runs it defines to the lab, and a run the samples name that only the
  lab has is copied into the experiment, so the next experiment from the same
  run needs no sequencing run row. A run the lab has with another date,
  sequencer or run_manager is a `registry_conflict`. New runs get the ID
  `seq_` + a slug of the run name instead of a UUIDv7; runs already in an
  experiment keep their IDs and are matched by run name. `nerd lab add
  seqrun`, `nerd lab registry list seqruns`, the web app's Lab › Registry ›
  sequencing runs tab, and entry files: `nerd lab import` takes `.seqrun`
  files and `nerd export entries --lab` writes them. `GET /lab/registry` gains
  `sequencing_runs`.

### Added

- Entry files: one construct, buffer or sequencing run per file
  (`NAME.construct`, `NAME.buffer`, `NAME.seqrun`; small YAML with the
  create config's keys). A construct keeps its numbering as `sites` (ranges,
  gaps kept, e.g. `-18..-1,15..44,46..69`) and `regions` (one digit per
  base). `nerd export entries -o DIR` writes them from this experiment, a
  nerd 0.2 `nerd.sqlite` or a 0.3 `inputs.sqlite` (`--from-db`) or the lab
  (`--lab`), with `--kind` and `--name`; a construct whose stored bases do not
  match its sequence is skipped with a message. `nerd create entries
  FILE_OR_FOLDER...` imports them into the experiment (and the lab), and
  `nerd lab import` into the lab alone; both are all
  or nothing and check each entry against the lab registry. See
  `docs/cli/entries.md`.
- New samples › Fill details: **⇪ From files…** stages the entries of entry
  files or a folder of them, and **Use an existing construct…** assigns the
  samples naming a construct value to a construct nerd already knows: the
  lab's, this experiment's, one new in this import, or one from your other
  recent experiments (copied into the import with its numbering). Samples
  name it by its disp_name, or by its ID when another construct has that
  name. A sheet may now name a construct or buffer by its ID. New API routes:
  `POST .../draft/stage-files`, `GET .../draft/constructs`, `POST
  .../draft/assign`.

## 0.3.6 (2026-12-07)

### Added

- New samples › Fill details creates constructs, buffers and sequencing runs
  again, as 0.2's create page did. A value the sheet names that is in neither
  the experiment nor the lab registry is listed with **＋ Create …**, which
  opens its form with the name filled in, and after saving the next unknown
  value opens. A construct's form takes its numbering: from the sequence's
  case, or copied from a construct in the draft, the experiment or the lab,
  then edited or pasted. New entries are created with the samples, all or
  nothing; **New in this import** lists them, and ✕ removes one. The 0.3 web
  app only showed a note for these buttons. New constructs and buffers go
  into the lab registry on import (as an import always did), and the done
  screen lists them. Each is checked against the lab registry and the
  experiment as soon as it is added, with the import's own check: a sequence
  or buffer name already registered with other content is refused there,
  not at import, and the Create checklist flags one the lab registered
  differently since. New API routes: `POST
  .../draft/stage`, `.../draft/unstage`, `.../draft/nt-rows` and `GET
  /entity-fields`.

## 0.3.5 (2026-12-07)

### Added

- New samples › Reaction groups can enter times again, as 0.2's sample
  builder could: **or type times** for one group (`30s, 1min, 2min` or bare
  seconds), **New ladder** to save a named ladder (for the lab, or for you
  without one), and **Paste times for many groups at once**, one line per
  group. A group with fewer times than time points is flagged, and a saved
  ladder too short for a group cannot be chosen for it. The web API already
  took these (`POST .../groups/{label}/ladder` with `text`, `POST /ladders`).

### Changed

- `nerd setup` and `nerd executor add` print their questions in titled
  groups (You, Lab, Quest login, Quest jobs, ShapeMapper, Folders, Save,
  Done) with a blank line between, explanations indented and dimmed, and
  paths under your home folder as `~`.

## 0.3.4 (2026-12-07)

### Fixed

- Setting up Quest left an executor nerd could not use when the lab did not
  define `quest` yet: your SSH alias went to your user config, and `nerd run`
  then failed with "Executor 'quest' is not defined by the experiment or the
  lab". The web app's Quest step now adds `[executors.quest]` (preset quest,
  account, partition) to the joined lab's `lab.toml` after a yes, and
  `GET /setup/executor/{name}` says whether the lab defines it. In a
  terminal, `nerd setup` asks "Add 'quest' to the shared lab file?" with yes
  as the default, and says your settings are unused if you decline.

### Added

- Setup asks for the ShapeMapper image (`container_sif`) when neither the
  experiment nor the lab sets one, offering the Lucks Lab's shared
  `/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif`
  (empty pulls an image instead). The web app's Quest step has the same
  field, and `nerd executor add` takes `--container-sif PATH`.

## 0.3.3 (2026-12-07)

### Added

- The web app does what it used to copy a command for. **New experiment**
  creates the folder (choose it with the native picker, or drop it; nerd
  finds a dropped folder by name with Spotlight), as `nerd experiment new`.
  The import page imports an existing sample sheet or create config, as
  `nerd create samples`. **Settings** saves a step default or executor value,
  as `nerd defaults set` or `nerd executor add`. The first-run screens save
  your name and NetID, join the lab and record your SSH alias. The lab page
  adds registry entries, as `nerd lab add`. New API routes: `POST
  /experiments`, `/folders/choose`, `/folders/find`, `/experiments/open`,
  `/experiments/{e}/import-sheet`, `/files/choose`, `/settings/value`,
  `/setup/identity`, `/setup/lab`, `/setup/executor`, `/lab/registry`, and
  `GET /setup/ssh-aliases`.

### Changed

- Docs: the Quick Start is install, then
  [setup](docs/guides/quest-setup.md), then
  [a new experiment](docs/guides/quest-new-experiment.md), and the README
  points to the same guides. Running on a Quest login node uses the lab's
  shared ShapeMapper SIF (`container_sif`) and needs no image download or
  lab folder. `docs/cli/ui.md` and the experiments guide describe `nerd ui`
  as the web app; `nerd webui` is the older workspaces.

### Fixed

- `scripts/install.sh` replaces a `nerd` command it did not install (an
  older pip install in `~/.local/bin`) instead of stopping, and finds uv when
  `UV_INSTALL_DIR` or `XDG_BIN_HOME` put it elsewhere. Tested on a Quest
  login node (RHEL 8.10): uv, Python 3.12 and nerd in 37 seconds.

## 0.3.2 (2026-12-07)

### Added

- The Lucks Lab folder is `LucksLab/DataDrop/nerd_main` in each member's
  Dropbox. `nerd lab join` without a path finds it, and `nerd setup` offers
  it, by looking in the Dropbox folders on this computer (the accounts in
  `~/.dropbox/info.json` and a team account's team folder, such as
  `~/LucksLab Dropbox`, then `~/Library/CloudStorage/Dropbox*` and
  `~/*Dropbox*`). The docs use this path.

## 0.3.1 (2026-12-07)

### Added

- **One-line install, no Python setup.** `scripts/install.sh` installs uv
  if missing, then nerd with its own Python 3.12, and puts `nerd` in
  `~/.local/bin`:
  `curl -LsSf https://raw.githubusercontent.com/LucksLab/nerd/main/scripts/install.sh | sh`.
  It asks nothing; `NERD_VERSION`, `NERD_SOURCE` and `NERD_NO_MODIFY_PATH`
  change it. See [setup](docs/cli/setup.md#installing-and-nerd-upgrade).
- `nerd upgrade` installs the newest release with uv (`--check` only looks,
  `--to REF` installs another release, `--dry-run` shows the uv command,
  `--json` for scripts). A git checkout is left to `git pull`.
- AGENTS.md says how to install and upgrade.
- `containers/shapemapper2/build-reference-sif.sh` builds a SIF of the
  official ShapeMapper2 v2.3 release (the contents of
  `Dockerfile.reference`) on a cluster without root, Docker or fakeroot.

### Changed

- The web app's dependencies (fastapi, uvicorn) are part of every install;
  the `webui` extra is empty and kept so `nerd[webui]` still installs.
- Lucks Lab: the shared ShapeMapper image on Quest is now the official v2.3
  release, `/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif`,
  built with `build-reference-sif.sh`. Its output is byte-identical to the
  native install. The 0.3.0 image (`sha256-1927….sif`, the source-built
  public candidate) is removed: its newer Debian Bowtie2 and BBMerge 39.01
  changed read depths and mutation counts, and ShapeMapper's RenderFigures
  failed on one demo sample. Set `container_sif` to the new path.
- Container provenance for a configured SIF whose file name carries no
  digest records no `oci_reference` (empty) and no `oci_digest`; its path
  and SHA-256 identify it.

### Fixed

- Container jobs on Quest failed with `singularity: command not found`: the
  executor's `preamble` (`module load ...`) ran in the Slurm batch shell,
  which has no `module` command there. It now runs at the top of the job's
  login-shell command script, where the tool runs.
- A non-editable install (a wheel, `uv tool install`) left out the R
  runner scripts and the sample-name tokens (`default_tokens.yaml`), so the
  R engines and `nerd samples` failed there. `package-data` now names them,
  and a test checks every data file in the package is listed.

## 0.3.0 (2026-12-07)

This release is a hard break. What 0.2 called a project is now an
experiment. nerd 0.3 keeps an experiment in new store files and does not
read or migrate a 0.2 database: create an experiment with
`nerd experiment new` and import its inputs again with `nerd create samples`.
Configs written for 0.2 need the changes below; nerd reports each one with
an error that names the replacement.

### Breaking changes

**A project is now an experiment**

0.2's project, a folder with `.nerd/`, is called an experiment wherever you
see it: commands, flags, files, IDs, JSON keys, messages and the docs. The
old names are not aliases: `nerd project ...` and `--project` exit 2 naming
the new name, `NERD_PROJECT` is an error naming `NERD_EXPERIMENT`, and a
folder with `.nerd/project.toml` and no `.nerd/experiment.toml` is refused
as a 0.2 project. The code still says project (`ProjectConfig`,
`find_project`).

| Was | Now |
|---|---|
| `nerd project new\|open\|list` | `nerd experiment new\|open\|list` (`nerd init` is unchanged) |
| `--project PATH` (`-p` in `nerd webui`) | `--experiment PATH` (`-e` in `nerd webui`), on every command and before the command |
| `NERD_PROJECT` | `NERD_EXPERIMENT` |
| `.nerd/project.toml`, `[project]` | `.nerd/experiment.toml`, `[experiment]` |
| `project_uuid`, `prj_...` IDs | `experiment_id`, `exp_...` IDs (in `experiment.toml`, each store's `nerd_meta` and the reader's `nerd_files` table) |
| `project:<path>` (stored input paths) | `experiment:<path>` |
| `[[recent_projects]]` in the user config | `[[recent_experiments]]` |
| the settings source and `--scope` value `project` | `experiment` (also `experiment default` in `--dry-run` sources) |
| JSON `project_root`, `project_uuid`, `projects` | `experiment_root`, `experiment_id`, `experiments` |
| JSON `project_id` (the name) | `name` (`nerd init`, `nerd experiment new`), `experiment` (`nerd config validate`) |
| JSON `project` (`config show --resolved`, `defaults show`) | `experiment` |
| web UI `project_dir`, `project_id`, `project_file` | `experiment_dir`, `experiment_name`, `experiment_file` |
| registry status `project_only` | `experiment_only` |
| `nerd doctor` check `project` | `experiment` |

**Store layout, no migration**

- An experiment's imports live in `.nerd/inputs.sqlite`, written only by the
  experiment owner's `create` tasks. Each person's results live in
  `.nerd/results/<netid>.sqlite`, created on that person's first write.
  Results are versioned per subject (sample, reaction group, NMR reaction,
  series); a rerun makes a new version instead of overwriting. All IDs are
  global strings (`tsk_`, `res_`, `smp_`, `grp_`, `nmr_`, `con_`, `buf_`,
  `prb_`, `exp_`). See [docs/design/store-schema.md](docs/design/store-schema.md).
- A 0.2 project is refused with one line and a hint to create an
  experiment and re-import: a folder with `.nerd/project.toml` and no
  `.nerd/experiment.toml`, or with a 0.2 database (`.nerd/nerd.sqlite`, or
  the file a `[paths].database` names) and no inputs store. There is no
  migration.
- `nerd experiment new` / `nerd init` create the empty inputs store instead of
  the 0.2 database. `--db` is gone from every command; `[paths].database`
  is read only to find a 0.2 database to refuse.

**Workflows**

| 0.2 | 0.3 |
|---|---|
| `nerd run probe_timecourse`, `probe_timecourse:` block | `nerd run timecourse`, `timecourse:` block |
| `nerd run tempgrad_fit`, `tempgrad_fit:` block | `nerd run tempgrad`, `tempgrad:` block |
| `nerd run create CONFIG` | `nerd create samples CONFIG` (a create config or a sample sheet) |
| `nerd run nmr_create CONFIG` | `nerd create nmr CONFIG` (a config with an `nmr_create:` block; `nerd create samples` also imports one beside a `create:` block) |
| `nerd run drop` | removed: there are no drop flags. Name the samples to leave out in `exclude:` in the mut_count, timecourse or tempgrad block |

The 0.2 names are errors that name the replacement, as `nerd run`
arguments (exit 2) and as YAML blocks (exit 1). `nerd run create` and
`nerd run nmr_create` exit 2 naming `nerd create samples` and `nerd create
nmr`; a create config given to `nerd run STEP` exits 1 with the same hint.
An import runs in the foreground: `nerd create` has no `--detach`.

**Config keys**

| Workflow | Old key | Use instead |
|---|---|---|
| every workflow | `force_run`, `overwrite` | `force` (results are never overwritten; `force` makes new versions) |
| `timecourse` | `include_dropped_samples` | name the samples to leave out in `exclude`; a sample not named is fitted |
| `timecourse` | `fmod_run_id` | `uses` (sample: `res_...`) |
| `timecourse`, `mut_count` | integer reaction group IDs | reaction group labels or `grp_` IDs |
| `tempgrad` | `group_by` | removed: every set of conditions is its own series; `filters` choose which |
| `tempgrad` | `series`, `fit_name`, `seed_from_fit`, `outliers`, `temperature_unit` | removed (temperatures are in °C) |
| `tempgrad` | `filters.reaction_group`, `filters.rg_label` | `tempgrad.reaction_groups` |
| `tempgrad` | `filters.base` | `filters.sites` |
| `tempgrad` | `filters.melt_threshold_c`, `filters.temperature_threshold_c`, `engine_options.melt_threshold_c` | `filters.temperature_min` |
| `tempgrad` | `filters.plugin`, `filters.model` | every nmr_kinetic_fit result of a reaction is a candidate; choose one in `uses` |

A degradation reaction's substrate is `none`, so a `substrate: dms` filter
on degradation fits matches nothing.

**Tasks, status and exports**

- Task IDs are `tsk_` strings: `nerd task show|wait|logs|collect|cancel|retry|watch`
  take one, and an argument without the prefix is a usage error (exit 2).
  Tasks are recorded in the store they write (the inputs store for create,
  your results file otherwise); `nerd task list` shows your tasks.
- The JSON written by `nerd run --json`, `nerd task show|list --json` and
  `nerd status --json` is schema 2.0: string task IDs, `store_path`
  instead of `database_path`, and an `owner` per task.
- `nerd status` reads every results file: reaction groups by mut_count,
  timecourse and tempgrad, and NMR reactions by nmr_kinetic_fit and
  tempgrad, with owners and versions.
- `nerd export probe_timecourse` is `nerd export timecourse`; `nerd export
  tempgrad` and `nerd export nmr_kinetic_fit` are new. Each takes names,
  `--all` or `--task-id`, plus `--owner`. The 0.2 columns keep their names
  and order; every export adds `owner`, `version` and `result_id` at the
  end, and the timecourse export adds `rg_label` before them.
- `nerd query` reads the inputs store and every results file. Start from
  the views: `v_samples`, `v_reaction_groups`, `v_mut_count`,
  `v_timecourse_rates`, `v_nmr_rates`, `v_tempgrad_fits`, `v_results`
  (`nerd db schema`). The 0.2 names `v_probe_modrates` and
  `v_probe_site_rates` remain as views.
- `nerd db migrate` is removed: it prints the 0.2 refusal. `nerd db path`
  and `nerd db reaction-groups` are removed. `nerd db info` describes the
  experiment's store files; `nerd db check` (new) reports references that
  resolve in no file and exits 1 when one is an error.
- `nerd doctor` checks the store files instead of the database.

**Caching and selection**

- The cache is per result: a unit is a cache hit when you already have a
  result with the same settings and the same inputs (`uses`). A `failed_qc`
  result is a cache hit like any other usable result, since rerunning gives
  the same values; only `failed` results are retried without `force`. (0.2
  never treated a task with a failing QC check as a cache hit.) A cached run
  says that nothing ran, how to force a rerun, and which task recorded the
  results (`source_task_id`).
- A timecourse group whose every round is skipped is a failed result (0.2
  failed the task only when no group had a successful round), so the same
  config retries it.
- With no `reaction_groups` named, timecourse skips a group that cannot be
  selected yet (for example, one with a sample not yet counted) and fits the
  rest; a named group that cannot be selected is still an error.
- mut_count with `missing_only` and no names counts every pending sample in
  one job; 0.2 made one job per pending reaction group. Name reaction groups
  to get one job each.
- tempgrad filters (`construct`, `buffer`, `probe`) match names ignoring
  case, and an unknown name lists the known ones. A named `fit_kind` that a
  group's chosen timecourse result lacks is an error naming the group and
  result, instead of leaving that temperature out.

**Web UI**

- `webui edit` browses the experiment's inputs read-only. Editing inputs in
  place returns in a later release; fix the sheet or config and import it
  again.
- `webui create`'s "Import into experiment" button imports the sample draft
  in one create task, all or nothing: the staged constructs, buffers and
  sequencing runs come in with the samples, and a problem anywhere imports
  nothing (not even a task record, when the checks find it).
- The sample draft is `.nerd/sample-draft.json`, one per experiment, shared
  by `webui create` and the web API. It has a `revision`: a change saved
  against an older one (from another window) is refused, and the page shows
  the saved draft. Only the experiment owner can change it.
- `webui create` saves name tokens to your user config (`[tokens.NAME]`)
  and no longer rewrites the `tokens.yaml` packaged with nerd. A built-in
  token cannot be deleted; one of yours with the same name replaces it for
  you.
- The web UI has no database override.

**Built-in probes**

- `dms` and the `etoh` control ship with nerd, so a new user can import
  without joining a lab. They are used when no lab is joined, and when the
  joined lab lacks them; a lab's own entry with the same ID wins.
  `nerd lab init` writes them into a new lab's registry.

### Fixed

- The web UI's Settings page copies `nerd defaults set STEP 'KEY=VALUE'`
  (it copied `nerd config set`, which does not exist), and the import wizard
  names `nerd create samples` instead of `nerd run create`.
- The input-store lease is safe across threads in one process: each thread
  writes its own temp file, and acquire and release hold one lock.
- `nerd samples tokens` showed an empty token column: the table read
  `[id]` and the other token names as text styles.
- **NMR Arrhenius weighting.** 0.2 passed 1/σ to the Arrhenius engine
  where it expects σ of ln k, so points with small errors got the least
  weight. 0.3 passes σ of ln k (`k_error / k` for NMR rates), and runs
  unweighted unless every point has an error. Refit NMR Arrhenius results
  made with 0.2.

### Settings levels: lab, user, experiment

nerd now reads settings from three levels. See
[Experiments and configuration](docs/guides/experiments-and-config.md#three-levels-of-settings),
[setup](docs/cli/setup.md) and [lab](docs/cli/lab.md).

- **Lab:** `<lab>/lab.toml` in a synced lab folder holds shared executor
  fields, `[defaults.<workflow>]` and `[qc.<workflow>.<check>]`, beside the
  lab `registry/` and `saved/` folders.
- **User:** `$NERD_CONFIG`, else `$XDG_CONFIG_HOME/nerd/config.toml`, else
  `~/.config/nerd/config.toml`. It holds `[user]` name and NetID, the
  `[lab]` path, personal executor fields (`host`, `netid`, your own
  `/scratch` folders, `account`, `resources`) and your recent experiments.
- **Experiment:** `.nerd/experiment.toml` (0.2's `.nerd/project.toml`).
- Precedence, most specific first: flag, environment
  (`NERD_SSH_HOST_<NAME>`), experiment, user, lab, packaged preset.
  - For the executor fields that are yours (`host`, `netid`,
    `remote_base_dir`, `container_cache_dir`, `account`, `resources`), the
    user config comes before the experiment: flag, environment, user,
    experiment, lab, preset. Your alias, `/scratch` and allocation then apply
    in a labmate's experiment, even one with literal values, without editing
    it.
  - Executors merge field by field, and `resources` and `env` key by key.
  - An experiment's `[qc.<workflow>.<check>]` replaces the lab's entry for that
    check.
  - `[defaults.<workflow>]` (lab, then experiment) is merged under each analysis
    YAML's block for that workflow. The YAML wins, and the defaults count in
    the cache hash.
- `{user}` in an executor field becomes the NetID when the executor is used.
  nerd reads it from your user config's `[executors.NAME].netid`, then
  `[user].netid`, then the `User` that `ssh -G HOST` reports. `${user}` is
  left alone, and the cache hash keeps `{user}` as written.
- `preset = "quest"` fills Quest's `type`, `host`, `/scratch/{user}/...`
  folders, container runtime and module preamble. A preset applies only
  where it is named.
- Every settings file is strict, with did-you-mean for unknown keys. A key
  written in the wrong file says where it belongs: `netid` is personal, and
  `partition` is shared by the lab.

### Added

- `nerd ui` serves the 4.6 web UI (source in `webui/`, built into
  `nerd/webui/dist/`, which ships in the wheel) over the HTTP API: the
  tree, mutation counts, group, reaction and series fits, the review loop
  (accept, drop, re-fit), runs from the run dialog, history, settings and
  the create wizard. `?api=mock` shows the example data instead, and
  `npm run dev` uses it by default.
- `GET /api/settings` lists each step default and executor setting with
  its source (nerd, lab, experiment, user or environment), and
  `GET /api/lab/registry` lists the lab's constructs and buffers.
- The tree lists series (`series`, with the groups or NMR reactions each
  uses); group payloads give each site's `kappa` and `fmod0`; NMR reaction
  payloads give the trace (at most 500 points) and its fitted values.
- Lucks Lab: a shared ShapeMapper SIF on Quest,
  `/projects/b1044/Software/nerd-containers/shapemapper2/sha256-1927…sif`,
  readable by the `b1044` group. Setting `container_sif` to it in
  `lab.toml` lets lab members run `mut_count` without access to the private
  image registry ([Quest setup](docs/guides/quest-setup.md#the-executor)).
- Container provenance records `image_source` (`pulled` or
  `preinstalled_sif`).
- **`nerd create`** imports inputs (the experiment owner only):
  - `nerd create samples SHEET_OR_CONFIG` imports a create config or a
    sample sheet (`--label` names a sheet's run); a FASTQ folder exits 2
    with a hint to build a sheet with `nerd samples infer`;
  - `nerd create nmr CONFIG` imports a config's `nmr_create:` block, and
    stops when there is none;
  - `nerd create group LABEL --varies V [--samples A,B] [--from-group G]`
    makes a reaction group of samples already imported, checked like a
    group in an import, recorded as a create task labelled `group_LABEL`.
  Each takes `--dry-run`, `--json` and `--experiment`; a failure prints
  `Create failed:`. A dry run whose plan has errors prints the plan and
  exits 1, as `nerd config validate` does.
- **The sample draft as services** (`nerd.services.draft`), behind
  `webui create` and the web API's create routes
  ([ui-handoff-v7.md §4](docs/design/ui-handoff-v7.md)):
  - every change names the draft's `revision`; a stale one is refused
    (`ConflictError`, HTTP 409), and anyone but the owner gets
    `NotOwnerError` (403);
  - the FASTQ folder is listed here or on the cluster over SSH (through the
    experiment's `ssh_slurm` executor), or read from a pasted listing, and
    R1 is paired with R2;
  - **several name patterns** are tried in order: each row records the
    pattern that read its name, and the names none reads are listed. For
    such a name nerd suggests a pattern, edited from the nearest one (or
    guessed from the name);
  - **saved time ladders** go to the lab registry
    (`<lab>/registry/ladders/lad_<name>.yaml`) when you have joined a lab,
    and to your user config (`[[ladders]]`) otherwise;
  - a checklist (`[{step, ok, message}]`), an all-or-nothing import, and
    writing the YAML and CSV files `nerd create samples` reads.
- Your own name tokens, `[tokens.NAME]` in the user config, are read beside
  nerd's built-in ones by `nerd samples infer|tokens` (when `--tokens` is not
  given) and by the web UI.
- A pattern token that reads a number may follow a word token with no text
  between them: `[construct_name][temp]c` reads `WT10c` as `WT` and `10`.
- A `reaction_groups` entry (in a create config or sheet) may list
  `samples:`, sample names or `smp_` IDs of the same import or already
  imported. A sample can be in several groups. An unknown name is
  `unknown_sample`, one matching several samples `ambiguous_sample`.
- **`nerd run STEP [CONFIG]` flags.** `--missing`, `--groups A,B`,
  `--samples A,B`, `--exclude A,B`, `--uses SUBJECT=RESULT_ID`, `--force`
  and `--set KEY=VALUE` (a dotted key of the step's block, `run.KEY` for
  the run block; values read as YAML, with `70_3` kept a string) set keys
  of the step's block, with or without CONFIG. See
  [Run a step with flags](docs/guides/experiments-and-config.md#run-a-step-with-flags).
  - The config is merged as lab defaults, experiment defaults, CONFIG, then
    flags, and checked like a YAML file (strict keys, did-you-mean). A flag
    the step has no key for is an error.
  - `--dry-run` shows each value with its source (`lab default`,
    `experiment default`, `experiment`, `file`, `flag`, `default`); the dry-run
    JSON adds `config` and `sources`.
  - With no CONFIG and nothing that selects (a flag, a `--set` or a
    default), the run stops (exit 1); for mut_count the hint lists the
    counted and uncounted reaction groups and suggests `--missing`.
  - Without CONFIG, `run.label` defaults to the step name. Every real run
    already writes its resolved config to `.nerd-submitted-config.yaml`.
- **`nerd results`**: `list [--step] [--group] [--sample] [--subject]
  [--all-versions] [--person]` (each person's latest version per subject
  by default), `show RESULT_ID` (settings, uses, used by, QC, task, run
  directory, report), and `pick|reject|unpick RESULT_ID...` for your own
  results (all or none; another person's result fails naming them). JSON
  is schema 1.0.
- `nerd.services`: one layer under the CLI for experiments, inputs, runs,
  results, tasks and status. Services take explicit arguments, never print
  or prompt, return JSON-serializable data, and raise nerd errors with
  hints; the commands (now one module per group in `nerd/commands/`) are
  thin wrappers over them.
- `nerd setup --name NAME --netid NETID [--lab PATH]` writes the user
  config.
- `nerd lab init PATH --name NAME` and `nerd lab join PATH` create a lab and
  join one.
- `nerd lab add construct|buffer|additive|probe` adds entries to the lab
  registry, one YAML file per entry named by its global ID.
  - Adding an identical entry again is a no-op. A construct's sequence
    compares as its ID does (case, whitespace and U/T ignored), keeping the
    stored spelling.
  - The same ID with different content is an error listing the
    differences.
  - Each entry records `added_by`.
- `nerd lab registry list [TYPE]` lists the registry.
- `nerd experiment new` is `nerd init`. `nerd experiment open [PATH]` checks
  that an experiment loads and lists it in recent experiments;
  `nerd experiment list` shows recent experiments.
- `nerd config where KEY` prints a setting's value, its source and file, and
  what it overrode.
- `nerd executor show NAME` prints every resolved field of an executor with
  its source.
- `nerd doctor` has a settings section that checks the user config and the
  lab.
- `experiment.toml` accepts `[experiment] owner` and `experiment_id`, and a
  `[defaults.<workflow>]` table.
- `nerd.ids` has an `experiment` kind (`exp_` + UUIDv7).
- Every settings command takes flags and `--json`, and works without a
  terminal.
- **Setup questions.** In a terminal, `nerd setup` without `--name` or
  `--netid` asks for your name, NetID and lab folder (previewing what the
  lab brings, or offering `lab init`). Then it asks "Do you run jobs on
  Quest?" and ends with a plain doctor summary and one next step. The Quest
  questions, shared with `nerd executor add`:
  - finds an SSH alias in `~/.ssh/config`, or appends a `Host quest` block
    with ControlMaster after a yes; never a password;
  - tests the connection with `ssh -o BatchMode=yes ALIAS true`, with a
    log-in-once retry hint;
  - asks for the allocation and resources, and offers the newest
    Singularity module from `module -t avail`;
  - creates the `/scratch/<netid>` folders with `mkdir -p` after a yes.
  See [setup](docs/cli/setup.md#the-quest-questions) and the rewritten
  [Quest guide](docs/guides/quest-new-user.md).
- nerd asks questions only when standard input and output are terminals and
  neither `--no-input` nor `NERD_NO_INPUT` is set (`--json` never asks).
  Otherwise a missing answer exits 2 naming its flag. Every change to the
  shared `lab.toml` needs a yes in a terminal or `--yes`.
- `nerd executor add NAME` adds an executor, or your own settings for one
  the experiment or lab defines. Shared fields go to the experiment or the lab
  (`--scope`), personal ones to your user config. Without a terminal it
  writes only what the flags say:
  `nerd executor add quest --preset quest --netid abc123 --ssh-host quest --no-input`.
- `nerd executor list`, `nerd executor test NAME [--offline]` and
  `nerd executor remove NAME [--scope experiment|lab|user]`.
  - `test` checks SSH, Slurm, the remote folders, the container runtime and
    the ShapeMapper image, and creates nothing.
  - `remove` puts the experiment's default executor back to `local` when it
    goes.
- `nerd defaults show [STEP]`, `nerd defaults set STEP KEY=VALUE...
  [--unset KEY] [--scope experiment|lab]` and `nerd defaults edit STEP`.
  - `show` lists each option with its value, source and meaning.
  - `set` checks dotted keys against the step spec, with did-you-mean.
  - `edit` is a form built from the spec, in a terminal.
  - Writes keep the file's comments outside the changed table.
- `nerd.prompts`: `interactive()` and thin questionary wrappers (`text`,
  `integer`, `number`, `confirm`, `select`, `checkbox`, `path`,
  `edit_form`). Tests drive them with a prompt_toolkit pipe input. New
  dependency: `questionary>=2.0`.
- **`nerd ui [--experiment PATH] [--port 8424] [--host 127.0.0.1]
  [--no-browser]`** serves nerd's local web API (`nerd.api`, under `/api`;
  OpenAPI at `/api/docs` and `/api/openapi.json`) and, once wave 4.6 builds
  it, the web UI. It opens the named experiment (or the one you are in)
  first and binds 127.0.0.1. `nerd webui` is unchanged. See
  [docs/cli/ui.md](docs/cli/ui.md).
- Web API routes for who and where and for running steps:
  `GET /me`, `/experiments`, `/experiments/{e}`, `/experiments/{e}/inputs`,
  `/specs/{step}`; `POST /executors/{name}/check` (connect and list the
  remote base folder, at most 10 s); `POST /experiments/{e}/run` (mirrors
  `nerd run STEP`: a dry run, or the task's ID at once while the run goes on
  in the server); `GET /experiments/{e}/tasks` (everyone's), `/tasks/{id}`,
  `/tasks/{id}/logs`, `/results/{id}/log`; and `GET /experiments/{e}/events`,
  Server-Sent Events read from the store files without writing them.
- A new results table, **`mut_count_metrics`** `(result_id, name, value,
  units)`: a mut_count result's read and alignment metrics, by names that do
  not depend on the tool (`read_pairs`, `merged_pct`, `aligned_pct`,
  `median_depth`, ...). They are read from ShapeMapper's log and the profile
  when the result is recorded; a metric the tool does not report has no row.
  A store made by an earlier 0.3 build gets the table on its next write.
  See [the mut_count guide](docs/guides/probe-mutcount.md#mut_count_metrics).
- `run_step`, `submit_step` and the task service take `task_id=` to name a
  new task.
- **The review loop** as services (`nerd.services.review`,
  `nerd.services.progress`, `nerd.services.payloads`) and web API routes
  ([ui-handoff-v7.md §4](docs/design/ui-handoff-v7.md)):
  `GET /experiments/{e}/tree`, `/results`, `/accepted`, `/staged`,
  `/history`; `GET /results/{id}`, `/results/{id}/residuals`,
  `/results/{id}/kdeg-context`; `POST /results/{id}/accept|unaccept|reject`;
  `POST /experiments/{e}/staged`, `DELETE /staged/{id}`; and
  `POST /experiments/{e}/groups/{g}/refit`. The event stream adds `event`
  and `staged` messages.
- **Accept, unaccept and reject** set a result's pick, as `nerd results pick`
  and `reject` do, and record a history event. Accepted is computed, never
  stored: a result is accepted when it is the *current version* of its
  lineage (the highest usable version that is not rejected) and its owner
  picked it. A mut_count result that completed with no QC warning counts as
  accepted without a pick. A newer version needs a new verdict; accepting
  an older one is refused, and rejecting the newest makes the one before it
  current again. Only the owner gives a verdict.
- Two new results tables. **`staged_exclusions`**: the samples (time points)
  and points (sample, site, valtype) a person staged to leave out of a
  group's next fit. A refit turns them into the new version's `exclude` and
  `outliers`, and deletes them once its result is usable.
  **`events`**: the review history (accept, unaccept, reject, stage_drop,
  unstage_drop, refit), append-only: triggers refuse UPDATE and DELETE. The
  history also lists every task, read from the task rows. A store made by
  an earlier 0.3 build gets both tables on its next write, and reads as
  having none of their rows until then.
- **Refit** (`POST /experiments/{e}/groups/{g}/refit`) starts timecourse on
  the group from your current version, with your staged drops and,
  optionally, a k_deg reference, as `POST /run` starts a run. The new result
  says what changed: the drops, median R² before and after, and the sites
  whose k_obs moved more than 1.5×.
- timecourse **`kdeg_seed: RESULT_ID`** seeds the global fit's k_deg from a
  timecourse result (its global k_deg), an `nmr_kinetic_fit` result (its
  degradation rate) or a tempgrad Arrhenius fit (`RES_ID[:TARGET]`, at the
  group's temperature), of the same experiment. It is recorded as a
  `kdeg_seed` use; it and `engine_options.initialize_kdeg_arrhenius` cannot
  both be set. timecourse **`notes:`** is a mapping stored with the
  result's settings and left out of its settings hash, so notes alone never
  make a new version.
- The global rounds record **`chi2_red`** (the global fit's SSE per degree
  of freedom over the free round's, on the same sites: about 1 when one
  shared k_deg fits as well as one per site) and **`n_sites_total`** (the
  sites the group selected) beside `n_sites`.
- **Review QC checks with packaged thresholds** (D4):
  `timecourse.residual_outlier_sd` (3.0), `kdeg_ci95_rel` (0.3),
  `global_sites_fraction` (0.5), `global_chi2_red` (1.5) and
  `kdeg_reference_fold` (2.0), warn levels. No run observes them, so they
  never change a result's status; the review shows them with where each
  threshold came from (experiment, lab or nerd's default). `nerd lab init`
  writes them into the new lab's `[qc]`, commented. `residual_outlier_sd`
  is a placeholder until the lab sets its own. See
  [docs/cli/qc.md](docs/cli/qc.md#review-thresholds).

### Changed

- A configured SIF (`container_sif`, `tool.container.sif`) is recorded with
  an `oci_digest` only when its file name carries that digest
  (`sha256-<hex>.sif`); before, every run recorded the default image's
  digest whatever file it ran.
- The Quest guide is now two: [Setting up nerd on a Mac for
  Quest](docs/guides/quest-setup.md), once per computer, and [Starting a new
  experiment](docs/guides/quest-new-experiment.md), which shows each step in
  the web app and in the Terminal side by side.
- `nerd init` (`nerd experiment new`) writes `owner` and `experiment_id`.
  - `owner` is your NetID, or your computer login before `nerd setup`.
  - It adds the experiment to the recent experiments in your user config.
  - An `experiment.toml` without these keys loads.
- Loading an experiment also reads your user config and, if you joined one,
  the lab. A user config or `lab.toml` that does not validate is now an error
  when an experiment loads. A joined lab folder that is missing or unreadable
  (not synced yet) is one warning naming the path, and nerd goes on without
  the lab's settings; `lab add` and `lab registry list` still fail.
- The cache hash and task signature leave out the executor fields a person
  sets for themselves (`host`, `netid`, `remote_base_dir`,
  `container_cache_dir`, `account`, `resources`, and the
  `NERD_SSH_HOST_<NAME>` alias), filled or not, so two people running the
  same analysis share one cache key. Runs whose hash included any of these
  (an `ssh_slurm` executor with a `host`, for example) miss the cache once
  after upgrading.
- `nerd.scheduler.profiles.load_executor_profile` takes
  `fill_user=True|False`. Validation passes `False`, so a missing NetID fails
  only when an executor is used. Profiles no longer pass `preset` or `netid`
  to the executor as options.
- The test suite never reads or writes the real home directory: `conftest.py`
  points `HOME` and `NERD_CONFIG` at temporary folders and stubs `ssh -G`.
- `nerd setup`: `--name` and `--netid` are no longer required. In a terminal
  it asks for them. Without a terminal it uses the saved values, and exits 2
  naming the flag when there are none.
- `[defaults.<workflow>]` in `lab.toml` and `experiment.toml` is checked
  against the engine's options even when it names no engine (the workflow's
  default engine is assumed), so an unknown `params` key is now an error when
  the experiment loads.
- **`nerd status`** marks each cell with its review progress, the states the
  web UI's sidebar shows: `✓` accepted, `●` ran (waiting for a verdict),
  `⚠` ran with warnings, `◐` partial, `…` running, `✗` failed, `·` not run,
  `⊘` excluded from the group's fit, `–` does not apply. A mut_count cell
  counts accepted samples (`✓ 7/7`). `--json` keeps each cell's `state` and
  adds `progress` (and a timecourse cell's `n_staged`). See
  [docs/cli/db-and-query.md](docs/cli/db-and-query.md).
- A QC check with no threshold in the experiment, lab or flags now falls
  back to nerd's packaged default, where it has one (only the review checks
  do); `nerd config where qc.WORKFLOW.CHECK.warn` names the source `default`.

## 0.2.0 (2026-11-15)

This release is a hard break. Configs, scripts and databases written for
0.1.x need the changes below; nerd reports each one with an error that names
the replacement, rather than silently doing something else.

### Breaking changes

**Paths (wave 2)**

- One path rule: a relative path resolves against the directory of the file
  it is written in (the YAML config for config values, the CSV sheet for
  values inside a sheet). There is no other base: not the working directory,
  not the output directory.
- `search_roots` is gone and is an error. Write each path relative to the
  file that contains it. NMR fit configs need no paths: they read the
  absolute trace paths `nmr_create` stored.
- `nerd run` refuses a config outside a nerd project unless `--db` is given,
  and finds the project from the config's location, not the working
  directory. Analysis YAML may not redefine the project identity.

**Workflow behaviour (waves 1–2)**

- `drop` changes only the listed samples. It used to reset every unlisted
  sample to `to_drop: 0`; set `replace_selection: true` to get that behaviour.
  `on_missing: error` now writes nothing.
- Tempgrad energies are in kcal/mol, for both Arrhenius and two-state melt:
  `activation_energy_cal_per_mol` → `activation_energy_kcal_per_mol` (and the
  `_err_` and Bayesian names); two-state `f`/`f_err` were kJ/mol.
- `reaction_time` is stored as a float instead of being truncated.
- The `ode_fit` timecourse engine is a placeholder; selecting it is an error.
- Python 3.12 is required.

**Database (waves 2–3)**

- The schema is versioned with numbered migrations; `nerd db migrate` backs
  up and upgrades an old database, and `nerd db info` is read-only.
- The views `probe_tc_fits_view` and `tempgrad_2statefit_params_view` are
  dropped. Use `v_probe_site_rates`, `v_probe_modrates`, `v_nmr_rates` and
  `v_tempgrad_fits` (unit-suffixed columns; see `nerd db schema`). The best
  probe fit per site is stored (`probe_tc_fit_runs.is_best`) and read by
  exports, the web UI and tempgrad.

**Statuses, exit codes and commands (wave 3, and wave 4's T6)**

- QC checks: a run is `completed`, `completed_with_warnings` (exit 3),
  `partial_success` (exit 2) or `failed`/`failed_qc` (exit 1). Exit 2 also
  means a usage error. `completed_with_warnings` counts as done for the
  cache, `task list`, the rollup and exports.
- The cache key includes a fingerprint of the input rows, so an identical
  config reruns when its inputs changed.
- `nerd status` is a project QC matrix; the hidden alias for `task show` is
  gone. `nerd doctor` checks the project, database, executors, ShapeMapper,
  R and FASTQs; the hidden alias for `plugin doctor shapemapper` is gone.

**Config keys (wave 4)**

Every workflow and engine has a spec (`nerd describe WORKFLOW`). Unknown keys
are errors at any depth, with a did-you-mean suggestion, and `nerd run` and
`nerd run --detach` validate the whole config before creating anything. CSV
header aliases in sample sheets (`rt` → `rt_protocol`, `r1` → `r1_file`, ...)
keep working. Old spellings are errors that name the replacement:

| Workflow | Old key | Use instead |
|---|---|---|
| `probe_timecourse`, `mut_count` | `rg_ids`, `reaction_group_ids`, `rg`, `reaction_group`, `rg_id`, `reaction_group_id` | `reaction_groups` |
| `probe_timecourse` | `RT_protocol` | `rt_protocol` |
| `probe_timecourse` | `engine_options.kdeg_initial`, `engine_options.log_kdeg_initial` | `engine_options.initial_kdeg`, `engine_options.initial_log_kdeg` |
| `probe_timecourse` | engine settings under `global_metadata` (`initial_kdeg`, `constrained_kdeg`, `global_profiled_bounds`, ...) | the same key under `engine_options` |
| `mut_count` | `threads` | `params.n_proc` (now passed to ShapeMapper as `--nproc`) |
| `mut_count` | top-level `amplicon`, `dms_mode`, `output_N7`, `output_parsed_mutations`, `per_read_histograms`, `unpaired_mode` | the same key under `params` |
| `mut_count` | `sample_names` | `samples` |
| `mut_count` | `dry_run` (config key) | `nerd run mut_count CONFIG --dry-run` |
| `mut_count` | `plugin: shape_mapper` / `shape-map` / `shape` | `plugin: shapemapper` |
| `mut_count` | `tool.container.reference` | `tool.container.image` |
| `drop` | `sample_name`, `sample_names` | `samples` |
| `drop` | `samples_yaml`, `samples_config`, `config`, `config_path`, `yaml` | `samples_file` |
| `nmr_kinetic_fit` | `reaction_ids`, `reactions`, `select` | `nmr_reactions` |
| `nmr_kinetic_fit` | `fit_params` (no plugin read it) | `plugin_options` |
| `create` | `sample`, `construct`, `buffer`, `sequencing_run` | `samples`, `constructs`, `buffers`, `sequencing_runs` |
| `tempgrad_fit` | `filters.temperature_ge`, `filters.temperature_le` | `filters.temperature_min`, `filters.temperature_max` |
| `tempgrad_fit` | `filters.probe_conc`, `filters.rg_label`, `filters.buffer_name`, `filters.species` | `filters.probe_concentration`, `filters.reaction_group`, `filters.buffer`, `filters.substrate` |
| `tempgrad_fit` | `filters.temperature_threshold_c`, `engine_options.melt_threshold_c`, `engine_options.temperature_threshold_c` | `filters.melt_threshold_c` |
| `tempgrad_fit` | `engine_options.min_points` | `filters.min_points` |
| `tempgrad_fit` | `engine_options.group_by`, `.outliers`, `.seed_from_fit`, `.model`, and `filters.data_source` | the top-level key |
| `tempgrad_fit` | `use_probe_tc` | `data_source: probe_tc` (or `nmr`) |
| `tempgrad_fit` | `group_by` values `probe_conc`, `rg`, `rg_label`, `construct_id`, `buffer_id`, `nt`, `nt_base`, `protocol`, ... | `probe_concentration`, `reaction_group`, `construct`, `buffer`, `nt_id`, `base`, `rt_protocol` |
| `tempgrad_fit` `series[]` | `label`, `temperatures`, `temp_c`, `k_values`, `errors` | `series_id`, `temperature_c`, `rates`, `rate_errors` / `response_errors` |

Keys that nothing read are now errors: `create.source`,
`mut_count.reaction_group_id`, `mut_count.rg_id`, `probe_timecourse.filters`,
`tempgrad_fit.aggregate`, `lmfit_deg` plugin options (it takes none) and
`arrhenius_python`'s `weighted`. `drop.replace_selection` is accepted.

### Added

- `nerd describe [WORKFLOW | --engine NAME] [--json]`: every key with its
  type, default, units and meaning; `--json` emits JSON Schema.
- `nerd config init WORKFLOW` writes a commented template: required keys
  set, optional keys commented out with their default.
- `nerd run ... --dry-run [--json]` validates and shows what would be
  selected (samples, reaction groups, sites and points, reactions, series,
  and mut_count's ShapeMapper commands) without writing a row or directory.
- `nerd --version`.
- User errors (config, path, selection, QC table) print one line and a hint;
  other failures print one line and "re-run with --verbose for the
  traceback". Tracebacks appear only under `--verbose` (and in run logs).
- Generated reference docs (`docs/reference/`) and `AGENTS.md`, from the specs.
