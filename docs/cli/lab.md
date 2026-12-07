# lab

A **lab** is a folder everyone in the lab syncs (a Dropbox folder). It holds
the settings everyone shares and the lab registry:

```text
<lab>/
  lab.toml                 shared settings
  registry/constructs/     one YAML file per entry, named by its ID
  registry/buffers/
  registry/additives/
  registry/probes/
  registry/people/
  saved/                   results saved to the lab (later: one folder per person)
```

Nothing in the folder is a shared database. Every file is written whole, in
one step, by one person, so syncing it is safe.

None of the `nerd lab` commands prompts. Each takes flags and `--json` (only
JSON on standard output; on failure, `{"status": "failed", "error": ...,
"hint": ...}` and exit code 1).

## `nerd lab init PATH --name NAME`

```bash
nerd lab init "$HOME/LucksLab Dropbox/LucksLab/DataDrop/nerd_main" --name "Lucks Lab"
```

Run once, by whoever maintains the lab. Creates `PATH` if needed, `lab.toml`
(with commented examples), the five `registry/` folders and `saved/`, and
writes nerd's [built-in probes](#built-in-probes) (`prb_dms`, `prb_etoh`)
into `registry/probes/`. It refuses a folder that already has a `lab.toml`.
It does not join the lab: run `nerd lab join PATH` next.

`lab.toml` starts with nerd's five [review thresholds](qc.md#review-thresholds)
as `[qc.timecourse.*]` tables (k_deg CI +-30 %, fewer than 50 % of sites in
the global fit, reduced chi-squared above 1.5, k_deg reference outside
0.5-2x, and `residual_outlier_sd = 3`, which a comment marks as a placeholder
to revise). Edit them there for the whole lab. A lab made before 0.3 has none,
and the review then uses nerd's defaults, shown with source `default`.

## `nerd lab join [PATH]`

```bash
nerd lab join                # the Lucks Lab folder in your Dropbox, when found
nerd lab join "$HOME/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"
```

Without `PATH`, nerd looks for `LucksLab/DataDrop/nerd_main` (with a
`lab.toml`) in each Dropbox folder on this computer: the accounts in
`~/.dropbox/info.json` (and, for a team account, the team folder above
yours, such as `~/LucksLab Dropbox`), then `~/Library/CloudStorage/Dropbox*`
and `~/*Dropbox*`. `nerd setup` offers the same folder as its answer to the
lab question.

Checks that `PATH` (the folder, or its `lab.toml`) is a valid lab and records
it as `[lab] path` in your [user config](setup.md#the-user-config). When the
user config knows your name and NetID, it also adds you to
`registry/people/ppl_<netid>.yaml` (once). Joining another lab replaces the
previous one. `nerd setup --lab PATH` does the same.

Every experiment you open then uses the lab's executors, defaults and QC
thresholds, below its own settings, and `nerd create` adds the
definitions it imports to the lab registry.

A lab is optional. Without one, `nerd create` keeps the definitions it
imports in the experiment and warns that no lab is joined, and the built-in
probes cover `dms` and `etoh`.

If the lab folder later goes missing or cannot be read (for example,
Dropbox has not synced it yet on a new computer), experiments still load and
workflows still run: nerd prints one warning naming the path and leaves out
the lab's settings. A `lab.toml` that is there but invalid is an error. The
commands that act on the lab (`lab add`, `lab registry list`) fail until it
is back.

## `lab.toml`

```toml
[lab]
name = "Lucks Lab"
created_by = "abc123"
created_at = "2026-12-05T15:04:05Z"

# Shared executor fields. {user} becomes each person's NetID.
[executors.quest]
preset = "quest"
account = "b1044"
partition = "buyin"

[executors.quest.resources]
cpus = 8
memory = "32G"
time = "04:00:00"

# Analysis defaults, merged under each analysis YAML for that workflow.
[defaults.mut_count]
plugin = "shapemapper"

[defaults.mut_count.params]
dms_mode = true

# QC thresholds. An experiment's own [qc.<workflow>.<check>] replaces the lab's
# entry for that check.
[qc.mut_count.read_depth_median]
warn = 1000
fail = 100
```

| Table | Keys |
|---|---|
| `[lab]` | `name` (required), `created_by`, `created_at` |
| `[executors.NAME]` | Shared executor fields: `type`, `preset`, `host`, `remote_base_dir`, `container_cache_dir`, `container_runtime`, `container_sif`, `preamble`, `account`, `partition`, `qos`, `constraint`, `time`, `resources`, `env`, `stage_out`, `shared_filesystem`, `ssh_options`, `port`. `netid` is personal and is refused here. |
| `[defaults.WORKFLOW]` | A partial workflow block, checked against the workflow spec (`nerd describe WORKFLOW`). Keys a run requires may be left out. Relative paths resolve against the lab folder. |
| `[qc.WORKFLOW.CHECK]` | `warn`, `fail`, and the check's parameter if it has one (see [QC checks](qc.md)). |

Keys are strict: an unknown key is an error with a did-you-mean.

**Presets.** `preset = "quest"` fills in every field no layer sets from the
packaged Quest preset: `type = "ssh_slurm"`, `host = "quest"`,
`remote_base_dir = "/scratch/{user}/nerd-runs"`,
`container_runtime = "singularity"`,
`container_cache_dir = "/scratch/{user}/nerd-container-cache"`, and
`preamble = ["module load singularityce/4.3.1-gcc-8.5.0"]`. A preset applies
only when some layer names it.

Edit `lab.toml` by hand; everyone who has joined sees the change at their
next command. Check it with `nerd doctor` and `nerd executor show NAME`.

## The registry

Constructs, buffers, sequencing runs, additives, probes and people the lab uses. Anyone in the
lab can add entries. Each entry is one file named by its global ID:

| Type | ID | Example |
|---|---|---|
| construct | `con_` + 16 hex digits of the SHA-256 of the sequence (whitespace removed, upper case, U as T) | `con_6b9523c5ddd18723` |
| buffer | `buf_` + a slug of the name | `buf_schwalbe-bistris` |
| additive | `add_` + a slug of the name | `add_ztp` |
| probe | `prb_` + a slug of the name | `prb_dms` |
| person | `ppl_` + the NetID | `ppl_abc123` |
| sequencing run | `seq_` + a slug of the run name | `seq_260904-vh01990` |

Because the ID comes from the content, two people who add the same thing get
the same file. Adding an entry that is already there with the same content
does nothing (`unchanged`). The same ID with different content is an error
that lists each difference: registry entries other people use are never
changed in place.

```text
Lab add failed: buffer buf_schwalbe-bistris is already in the registry with different content: ph: 6.5 in the registry, 7.0 here; components: [50 mM bistris, 10 mM MgCl2] in the registry, [50 mM bistris] here.
hint: Registry entries are never changed in place: the ID comes from the name, so pick another name or use the existing entry (.../registry/buffers/buf_schwalbe-bistris.yaml).
```

### Built-in probes

nerd ships two registry entries: the probe `dms` (`prb_dms`, display name
DMS, solvent etoh) and the untreated control `etoh` (`prb_etoh`). A sample
sheet can name them without any probe definition, so a new user can import
before joining a lab. `nerd create samples` uses a built-in entry when no lab is
joined, and when the joined lab has no entry with that ID; a lab's own entry
always wins. Built-in entries show `added_by: nerd`. Importing does not write
them into a lab; `nerd lab init` writes them into each new lab.

### `nerd lab add construct|buffer|seqrun|additive|probe`

```bash
nerd lab add construct --name ZTP_WT --disp-name WT --fasta ztp_wt.fa
nerd lab add construct --name ZTP_WT --disp-name WT --sequence GGAUCCAAGUU...
nerd lab add buffer --name Schwalbe_bistris --ph 6.5 --component MgCl2=10mM --component bistris=50mM
nerd lab add additive --name ZTP --kind ligand
nerd lab add probe --name DMS
nerd lab add seqrun --run-name 260904_VH01990 --date 260904 --sequencer NextSeq --run-manager EKC
```

| Type | Options |
|---|---|
| construct | `--name` (required), `--disp-name` (default: the name), and the sequence from `--sequence` or `--fasta` (a file with one record). The sequence is stored as given, without whitespace. It compares as the ID does, so the same sequence typed in another case or with T for U is `unchanged` and the stored spelling is kept. |
| buffer | `--name`, `--ph` (0–14), and `--component NAME=CONC`, repeatable. Concentrations take a unit of `M`, `mM` or `uM` (`µM` also works) and are stored in mol/L as `concentration_m`; components are sorted by name, so their order does not matter. |
| additive | `--name`, `--kind ligand|metal|other`. |
| probe | `--name`. |
| seqrun | `--run-name`, `--date` (YYMMDD), `--sequencer`, `--run-manager`, all required. |

Every command also takes `--lab PATH` (default: the lab you joined) and
`--json`. `added_by` is your NetID from `nerd setup`, which is required.
People are added by `nerd lab join` and `nerd setup`, not by `lab add`.

A buffer entry, `registry/buffers/buf_schwalbe-bistris.yaml`:

```text
id: buf_schwalbe-bistris
type: buffer
name: Schwalbe_bistris
ph: 6.5
components:
- name: bistris
  concentration_m: 0.05
- name: MgCl2
  concentration_m: 0.01
added_by: abc123
added_at: '2026-12-05T15:04:05Z'
```

### `nerd lab import FILE_OR_FOLDER...`

```bash
nerd export entries --from-db OLD/.nerd/nerd.sqlite -o entries/
nerd lab import entries/ --dry-run
nerd lab import entries/
```

Adds the constructs, buffers and sequencing runs of [entry files](entries.md)
to the registry, all or nothing: one already there identically is
`unchanged`, one with the same ID and other content stops the import, naming
the file.

### `nerd lab registry list [TYPE]`

```bash
nerd lab registry list
nerd lab registry list buffers --json
```

Every entry, or those of one type (`construct`, `buffer`, `additive`,
`probe`, `person`, singular or plural), sorted by type then name. A file that
cannot be read is listed with its error rather than stopping the listing.
