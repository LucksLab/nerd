# nerd web UI: design brief

This brief hands the web UI design (wave 4.6) to a separate design session. It describes what the UI is for, the words it uses, the screens it needs, and the data each screen shows. It does not prescribe the look.

Status: written 2026-12-05. The data model it describes is being built in wave 4.5. The API does not exist yet. `docs/design/fixtures/` holds example data in the shapes the API will return.

## 1. What nerd is, and who uses it

nerd turns RNA chemical-probing experiments (DMS and similar probes, read out by sequencing) and NMR kinetics into rates and thermodynamic parameters. It records every step in a database.

- **Users:** members of one lab (about 10 people), most of them wet-lab scientists. Some are comfortable in a terminal; some are not. The UI must be complete enough that someone who never opens a terminal can import, run, review and save to lab.
- **Where it runs:** on each person's own computer (macOS mostly), as a local server opened in the browser (`nerd ui`, or `/ui` from the nerd shell). Heavy jobs (ShapeMapper) run on the university cluster, Quest, over SSH. A shared lab server may come later. Nothing in the design should assume it, and nothing should rule it out.
- **Where data lives:** experiment folders and the lab folder are in Dropbox, synced to everyone.
- **Three front ends, one behavior:** the command line (scripts and AI agents), the nerd shell (people in a terminal) and the web UI all call the same functions. Every UI action has a CLI command, and the UI should name actions with the same words.

## 2. Glossary (use these words in the UI)

| Term | Meaning |
|---|---|
| **lab** | The shared Dropbox folder: lab settings, the registry, and results saved to lab. |
| **registry** | Lab-wide entries anyone can add: constructs, buffers, additives, probes, people. |
| **experiment** | A folder with nerd data. One owner. Anyone with folder access can run steps in it. |
| **inputs** | What the experiment owner enters: sequencing runs, samples, reaction groups, NMR reactions. |
| **sample** | One probing reaction and its pair of FASTQ files. |
| **reaction group** | Samples that vary one declared condition: time (a time course at one temperature), temperature (endpoint series), probe concentration, or an additive's concentration (titration). |
| **sequencing run** | Always written in full. Never shortened to "run". |
| **additive** | A ligand, metal or other component added to a reaction, with a concentration. |
| **step** | mut_count, timecourse, tempgrad, nmr_kinetic_fit. |
| **result** | The output of one step: a **mut_count result** (one sample), a **timecourse result** (one reaction group), a **tempgrad result** (one temperature series), an **nmr_kinetic_fit result** (one NMR reaction). Each result records who made it, its version, its settings, and which inputs and results it **uses**. |
| **version** | v1, v2, … when the same person re-runs the same step on the same sample, group or series. Other people's results sit alongside with their own versions. Views default to the **most recent**. |
| **task** | One execution: queued, local or on Quest, with logs. One task can make many results (mut_count on a 7-sample group makes 7 mut_count results). |
| **pick / reject** | A person's marks on their own results during review (as in Lightroom). |
| **save to lab** | Copy picked results, plus what they use, into the lab folder. Saved results are final and never edited. |
| **remove** | Delete a saved result from the lab. Only the person who saved it can remove it, and not while other saved results use it. |

Avoid: "project" (say "experiment"; nerd 0.2 called it a project), "analysis" (too vague; name the step), "parent" (say "uses"), "publish" or "deposit" (say "save to lab"), and "run" for a result.

## 3. The hierarchy

```
Lab (shared folder)
├─ registry ...... constructs · buffers · additives · probes · people      anyone adds
└─ saved results . final, never edited; the person who saved one can remove it

Experiment (folder, one owner)
├─ inputs (owner) ... sequencing runs · samples · reaction groups · NMR reactions
└─ results (anyone; each person's in their own file)
     mut_count result ......... one sample
     timecourse result ........ one reaction group; uses one mut_count result per sample
     tempgrad result .......... one temperature series; uses several timecourse results
                                (one per temperature), or the mut_count results of an
                                endpoint group, or several nmr_kinetic_fit results
     nmr_kinetic_fit result ... one NMR reaction
```

For one reaction group, the results form a tree. Paths can stop at any step:

```
reaction group 25_1 (7 samples)
  sample A ── mut_count: ekc v1, ekc v2, smf v1
  sample B ── mut_count: ekc v1
  …
  timecourse on 25_1:  ekc v1 (uses each sample's most recent mut_count)
                       smf v1 (uses smf v1 for sample A, ekc v1 for the rest)
tempgrad "4U_wt, pH6.5_A, 10–80 °C":
  ekc v1 uses timecourse: 10_1 ekc v1, 15_1 ekc v1, 25_4 smf v1, …
```

Comparisons happen within one step type: two mut_count results, two timecourse results, or two tempgrad results, chosen by the user. Inside an experiment, comparisons use working results. Across experiments, they use results saved to lab.

## 4. Models to borrow from

| Product | What to borrow |
|---|---|
| **Lightroom** | The module strip across the top (Library → Develop → Export) as the experiment's steps, **Create → Run → Review → Lab**. The grid with pick/reject flags and keyboard flagging (P / X / U) for Review. The filmstrip as a way to move through samples or groups while a detail view stays open. |
| **Obsidian** | An experiment is a folder you open. A vault switcher (recent experiments, open folder, new experiment) as Home. |
| **Claude Cowork / Claude Code** | An experiment page with its context and an activity feed. Background tasks that report when they finish. |
| **BaseSpace** | Experiment → samples → analyses lists, with clear ownership and the ability to clear out old results. |

## 5. Screens

Each screen lists its purpose, what it shows, and its actions with the matching CLI command.

### 5.1 First run (once per computer)
Shown when there is no user configuration.
1. **Who you are:** name, NetID.
2. **Join the lab:** pick the lab folder (Dropbox). Show what joining brings: Quest account and partition, ShapeMapper defaults, QC thresholds, registry size.
3. **Quest connection:** SSH alias (found in `~/.ssh/config`, or offer to add one), a connection test with a clear "log in once in a terminal" step if it fails, scratch folders. This can be skipped and done later.
4. **Done:** leads to Home.

CLI: `nerd setup`, `nerd lab join PATH`, `nerd executor add quest`.

### 5.2 Home (experiments)
- Recent experiments: name, owner, last activity, counts (samples, groups, results), running tasks, unsaved picks.
- Open folder…; New experiment (pick an empty folder, give a name; the owner is you).
- An experiment owned by someone else opens normally. The UI shows that you can run steps but not change inputs.
- Lab entry point (5.7).

CLI: `nerd experiment list | new | open`.

### 5.3 Experiment overview
- Header: experiment name, owner, your role (owner or collaborator), lab, Quest status.
- **Status matrix:** reaction groups as rows, steps as columns (mut_count, timecourse, tempgrad). Each cell shows done / partial / failed / not run, with who ran it and how many versions exist. This is the experiment's map; clicking a cell goes to Run or Review filtered to it.
- Activity feed: tasks started and finished, results picked, results saved to lab, with people's names.
- Module strip: Create · Run · Review · Lab.

CLI: `nerd status`, `nerd task list`.

### 5.4 Create (inputs; owner only)
The current web UI's sample builder, reorganized as steps. Collaborators see it read-only.
1. **Load:** a FASTQ folder on this computer, or a Quest path. Or load a sample sheet (CSV) or an earlier recipe.
2. **Read names:** nerd proposes a filename pattern from example names. The user edits the pattern and sees a live table of how each name parses, with "matched 76/78, 2 unmatched".
3. **Fill columns:** set values for many rows at once (probe, concentration, RT, buffer, additives, sequencing run). Offer choices from the registry. Edit single cells in a spreadsheet grid.
4. **Reaction groups:** groups are proposed from the parsed names. For each group, show its declared `varies` (time, temperature, probe concentration, additive) and its ladder (for example the time points in seconds). Split, merge, relabel.
5. **Registry check:** constructs, buffers or additives not yet in the lab registry are listed with an inline "add to registry" form (paste a sequence or pick a FASTA; buffer name, pH, components).
6. **Check:** every problem with its row, and a fix where possible.
7. **Preview and create:** N samples, M groups, a time ladder per group, both FASTQ files found. One button creates everything, all or nothing.
- The in-progress state is a **draft** shared with the terminal wizard (`nerd create samples`). Work started in one can be continued in the other. Show "draft saved" state and last edit.
- Also under Create: NMR reactions; browsing and correcting existing inputs.

CLI: `nerd create samples DIR|SHEET`, `nerd create nmr`, `nerd create group`, `nerd lab add construct|buffer|additive`.

### 5.5 Run (steps)
- **Pick what to run:** a table of reaction groups (or samples, or NMR reactions) with their status per step. Quick filters: "not yet counted", "counted but not fit", "failed". Select rows.
- **Pick the step and its settings:** a form generated from the step's specification (each option with its meaning, units and default). Defaults come from the lab and experiment. Show which values differ from the defaults. Offer "use for this run only" or "save as experiment default".
- **Choose what it uses:** for timecourse and tempgrad, which earlier results feed it. Default: the most recent result for each sample or group. A per-row override opens a version picker. For tempgrad, choose which reaction groups form the temperature series.
- **Exclude samples:** uncheck samples within a group. This replaces the old experiment-wide "drop".
- **Where it runs:** this computer or Quest.
- **Dry-run summary, then submit:** counts, ShapeMapper commands, estimated jobs.
- **Tasks:** queued, running, awaiting collection, finished, failed. Logs, QC status, and the `report.html` for each. A finished task links to the results it made.

CLI: `nerd run STEP --missing | --groups … | --samples … | --exclude … | --set … | --uses …`, `nerd task list | show | logs | collect`, `nerd defaults show | edit | set`.

### 5.6 Review (results)
The heart of the UI and the most visual screen.
- **Navigate:** by reaction group (filmstrip or list), then by step. For each subject, show its results as versions per person (most recent selected).
- **QC:** each result shows its QC status (completed, warnings, partial, failed) with the checks that fired.
- **Plots** (desktop, interactive, linkable):
  - **Reactivity along the sequence:** bars per nucleotide for a mut_count result. Treated vs untreated. A, C, G, U coloured or filtered. The sequence is long enough (80–300 nt) that the bar chart needs horizontal scroll or zoom.
  - **Reactivity on the secondary structure:** an RNA structure diagram coloured by reactivity (the current UI has a prototype).
  - **Time courses:** modification fraction vs time for chosen nucleotides, with the fitted curve.
  - **Rates along the sequence:** kobs per nucleotide for a timecourse result, with error bars.
  - **Temperature dependence:** ln k vs 1/T (Arrhenius) or the melt curve per nucleotide for a tempgrad result.
  - **NMR:** traces and fitted curves; k vs temperature.
- **Compare:** choose two or more results of the same step type (any person, any version) and overlay or difference them.
- **Mark:** pick or reject each result (keyboard P / X / U). Only your own results can be marked.
- **Act:** re-run with changed settings (opens Run prefilled; makes a new version), exclude a sample and re-run.
- Each plot offers: copy data, copy SQL, copy Python (the query that reproduces it), save image.

CLI: `nerd results list | show | pick | reject`, `nerd query`, `nerd export`.

### 5.7 Lab
- **Save to lab:** your picked results not yet saved, with what each uses (the results and inputs that will be saved alongside). One button saves them.
- **Browse saved results** across all experiments and people: filter by construct, buffer, additive, probe, temperature, step, person. Compare saved results at one step level (for example tempgrad results for the same construct from two experiments).
- **Remove:** only your own saved results. If others use one, list them and offer "remove with dependents" after confirmation.
- **Registry:** browse and add constructs, buffers, additives, probes.

CLI: `nerd lab save | remove | list | add`.

### 5.8 Settings
User, lab, experiment and Quest (executor) settings, experiment defaults per step, QC thresholds. **Each value shows where it comes from** (your settings, lab, experiment, built-in default), because the same key can be set at several levels.

CLI: `nerd config where KEY`, `nerd executor list | test | show`, `nerd defaults edit`.

## 6. Across all screens
- **The URL is the state.** Every view (experiment, screen, filters, selected result, plot) can be copied as a link and reopened.
- **Ownership is visible.** Each result shows who made it. Controls that only the owner may use are hidden or explained for others ("only ekc can change inputs in this experiment").
- **Versions are quiet by default.** Show the most recent; a version switcher is one click away.
- **Units are always shown:** temperature in °C, time in s (displayed in min or h where readable), concentrations in M (displayed as mM or µM), energies in kcal/mol, rates in 1/s.
- **Long work runs in the background.** Submitting never blocks the UI; a notice appears when a task finishes.
- **Keyboard:** P / X / U to mark, arrow keys through samples and groups, `/` to search.
- **Read-only mode** for viewing someone else's experiment or the lab without risk.
- **Light and dark themes.**
- **Offline-safe:** all assets are bundled (no CDN). Quest being unreachable must not break anything that doesn't need it.

## 7. Data density to design for
- **Demo experiment** (`docs/design/fixtures/`): one construct (82 nt), 3 sequencing runs, 11 reaction groups at 10–80 °C with 7 samples each (78 samples), one buffer, DMS.
- **A real experiment:** the full demo sheet has 1,131 samples across 20 temperatures and dozens of reaction groups. Constructs range from about 80 to 300 nt.
- **Results:** each sample may have 1–5 mut_count versions; each group 1–5 timecourse versions from 1–3 people.
- **NMR:** 10–20 reactions at 5 temperatures with 1–2 replicates.

## 8. Technical constraints
- Svelte 5 + Vite + TypeScript, as a single-page app. Built files ship inside the Python package, so lab members never need Node.
- Talks only to the local nerd API (FastAPI, typed with OpenAPI). It holds no scientific logic of its own.
- Desktop first: 1280 px and wider. Phone layouts are not needed.
- Charts follow one palette and style across all plots (see the `dataviz` skill in Claude Code).
- Tables need sorting, filtering, multi-select and spreadsheet editing (the current UI uses Tabulator).

## 9. Fixtures
`docs/design/fixtures/` holds example data generated by `scripts/make_design_fixtures.py` from the demo inputs. The inputs (construct, buffer, sequencing runs, samples, groups) are the real demo metadata. **Every reactivity, rate and fit value is synthetic**, made to look plausible (DMS reacts mainly with A and C; the RNA thermometer melts around 45–55 °C). Each file says so in its `_note` field.

| File | Contents |
|---|---|
| `lab.json` | registry: construct, buffer, additives, probes, people |
| `experiments.json` | Home: recent experiments |
| `inputs.json` | sequencing runs, samples, reaction groups |
| `results.json` | mut_count, timecourse and tempgrad results, with versions, owners, uses, picks and QC |
| `nmr.json` | NMR reactions and nmr_kinetic_fit results |
| `tasks.json` | tasks for the activity feed |

The shapes are a proposal. The 4.5b API will settle them, and the fixtures will be regenerated to match.

## 10. What the design session should produce
1. A screen map (how screens connect) and the navigation model.
2. Wireframes for each screen in section 5, including empty, loading and error states.
3. A clickable prototype of the main path: first run → Home → Create → Run → Review → save to lab.
4. A component inventory (tables, version switcher, status matrix, plot frames, forms generated from specs, task cards).
5. Visual tokens: colour (including status and nucleotide colours), type, spacing.
6. Chart specifications for the plots in 5.6.

## 11. Open questions for the design session
- Is the status matrix (groups × steps) the right experiment overview, or should it be a list of reaction groups with progress?
- How should version trees be shown without overwhelming people who only ever have v1?
- Where does comparison live: inside Review, or as its own screen?
- How much of Create should be a wizard, and how much a spreadsheet?
- The tempgrad fit for endpoint groups is still open on the science side. Show both "reactivity vs temperature" and "rate derived from the endpoint vs temperature".
