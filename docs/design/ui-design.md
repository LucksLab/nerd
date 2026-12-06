# nerd web UI: design (wave 4.6)

This answers [ui-brief.md](ui-brief.md). The clickable prototype is in [prototype/](prototype/). It runs on the brief's fixtures and needs no build step.

```bash
python docs/design/prototype/build_fixtures.py   # after the fixtures change
python -m http.server 8765 --directory docs/design/prototype
```

Then open <http://127.0.0.1:8765/>. Opening `index.html` straight from disk also works in most browsers.

The prototype is plain JavaScript so it can run without Node. The real UI is Svelte 5 (brief §8). Port the layout, states and behaviour from it, not its code structure. All plotted values are synthetic.

## 1. Answers to the open questions (brief §11)

| Question | Decision |
|---|---|
| Status matrix or list of groups? | **Matrix.** Reaction groups are rows; mut_count, timecourse and tempgrad are columns. A mut_count cell shows one small bar per sample, so a single failed or warned sample is visible inside a group. A tempgrad result belongs to a series, not a group, so its cell lists the series the group belongs to. NMR reactions get their own small matrix below. Each cell links to Review (or to Run when nothing has run). |
| Version trees without overwhelming v1-only users | **Show a version only when there is a choice.** With one result, the side panel says "ekc · v1" and nothing else. With more, it lists versions grouped by person, marks the most recent, and puts a **compare** button on each row. Overview chips say `ekc v1–v2` only when someone has more than one version. The "uses" tree appears as links in the side panel, one level at a time, not as a drawn tree. |
| Where does comparison live? | **In Review**, as a mode, not a separate screen. "compare" next to a version overlays it on the plots (series colours replace nucleotide colours). "Compare with a result from another group…" opens a picker. Across projects, compare starts from Lab › Saved results and uses the same plot frames. |
| Wizard or spreadsheet for Create? | **Both.** A step rail on the left (seven steps, each showing done or issue) that you can jump around in freely. The work happens in a spreadsheet grid on steps 2–4. Nothing is locked until "Create". |
| Endpoint tempgrad | The endpoint group's tempgrad view has a two-way switch: **reactivity vs T** and **rate from endpoint vs T** (k = −ln(1 − f)/t). A note states the assumption. |

## 2. Screen map and navigation

```
first run (1→4) ──▶ Projects (Home) ──▶ Project ─┬─ Overview   (matrix · activity · next actions)
                        │                        ├─ Create     (step rail + grid; owner edits, others read)
                        │                        ├─ Run        (Set up | Tasks)
                        │                        ├─ Review     (step · subject list · plots · versions · filmstrip)
                        │                        └─ Lab        (Save to lab | Saved results | Registry)
                        ├──▶ Lab (no project: Saved results, Registry)
                        └──▶ Settings (⚙ from any screen)
```

- **App bar** (dark, always visible): `nerd` › Projects › *project* with a role badge (owner, or "collaborator · owner smf"). The module strip sits centred: **Overview · Create · Run · Review · Lab**, as in Lightroom. Right side: tasks indicator ("1 running", which opens Tasks), Quest status dot, theme, settings.
- **The URL is the state.** Every view, filter, selection, compared result, chosen site, zoom and hidden base is in the hash, for example `#/p/EKC.07.00.001/review?group=37_4&step=timecourse&cmp=614e8e&site=9`. In Svelte, use the same scheme with a router store. Result ids in URLs use the global id.
- **Cross-links:** a matrix cell opens Review or Run filtered to it. Overview's "Next" card holds the next actions (re-run failed, fit unfit groups, save picks). A finished task links to its results. Review's "Re-run…" opens Run prefilled. A failed task offers "exclude sample and re-run".
- **Background work:** submitting adds a task and shows a toast at once. Later toasts report the state changes (queued → running → collecting → finished), with a link to review the results. Nothing blocks.

## 3. Screens (wireframe notes)

Each screen exists in the prototype. These notes add what it can't show.

### 3.1 First run
Four steps in a centred card, with a pill progress row. In Join the lab, a table shows what the lab brings. The Quest step has a "Test connection" button. When the test fails because of Duo, it shows the fix: "run `ssh quest` once in Terminal, then test again". You can skip Quest.

### 3.2 Projects (Home)
Project cards show name, title, path, owner avatar, last activity, counts, running tasks and "⚑ N picked, not saved to lab". The side column has the Lab entry. Actions: Open folder…, New project.
- **Empty:** a dashed box: "No projects on this computer yet. Open a project folder someone shared, or start a new one."
- **Error:** the project can't be read, for example because Dropbox is still syncing. An inline error names the file and offers Retry. The prototype shows this when you open SMF.03.002.

### 3.3 Overview
Header: owner, your role, lab, Quest. Status matrix (§1), NMR matrix, the "Next" card, and the activity feed (who, step, scope, where, state, results, message).
- **Loading:** skeleton rows in the matrix (`.skel`).
- **Empty project:** the matrix is replaced by "No inputs yet. Create samples →" for the owner, and "The owner hasn't added inputs yet" for others.

### 3.4 Create
Step rail: Load · Read names · Fill columns · Reaction groups · Registry check · Check · Preview and create. A "draft saved · 2 min ago" tag sits at the top. The draft is the same file `nerd create samples` uses (`.nerd_sample_draft.json`), so a draft can be continued in either.
- Read names: an editable pattern with token chips, a live parse table, "matched 85/86". Unmatched rows are tinted and give the reason.
- Fill columns: select rows, then set one column for all of them. Single cells are editable. A value not in the registry turns red with a did-you-mean.
- Reaction groups: one row per group with its label, `varies`, its fixed value and its ladder as chips. Untreated samples have dashed chips.
- Registry check: an inline add form. Check: each problem with its row and one-click fixes.
- **Collaborator:** the same screens read-only, with a lock notice: "Only ekc can change inputs in this project."

### 3.5 Run
Two tabs: **Set up** and **Tasks**. Set up follows the order of the decisions:
1. Pick subjects: a table with per-step status and quick filters (All, Not yet counted, Counted but not fit, Failed).
2. Settings: a form generated from the step spec. Each field shows its name, its source badge (built-in, lab, project), "● changed" when it differs from the default, units, and help text. "This run only" or "save as project default".
3. What it uses: per sample, a version picker (most recent by default). A checkbox excludes the sample from this run.
4. Where it runs: this computer or Quest.
5. Dry run: counts, results it will make, the new version label (`ekc v3`), the CLI command, and Submit.

Tasks: a table of tasks. A row opens a drawer with logs, the results the task made, report.html and qc.json. A failed task gets fix buttons.
- **Quest unreachable:** the Quest option is disabled with the reason. Local runs still work.

### 3.6 Review
Three columns plus a filmstrip:
- **Left:** step switcher, reaction groups (⚑ when picked), and temperature series.
- **Centre:** title (subject), meta (step · version · age · compared with), QC badge and flag, then the plots.
- **Bottom filmstrip:** the samples of the group (mut_count) or the time groups (timecourse). Each card has a sparkline, flag, QC, and the version count when above one. ← → move along it.
- **Right:** versions by person (most recent, "in lab" ◆, compare, flag), QC checks with thresholds, settings, uses (as links), and actions (re-run with changed settings, exclude a sample and re-run).
- **Marking:** P / X / U, or click the flag. Marking someone else's result shows "Only smf can mark this result."
- **No result:** "No timecourse result for 80_3 yet. Run timecourse on 80_3." If the last attempt failed, the failure and a link to its logs appear below.

### 3.7 Lab
- **Save to lab:** your picked, unsaved results, each with what it will bring ("7 mut_count + inputs", "(2 already in lab)"). One button saves them all. With many results (30 NMR fits, for example), group the rows by step and collapse each group to a count. The prototype doesn't do this yet.
- **Saved results:** filter row (construct, buffer, additive, probe, temperature, step, person), and a table across projects. Select two or more of the same step to compare. **Remove** appears only on your own results. If others use one, a dialog lists them and offers "Remove with N dependents".
- **Registry:** tabs for constructs, buffers, additives, probes and people, each with an "Add" button.

### 3.8 Settings
Sections: You, Lab, Project defaults, Quest. Each row shows the key, the value, **where it comes from** (your settings, project, lab, built-in), what it overrides, and the matching `nerd config where KEY`. "Test Quest" is at the top.

## 4. Component inventory

| Component | Notes |
|---|---|
| App bar + module strip | dark band, current module bright and bold, role badge |
| Status badge | glyph + label + colour: ✓ completed, ! warnings, ◐ partial, ✕ failed, dashed ring = not run, pulsing = running, ring = queued |
| Per-sample dot strip | one 8×14 bar per sample, coloured by QC |
| Version chip | `ekc`, `ekc v1–v2`; bold for you; ◆ when saved to lab |
| Version list | grouped by person; most recent · viewing · compare · flag |
| Pick flag | ⚑ picked (filled ink), ✕ rejected (red outline), empty; dimmed and locked on others' results |
| Person | avatar (initials, fixed colour per person) + netid |
| Data table | sticky header, sortable, row select, filters above (the real UI keeps Tabulator) |
| Spreadsheet grid | editable cells; bulk-set bar; filled cells tinted; invalid cells red |
| Step rail | numbered, with done (✓) and issue (!) states, each with a one-line summary |
| Spec form field | name, source badge, "● changed", input with units, help line |
| Plot frame | title, subtitle with units, controls, hover toolbar (data, SQL, Py, image), legend row, scroll area |
| Filmstrip card | label, sub-label, sparkline, QC, flag |
| Task row + drawer | state, step, scope, by, where, results, logs, fix actions |
| Toast | icon, bold title, link; for task state changes and copies |
| Notice | neutral, warning, error and lock variants |
| Empty / loading / error | dashed box with one next action; skeleton shimmer; inline error with retry |
| Modal | for destructive actions only (remove from lab) |

## 5. Visual tokens

Defined as CSS custom properties at the top of [prototype/index.html](prototype/index.html), with light and dark values.

- **Type:** system sans (`system-ui, -apple-system`), 13 px base; 20 / 15 / 13 / 12 / 11 px. Monospace for names, paths, keys and sequences. Tabular figures in tables and on axes.
- **Spacing:** 4 · 8 · 12 · 16 · 24 · 32. Radii 4 / 8 / 12.
- **Surfaces:** page `#f6f6f4` / `#0b0b0b`, surface `#fff` / `#191919`, hairlines at 10 % ink. App bar `#1d1d1f`.
- **Accent** (selection, primary buttons, "you"): violet `#5b3fd6` / `#9887ef`. It is deliberately not a data colour.
- **Status** (reserved, always with a glyph and label): good `#0aac23`, warning `#fbb315`, serious/partial `#f18a59`, failed `#dc3c3d`, not run `#c9c9c6`, running = accent.
- **Nucleotides:** A `#257de0` blue, C `#f47230` orange, G `#00b894` aqua, U neutral grey `#a3a3a3` (dark mode: `#338ced`, `#e76624`, `#00a888`, `#6f6f6f`). A, C and G pass the dataviz validator for all pairs (worst colour-blind ΔE 12.6). A fourth hue cannot pass all pairs, so U is neutral. That also fits DMS, which reacts mainly with A and C. The base letter under each bar is the second cue.
- **Comparison series:** categorical slots 1–3 (blue, orange, aqua). In compare mode they replace nucleotide colours.
- **Magnitude** (structure colouring): one blue ramp, `#cce3fd` → `#0e3d7e`. **Difference:** blue (first result higher) vs red (second higher), with a neutral zero.

## 6. Chart specifications

Shared by every plot: a plot frame (§4), 2 px lines, markers of 8 px or more with a 2 px surface ring, bars 2 px apart with rounded data ends, recessive grid, and a hover tooltip on every mark. Units always appear in the subtitle or on the axis. There is no dual axis, and a legend is shown whenever there are two or more series. Copy data, SQL and Python reproduce the plot from `nerd query`.

| Plot | Step | Encoding | Interaction |
|---|---|---|---|
| Reactivity along the sequence | mut_count | bar per nucleotide (x = site, y = modification rate), coloured by base; untreated (−) as a 2 px ink tick over each bar; dashed rule at site 1; base letters and every 10th site on the axis | 1× / 2× / 4× zoom with horizontal scroll; click a legend base to hide it; compare = paired bars or difference bars |
| Reactivity on the structure | mut_count | RFview diagram, nodes coloured by the blue magnitude ramp, with a gradient legend | hover shows the value; click links the site to the bar chart |
| Read depth | mut_count | thin bars along the sequence | hover |
| Rates along the sequence | timecourse | dot per site, y = k<sub>obs</sub> (1/s) on a log axis labelled in decades, ±1 s.e. whisker, coloured by base | click a site to set the time-course plot; compare = two offset series |
| Time course | timecourse | modification fraction vs reaction time (h): filled dots for treated (+), hollow for untreated (−), fitted curve as a 2 px line | site picker; compare adds the second fit |
| Melting temperature along the sequence | tempgrad | dot per fitted site, y = T<sub>m</sub> (°C) | click a site to set the Arrhenius plot |
| Temperature dependence | tempgrad | ln k vs 1000/T (1/K), with a °C scale on top, ±s.e. whiskers, dashed rule at T<sub>m</sub>; a second view shows the two-state melt curve | points link to the timecourse result they come from |
| Endpoint series | tempgrad (endpoint group) | reactivity vs T, or k from endpoint vs T (log) | switch between the two views |
| NMR rates vs temperature | nmr_kinetic_fit | k (1/s, log) vs T (°C); degradation and adduction as two series; replicates offset; ± error | hover shows reaction, substrate and version |

Large projects (1,131 samples, 300 nt): the filmstrip virtualises, the bar chart keeps a minimum bar width and scrolls, and the matrix groups rows by temperature with collapsible sections.

## 7. Not covered by the prototype
Search (`/` shows a toast only), registry add forms other than additives, the NMR part of Create, the melt-curve view, cross-project compare from Lab, the loading skeletons, and the RFview embed (a schematic hairpin stands in).
