# nerd web UI: v2 assessment

v1 ([ui-design.md](ui-design.md), [prototype/](prototype/)) covered every screen in the brief, but it felt ad hoc and busy. This note says why, what v2 changes, and which of those changes depart from the brief. The v2 prototype is in [prototype-v2/](prototype-v2/) and uses the same fixtures.

```bash
python -m http.server 8766 --directory docs/design
```

Open <http://127.0.0.1:8766/prototype-v2/> for v2. v1 is at `/prototype/`.

## 1. What made v1 busy

| Problem | Where it showed |
|---|---|
| **The hierarchy was never drawn.** Series contain reaction groups, and groups contain samples, but v1 never said so. Steps, levels and versions sat side by side, so you had to know that mut_count belongs to a sample and timecourse to a group. | Overview columns read as "steps", not "levels". The tempgrad column repeated the same series chip on 11 rows. |
| **Three ways to move around in one screen.** | Review had the module strip, a left list (steps + groups + series), a filmstrip, and step tabs. Run had its own step switcher. |
| **Step was a choice when it is a fact.** | Review asked you to pick mut_count, timecourse or tempgrad, although the level you are on decides it. Picking the wrong one gave an empty screen. |
| **Run was a place.** | A separate module with five numbered cards in two columns. Its Tasks tab hid the one thing everyone needs from every screen. |
| **Colour everywhere.** | A green ✓ "completed" on almost every row, green bars per sample, and version chips in every cell. Problems didn't stand out because everything was coloured. |
| **CLI hints scattered.** | About 12 places had "CLI: nerd …" in grey. |
| **Every detail expanded.** | Review's right panel had six open sections (versions, QC, settings, uses, actions, CLI). |
| **Problems found far from where they happen.** | Create had separate "Registry check" and "Check" steps for problems made in "Fill columns". |
| **Long flat lists.** | Save to lab listed 39 rows (30 of them NMR fits). |
| **Too many controls in the app bar.** | Tasks, Quest, a prototype-only user switcher, theme and settings. |

## 2. v2 principles

1. **The hierarchy is the backbone.** Temperature series › reaction group › sample. NMR has its own: NMR series › NMR reaction. **Each level owns exactly one step**: tempgrad on a series, timecourse on a group, mut_count on a sample, nmr_kinetic_fit on an NMR reaction.
2. **Run is a verb, not a place.** Select things, then run a step on them.
3. **Colour means attention.** Completed work is grey. Only warnings, failures and running tasks get colour.
4. **One place for each thing.** Tasks live in the tray. The CLI equivalent lives behind one `›_` button. Details are collapsed until asked for.

## 3. What changed

### Overview: one tree table
- Rows form a tree: series (shaded), then reaction groups, then samples, opened with a caret. The open state is in the URL (`?open=4U-time,25_4`).
- Columns are the pipeline, read left to right: **→ mut_count** (*one per sample*), **→ timecourse** (*one per reaction group*), **→ tempgrad** (*one per temperature series*).
- Each row fills only its **own** column with that step's result (`✓ ekc v2 ⚑ ◆`). Columns to its right stay empty, because those results belong to a level above. Columns to its left show a **roll-up** of the level below (`7/7`, `11/11 !1`). This staircase is what makes the hierarchy visible.
- Filter chips: **All · Needs attention 5 · Not run 0**. They replace v1's "Next" card.
- The checkbox column is faint until you hover. Selecting rows opens a floating **action bar** offering only the steps that fit that level ("2 reaction groups · Run mut_count on 14 samples · **timecourse**").
- NMR uses the same table shape, under its own header row.
- Activity becomes a slim feed of one-line entries.

### Review: the level decides the step
- No step switcher and no left list. A **breadcrumb** (series › group › sample) shows where you are. The title carries a step tag (`timecourse`) and the level.
- **Keys:** ← → move between siblings (the filmstrip), ↑ moves to the parent, ↓ to the first child. P, X and U still mark. The filmstrip always shows the siblings of the current item.
- The **version switcher** is one button, "smf v1 of 2 ▾". With a single version it reads "ekc v1" and does nothing, which keeps versions quiet. The menu holds versions by person, compare and pick.
- The right panel answers two questions about the hierarchy:
  - **Made from:** the children with their status, each one a link down.
  - **Used by:** the parent result, a link up.

  QC is one line when it passes. Settings and ids sit behind "Settings and details". One button: Re-run.
- Edge cases appear where they apply: a group whose newer attempt failed (80_3) shows the failure and a fix; the endpoint series shows both candidate views with the open-science note; NMR series show the fits a tempgrad would use.

### Run: a sheet
- It opens from the action bar or from Re-run, on any screen, and its state is in the URL (`?run=timecourse&on=group/15_1,group/25_4`).
- It reads top to bottom in plain sentences:
  - **On:** "2 reaction groups · 14 samples".
  - **Uses:** "The most recent mut_count result of each sample. *Change…*" opens a per-sample version picker with include/exclude checkboxes.
  - **Settings:** "Lab and project defaults. *Show all 4*". Once changed, only the changed values are listed.
  - **Where:** this computer or Quest.
- A sticky footer gives the outcome as a sentence ("Makes 2 timecourse results (ekc v2, ekc v3) on this computer"), the equivalent command, and **Run**.

### Tasks: the tray (kept from v1)
- Background tasks worked well in v1 and behave the same. Submitting never blocks, and toasts report queued, running, collecting and finished, with a "Review N results" link.
- The tasks chip in the app bar now opens a **tray** from any screen. It shows Quest status, running tasks with progress bars ("Quest jobs 4 of 7 finished"), and recent tasks with links to their results. Clicking a task opens its log and fix actions inline.

### Create: five steps, problems shown where they happen
- **Source → Names → Details → Reaction groups → Create.** Each step's title is a question ("How are the files named?").
- An unknown additive is a red cell in Details. Clicking it opens "MgCl2 isn't in the lab registry → Add to registry" right there.
- The final step lists blocking problems as links back to the step where each one is fixed.

### Save to lab: grouped
- Results are grouped by step ("8 timecourse", "1 tempgrad", "30 nmr_kinetic_fit"), each with a single line on what it brings ("brings 11 results it uses (2 already in lab) + inputs"). Expand a group to see its rows.
- Browsing the lab and the registry moves to the global Lab, reached from Projects.

### App bar
Module strip: **Overview · Create · Review · Save to lab**. On the right: tasks, `›_` (the command for the current view; click to copy), theme, and you (settings). The prototype-only "view as" switcher sits in the collapsed "proto" pill at bottom left.

## 4. Departures from the brief, for sign-off

| Brief | v2 | Why |
|---|---|---|
| Module strip Create · Run · Review · Lab | Overview · Create · Review · Save to lab; Run is an action sheet | A run is always "this step on these things". Starting from the things removes a whole screen and its five cards. The command is still `nerd run`, and the button still says Run. |
| Review navigates "by reaction group, then by step" | Review navigates the tree; the level decides the step | Step and level are redundant, and choosing them separately made empty states possible. |
| Status matrix: reaction groups × steps | Tree table: series › groups › samples × steps, with roll-ups | Answers open question 1 (matrix vs list) as both. Tempgrad gets a row of its own. |
| "Lab" module inside the project | "Save to lab" inside the project; browsing in the global Lab | Inside a project the only lab action is saving. Browsing is cross-project. |

## 5. Things v2 found in the data model (for wave 4.5b)

- **A temperature series has no stable id.** The two tempgrad fixtures use different series ids (`…|10-80C` and `…|10-37C`) for the same construct, buffer and probe. v2 treats the series as *construct · buffer · probe (· additive)* and the temperature range as a setting of the tempgrad result. Recommend the API do the same, so both results appear as versions of one subject.
- **A failed task with no result has no subject link.** v2 has to guess that the failed jdl timecourse belongs to 80_3 from its scope text. Tasks should list their subjects (ids), as results do.
- **tempgrad payloads differ by mode.** `two_state_melt` gives T<sub>m</sub> and ΔH; `arrhenius` gives E<sub>a</sub> and ln A. v1 never showed the arrhenius one, because ekc's result happened to be listed first. v2 plots each mode its own way and refuses to overlay results of different modes. The API should state the mode and units per field.
- **Progress for Quest tasks** ("4 of 7 jobs finished") needs a field on the task.

## 6. v3: persistent sidebars

[prototype-v3/](prototype-v3/) keeps everything in v2 and changes the frame to three columns, like the Claude app. Open <http://127.0.0.1:8766/prototype-v3/>.

| Column | Holds |
|---|---|
| **Left sidebar** (256 px, collapses to an icon strip with `[`) | Search; the current project with Overview, Create and Save to lab (with a count of unsaved picks); a **Review tree** of series › groups › samples, with marks only on things that need attention, opening itself to wherever you are; other projects; Lab (Saved results, Registry); you, settings and theme at the bottom. |
| **Centre** | The page and nothing else. A thin header shows where you are (project / Review › series › group › sample) and the `›_` command button. The dark app bar and the module strip are gone, because the left sidebar does their job. Run opens as a dialog over the centre, so the place you work stays the place you work. |
| **Right panel** (300 px, collapses to a strip with `]`) | Collapsible sections. **This result** (Review only): made from, used by, QC, settings, re-run. **Tasks**: running tasks with progress, recent tasks with "Review N results", logs inline. **To save**: unsaved picks. **Activity**. Quest status sits at the top. |

Background tasks behave as in v2: notices appear when a task's state changes, and the right panel updates live. When the panel is collapsed, the centre header shows "● 1 running ⇤" to open it again.

What this changes from v2:
- Overview's Activity column and the "picked, not saved" button move to the right panel, so the tree table gets the full width.
- Review's detail panel becomes the right panel's first section. Collapse the panel and the plots get the whole width.
- The Review tree in the left sidebar is a second way to move through the hierarchy. The filmstrip, keys and breadcrumb still work.

## 7. v4: reaction sidebar and Lightroom-style modules

[prototype-v4/](prototype-v4/) keeps v3's right panel and changes the rest of the frame. Open <http://127.0.0.1:8766/prototype-v4/>.

**The sidebar picks what you're working on, and the module picks what you do to it.** This is how Lightroom splits the filmstrip from Library | Develop.

| Part | Holds |
|---|---|
| **Top bar** (full width) | `nerd`, then where you are (project › group › reaction, with its level in grey), then the modules **Create \| Analyze \| Save** in large type. The active one is dark and the others grey. Switching module keeps the selection, so the URL changes from `create?g=25_4` to `analyze?g=25_4`. Keys `1` `2` `3` switch modules. |
| **Left sidebar** | One dropdown per project. Each holds only the core entity: **reaction groups › reactions**. Reactions with no group sit straight under the project (NMR here; all of JDL.01.004). A reaction with more than one sequencing sample shows `2×`. Marks appear only where attention is needed. The filter box (`/`) searches every project. Lab, Registry and All projects sit below, and you, theme and view-as at the bottom. |
| **Right panel** | As in v3: this result, tasks, to save, activity. |

What each module shows for each selection:

| Selected | Create (what's in it) | Analyze (results) | Save |
|---|---|---|---|
| Project | **Inputs**: reaction-group cards, each with a ladder of its reactions; sequencing runs; NMR reactions; **Import reactions…** opens the five-step wizard | The tree table (v2 Overview), with select-and-run | Picked results in the project |
| Reaction group | Its fixed conditions and a table of its reactions and their sequencing samples | timecourse review | Picks within the group |
| Reaction | What was in the tube; its sequencing samples with run, FASTQ pair and mut_count; **Add a sequencing sample…** | mut_count review, with a switch between its sequencing samples | Picks on the reaction |
| NMR reaction | Its conditions | nmr_kinetic_fit review | Picks on it |

Temperature series are no longer in the sidebar. They are made from groups and have no inputs of their own, so you reach them from Analyze at project level (the shaded rows) and from "Used by" on a group.

### Data-model finding: a reaction is not a sequencing sample
nerd's `sample` is currently both the tube and its FASTQ pair. The sidebar as asked (project / group / reaction, and each reaction has one or more sequencing samples) splits them:
- **reaction**: the tube's conditions (construct, buffer, probe, concentration, temperature, time, replicate, treated, done by). It belongs to at most one reaction group.
- **sequencing sample**: one FASTQ pair on one sequencing run, belonging to one reaction. A top-up or re-sequencing run adds a second sequencing sample without copying the conditions.
- **mut_count** is per sequencing sample. **timecourse** uses one mut_count per reaction. Which one it uses (the most recent, a chosen one, or the two pooled) is a Run setting. Pooling is an open question.

The fixtures have one sequencing sample per reaction. v4 invents a top-up run (`241002…LTOPU`) for the treated reactions of 25_4 and 37_4 to show the second case. This belongs in the wave 4.5b schema (`create` imports and `v_samples`) before the UI is built on it.

## 8. v5: a sidebar like the Claude app's, and "experiment" for project

[prototype-v5/](prototype-v5/) keeps v4's module bar and right panel and rebuilds the left sidebar. The sidebar now runs the full height of the window, and the top bar sits beside it. Open <http://127.0.0.1:8766/prototype-v5/>.

**Top to bottom:**
1. `nerd` and the collapse button.
2. **＋ New experiment** opens a dialog: name, what it's about, kind (chemical probing or NMR kinetics), folder.
3. **⌕ Search** (`/`) opens a search box over the page. It finds experiments, reaction groups and reactions by name or by condition, and words combine: `DMS untreated 25`, `ATP 37`, `80_3`. Use ↑ ↓ and Enter to pick a result.
4. **Experiments**: one dropdown per experiment, a single line each, with a reaction count on the right. Hovering the line swaps the count for two buttons:
   - **⇅ Group and sort**: a menu that groups by reaction group (the default), temperature, probe or none, and sorts by name, temperature, reaction time or newest first. The setting is per experiment. When it differs from the default, the count shows `⇅` and the subtitle names the grouping.
   - **＋ Add samples** opens the import for chemical probing, or the NMR reaction form.

   A group with only one reaction shows that reaction directly, with its group in the label (`097 · 80_ctrl · untreated (−)`). Grouping by temperature does the same for one-reaction temperatures (`202 · EP_1 · 30 °C`). Reactions with no group, such as NMR, are always listed directly.
5. **You**: avatar, name and lab. Clicking opens a menu with Settings, the lab's saved results and registry, all experiments, theme, and the prototype's view-as switch.

**Vocabulary:** the UI says **experiment** where it said project: sidebar, top bar, home ("Experiments"), the lab table, settings ("Experiment defaults"), and the lock notices. The CLI still says `project`. Renaming it, or keeping "project" as the CLI word for an experiment's folder, is a decision for the CLI.

**NMR is its own experiment.** The fixture's 30 NMR reactions move to `EKC.07.00.002`. Its Analyze shows only the two NMR series, its Create shows a table of the NMR reactions, and its Save lists only its own picks. The chemical-probing experiment's Inputs page links to it. In the data this means one experiment holds one kind of reaction, which fits wave 4.5b's separate `nmr_reactions` table.

Prototype data: the one-reaction group `80_ctrl` and the reactions of SMF.03.002 and JDL.01.004 are invented to show the sidebar. Only EKC.07.00.001 and EKC.07.00.002 open to real pages.

## 9. Still open
- Whether to keep "Overview" as the tree and "Review" as the detail, or merge them into one screen with a collapsible tree on the left.
- The comparison picker ("Compare with another reaction group…") is a toast in the prototype.
- Large projects (1,131 samples): the tree needs virtual scrolling, and probably grouping of series by construct.
- Not carried into v2 yet: the cross-project compare in Lab, the NMR part of Create, and search.
