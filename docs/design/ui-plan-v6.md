# nerd web UI: v6 plan and prototype

This note plans v6 before any code is written. It starts from v5 ([ui-design-v2.md](ui-design-v2.md) §8) and the feedback on it:
- Remove Create. Samples are added from the experiment's ＋.
- Split Analyze into **Mut. count | Group fit**.
- Separate a **staging** area (try parameters, call outliers, refine a run) from a **view** area (interpret, compare and look at saved results).
- Give each reaction in the sidebar small status markers.
- Decide how the sidebar's navigation relates to the selection inside each analysis window.

Decisions still needed are marked **Decide**. They are collected in §8.

## 1. Levels of fit

Each level takes the results of the level below it as input.

| Level | Module | Subject | Input | Engine today | Can run when |
|---|---|---|---|---|---|
| 1 | **Mut. count** | sequencing sample (one FASTQ pair) | FASTQs | ShapeMapper (`mut_count`) | the sample has FASTQs |
| 2 | **Group fit** | reaction group: reactions that vary one thing | one mut count per reaction | `timecourse` when time varies | every included reaction has a mut count |
| 3 | **Group fit**, across groups | a group of groups that vary one thing (e.g. temperature) | one level-2 fit per group | `tempgrad` (Arrhenius or two-state melt) | every included group has a fit |

**What varies decides the fit.** A group states what it varies, and the fit follows from that:

| A group varies… | Members are | Fit | Status |
|---|---|---|---|
| time | reactions | kinetic time course (k_obs per site) | exists (`timecourse`) |
| probe concentration | reactions | dose response | new engine |
| additive concentration (Mg²⁺, ligand) | reactions | titration (K_d or K_1/2 per site) | new engine |
| temperature, at a fixed time | reactions | endpoint melt | open question (the EP_1 case) |
| temperature | **groups**, each already fitted | Arrhenius or two-state melt | exists (`tempgrad`) |
| additive concentration | **groups**, each already fitted | k_obs against concentration | new engine |

So "group fit" is one idea with two kinds of members, reactions or groups. A temperature series is a group whose members are groups, so it no longer needs a level of its own.

> **Decide 1.** Keep level 3 inside Group fit, as above (two tabs: `Mut. count | Group fit`), or give it a third tab, `Mut. count | Group fit | Series fit`? I recommend two tabs: the table in §4 shows groups of groups as rows that open to show their groups, and the fit kind is a column.

## 2. Two areas: staging and the lab

The same plots serve two jobs, so two areas use one set of plot components.

| | **Staging** (inside an experiment) | **Lab** (saved results, across experiments) |
|---|---|---|
| Question it answers | Is this run right? | What does it mean? |
| Contents | Your runs, every version, unsaved | Saved results only, final, from anyone |
| Actions | Run, change parameters, re-run, exclude outliers, compare two versions of one run, **pick** a version, **Save to lab** | Browse, filter by construct, condition or person; **compare** across groups, experiments, constructs and fit modes; look at derived plots (k or T_m on the structure); export figures and CSV; follow provenance |
| Plots | Diagnostic: depth, mutation rate, untreated vs treated, residuals, per-site fit curves, one run at a time with QC beside it | Interpretive: overlays, small multiples, differences, mode-against-mode comparisons |
| Who sees it | You (others see your runs read-only) | The whole lab |
| Store | `.nerd/results/<netid>.sqlite` | the lab store |

**Save to lab is the only door between them.** It is a button in staging, with a count of picked results, not a module. Saving brings everything a result used, as in v2.

Comparing fit modes belongs in the Lab: interpretation needs final results. Comparing two parameter trials of one run belongs in staging: that is refining.

> **Decide 2.** How do you reach the Lab? (a) A **Lab** entry at the top of the sidebar, under Search, the way Claude lists Projects; the sidebar then shows saved collections instead of experiments. (b) A switch in the top bar: `Staging ⇄ Lab`. I recommend (a): the Lab spans experiments, so it should not sit inside one.

## 3. The frame

```
┌ sidebar ────────────────┬ top bar ───────────────────────────────────────────────┬──────────┐
│ nerd                 ⇤  │ EKC.07.00.001 › 25_4      Mut. count | Group fit   Save to lab (3) │
│ ＋ New experiment        ├────────────────────────────────────────────────────────┤ right     │
│ ⌕ Search            /   │                                                        │ panel:    │
│ ◆ Lab                   │   the module: a table of what can be run in scope,     │ tasks,    │
│                         │   then the detail of what's selected (QC, rough plots) │ this run, │
│ EXPERIMENTS     ● ● ◆   │                                                        │ activity  │
│ ▾ EKC.07.00.001  ⇅ ＋    │                                                        │           │
│   ▾ 25_4 25 °C  ● ◐ ·   │                                                        │           │
│      025 · 27 min ● ● ◆ │                                                        │           │
│      026 · 76 min ● ● · │                                                        │           │
│      074 · (−)    ● ⊘ · │                                                        │           │
│   ▸ 70_3 70 °C  ◌ · ·   │                                                        │           │
│ ▸ EKC.07.00.002         │                                                        │           │
│ (you) ⚙                 │                                                        │           │
└─────────────────────────┴────────────────────────────────────────────────────────┴──────────┘
```

- Create is gone. An experiment's ＋ opens the import (FASTQs, names, details, groups) as a dialog. When the import finishes, you land in Mut. count with the new samples selected.
- An experiment's inputs (what was in each tube, its sequencing samples) are no longer a module. They show in the right panel as "This reaction" when one reaction is selected, with Edit… for the owner.

## 4. The modules (staging)

Both modules have the same layout:

1. **Scope**, taken from the sidebar: an experiment, a group, or a reaction.
2. **The run table**: every item in scope that this module can run on, with a checkbox. Columns are specific to the module.
3. **The action bar**, which appears when rows are selected: `Run mut count on 14 sequencing samples…`. It opens the Run dialog with settings and where to run, as in v3.
4. **Detail**: clicking a row (not its checkbox) opens its QC and rough plots below the table, or in the centre with the table collapsed to a strip. ← → steps through the rows.

### Mut. count
- **Rows:** sequencing samples, under their reaction and group.
- **Columns:** status · version · reads · median depth · mutation rate (treated vs untreated) · QC.
- **Detail:**
  - QC checks and a depth plot.
  - Mutation rate along the sequence, with the untreated sample overlaid.
  - A rough reactivity plot.
  - Actions: exclude this sample (an outlier), re-run with different settings, compare with another version.
- **Selection shortcuts:** "Not run", "Failed", "All in 25_4".

### Group fit
- **Rows:** groups, with groups of groups as rows that open to show their groups.
- **Columns:** varies · fit kind · inputs ready (`6/7 mut counts`, greyed until complete) · status · version · QC (sites fitted, R²).
- **Detail:**
  - The rough per-site plot (rates along the sequence) and the fit for a chosen site.
  - Members listed with include/exclude. Excluding one is an outlier call: it becomes part of the run's settings and is recorded with the result.
  - Site-level exclusion. **Decide 3.**
  - Two versions side by side, with their parameter differences listed.

### Picking and saving
**P / X / U** pick, reject and unmark the version you're viewing, as before. `Save to lab (n)` in the top bar lists your picks and saves them.

## 5. Sidebar markers

Each reaction gets three small markers in fixed columns. The header row labels them (`MC  GF  Lab`), and hovering one explains it.

| Marker | Meaning on a reaction | Meaning on a group |
|---|---|---|
| **1. Mut. count** | its sequencing samples' mut counts: ◌ none · ◐ some · ● all | ◐ / ● for the fraction of its reactions done |
| **2. Group fit** | its group's fit includes this reaction: ● yes · ⊘ excluded as an outlier · · no fit yet | the group's own fit |
| **3. Lab** | ◆ a result built on it is saved · · none | ◆ the group's fit is saved |

- **Colour means attention, as before:** grey when done, amber for QC warnings, red when failed, a pulse when running.
- A reaction with more than one sequencing sample keeps its `2×` badge. Its mut-count marker is ● only when every sequencing sample has a mut count.
- **Groups of groups (temperature series):** under the default "group by reaction group", these don't appear in the sidebar, because the sidebar holds reactions. Their status shows in Group fit.

> **Decide 4.** Three markers in fixed columns (above), or a single compact one (an empty, half-filled or filled circle for how far the reaction has got, with ◆ added when saved)? Three columns read more clearly. One marker leaves more room for names.

## 6. The sidebar and the in-window selection

The sidebar and the module do different jobs:

| | Sidebar | Module's run table |
|---|---|---|
| Job | **Where am I**: scope and status | **What do I act on**: selection |
| Click | sets the scope (experiment, group, reaction) and keeps the current module | opens a row's detail |
| Multi-select | no | yes: checkboxes, shift-click, "select not run" |
| Contents | reactions only, any module | only what this module can run on (sequencing samples for Mut. count, groups for Group fit) |

Why not select in the sidebar:
- The sidebar shows reactions, but Mut. count runs on sequencing samples and Group fit runs on groups, so a selection there would mean something different in each module.
- Checkboxes in the sidebar would make every click ambiguous between moving somewhere and selecting something.

They stay in step:
- Selecting a group in the sidebar narrows the run table to that group.
- Selecting a reaction opens its detail.
- The row whose detail is open is highlighted in the sidebar.
- **Cmd-click** in the sidebar adds an item to the run table's selection without moving there. It's a shortcut, not a second selection model.

> **Decide 5.** Should the run table always show the whole experiment, with the sidebar scope only scrolling to and highlighting the group? Or should the sidebar scope filter the table? I recommend filtering, with an "Whole experiment" chip to widen it again.

## 7. Data the UI needs (for wave 4.5b)

- **A group states what it varies** (`time`, `probe_conc`, `additive:<name>`, `temperature`), and **can hold groups** as well as reactions. That replaces the separate temperature-series id (v2 §5).
- **Exclusions are part of a result's settings**: by reaction and, if Decide 3 says so, by site, with an optional reason. They are already in `exclude:` for reactions.
- **Reaction and sequencing sample are separate** (v4 §7). Mut count is per sequencing sample.
- **Fit engines for concentration gradients** don't exist yet. Until they do, the UI shows those groups with "no fit engine for this kind of group yet".
- **The lab store needs to be queryable across experiments**, by construct, condition, person and fit mode, for the Lab's compare.

## 8. Decisions

1. Level 3 (fits across groups) inside **Group fit**, or a third **Series fit** tab? *Recommend: inside Group fit.*
2. Reach the **Lab** from the sidebar (under Search) or from a top-bar switch? *Recommend: sidebar.*
3. Outlier calls: reactions only, or also single nucleotide sites? *Recommend: both. Sites matter for noisy positions.*
4. Sidebar markers: three columns, or one progress marker? *Recommend: three columns.*
5. Should the sidebar scope filter the run table? *Recommend: yes, with a "Whole experiment" chip.*
6. Where do an experiment's inputs (conditions, sequencing samples) live now that Create is gone? *Recommend: the right panel's "This reaction" section, plus the ＋ import.*

### Round 2 answers
1. **Series fit is its own tab**: three tabs, one level each. Naming is open (see the chat proposal: reaction → group → series).
2. **The top bar holds the high-level modes**, Lightroom-style. Naming is open: Process | Interpret is the current proposal.
3. **Outliers by reaction and by site**: reuse nerd's existing outlier mechanism. Interactive marking on plots comes later.
4. **Markers are badges inside each row**, not columns. The design is open: options A to C.
5. **The sidebar scope filters the run table.** Clicking an experiment shows all of it, and clicking a group shows that group. Processing never spans experiments.
6. **Inputs live in the right panel.** Open: should the sidebar list reactions or sequencing samples, given that one reaction can have several?

### Round 3: settled
- **Levels:** sample › group › series. A series is a group of groups.
- **Modes:** **Process | Interpret** in the top bar.
- **Interpret's sidebar:** the same tree with saved items only, grouped by experiment, construct, probe or person.
- **Markers:** option A, the three-segment pill.
- **Sidebar unit:** reactions. A reaction with several sequencing samples opens to show them.
- **Group fit with two sequencing samples:** the Run dialog chooses the most recent, a picked one, or the two pooled (average).

## 9. What the v6 prototype does

Open <http://127.0.0.1:8766/prototype-v6/>. It builds on v5's sidebar, search, right panel and plots.

### Top bar
From left to right:
- **Breadcrumb:** experiment › group › reaction.
- **Level tabs**, in Process only: **Mut. count › Group fit › Series fit**. An NMR experiment shows **Reaction fit › Series fit**. Keys `1` to `3` switch tabs.
- **Save to lab**, with a count of your unsaved picks in this experiment.
- **Process | Interpret**. Switching mode keeps the sidebar selection.
- `›_`, the command for the current view.

**Layout (revised after first review):** the top bar has two rows.
- **Row 1:** the breadcrumb on the left, **Process | Interpret** centred, and Save to lab and `›_` on the right.
- **Row 2:** in Process only, the level tabs **Mut. count › Group fit › Series fit**, centred under the modes.

**Quest status** no longer sits in the right panel. Nothing checks Quest in the background. The Run dialog's **Where** section checks the connection when you choose Quest: it shows "Checking the connection to Quest…", then "Quest connected · N jobs will queue on normal", with a "check again" link. Run reads **Run on Quest** and stays disabled until the check passes. The check is forgotten when the dialog closes, so the next run checks again.

### Process
Each tab is a run table of what that level runs on, filtered by the sidebar's scope. A "whole experiment" link widens it again.

| Tab | Rows | Columns |
|---|---|---|
| **Mut. count** | sequencing samples, under their group. A reaction with two has two rows. | result · median depth · median mutation rate · QC |
| **Group fit** | groups | varies · fit · inputs (`7/7 counted`, plus how many have two sequencing samples) · result · QC · outliers |
| **Series fit** | series | inputs (groups fitted) · result · mode |

How a table behaves:
- **Readiness:** a group can't be selected until all its reactions are counted. An endpoint group shows "no fit engine yet".
- **Selecting:** tick rows, or tick a group header to select its whole group. An action bar offers "Run group fit…". The Run dialog names the level, for example "Group fit · timecourse".
- **Detail:** clicking a row opens its QC and rough plots, with "← Group fit · whole experiment" to go back. Clicking a reaction in the sidebar while in Mut. count opens its detail directly.

### Run dialog for a group fit
When reactions have two sequencing samples, the dialog asks which to use:
- **Most recent**, **A picked one**, or **Pooled (average)**.
- Each choice explains its consequence. Pooling warns when #2 hasn't been counted yet.
- Under "Change…", each reaction can override the choice.
- The command gains `--seq-choice`.

### Sidebar markers
Every reaction and group row carries a three-segment marker: mut count · group fit · lab. Segment states:

| Look | Meaning |
|---|---|
| empty | not yet |
| grey | done |
| amber | QC warnings |
| red | failed |
| half filled | partly done (some sequencing samples counted) |
| hatched | left out of the group fit as an outlier (one reaction in 45_3) |
| pulsing | running |
| violet | saved to the lab |

Hovering a marker spells it out.

### Interpret
- **Sidebar:** saved items only, grouped by experiment, construct, probe or person (⇅).
- **Experiment page:** a gallery of saved series fits and group fits. Tick any two and **Compare**.
  - Two groups, or two versions, are overlaid, with a table of their settings. Settings that differ are highlighted.
  - Two fit modes of one series are shown side by side, because their parameters differ.
- **Series page:** its saved fits. The two modes (two-state melt, Arrhenius) are shown side by side, followed by its groups.
- **Group page:** its saved fit, with "Compare with" chips for the other groups.
- **Reaction page:** its saved mut count.

### Data that is invented for the prototype
- **Saved results:** both tempgrad fits and everything they use are marked as saved.
- **Outlier:** reaction 4 of 45_3 is left out of the 45_3 fit.
- **Second sequencing samples:** a top-up run gives the treated reactions of 25_4 and 37_4 a second one.
- **A group of one:** 80_ctrl.
- **Create** is gone. An experiment's ＋ opens the import wizard at `/import`.

## 10. v7: modes you can't miss, steps with counts, the review loop

The prototype is in `prototype-v7/`. It is v6 plus a v7 block at the end of `app.js` and a v7 section at the end of the CSS.

### Locked in

- **Level 1:** Process mode and Interpret mode.
- **Level 2 in Process:** Mut. count › Group fit › Series fit › Save. Series fit is optional.
- **Level 2 in Interpret:** none for now.

### The mode switch

- **The switch:** a slide switch at the top of the sidebar, ⚒ Process | ◆ Interpret, like Claude's Chat | Code. The thumb slides before the page changes. `M` toggles the mode, and the collapsed rail has one icon per mode.
- **The whole app changes look:**
  - Process is amber: amber accent, a construction stripe across the top and a warm sidebar. The badge reads "Process · drafts · nothing is final until it's saved".
  - Interpret is the lab's violet: a violet line across the top, a violet-tinted sidebar, and the badge "Interpret · saved results · final".
  - Lab markers stay violet in both modes, so "in the lab" always looks the same.
- **History:** History (◷, top right) is in both modes.

### The stepper (Process)

- **One step per item, with counts.** Each item gives its step's own count and what's waiting on you:
  - Mut. count: "84/97 counted · 2 to check · 1 dropped".
  - Group fit: "7/11 accepted · 4 to review · 1 to re-fit".
  - Series fit: dashed and marked optional.
  - Save: violet, "2 accepted, not saved".
  - A step whose work is done shows a green ✓. Keys 1–4 go to each step.
- **When a step is done:** only when the latest version of every result in it is accepted. A new version, after a re-fit or a re-run, needs a new verdict.
- **Mut. count verdicts:** a mut count that passed QC is accepted without a click. Only warnings need you.
- **Next to review (`N`):**
  - Goes to the first item in this step's queue, then on to the later steps.
  - Groups with staged drops come first in the group-fit queue.
  - When everything before Save is done, it points to Save.

### The review loop (every result page in Process)

- **Verdict bar.** It carries:
  - the loop, Check › Drop › Re-fit › Accept, with Drop and Re-fit dashed as optional;
  - the QC line and the suggested outliers;
  - the actions and the next-to-review link.
- **Mut. count:** "Drop from fits…" asks why: failed sequencing run, odd sample, low depth or other. The drop is staged in its group, which then shows "needs a re-fit". You can undo it.
- **Group fit: a residual grid.**
  - Time points are rows and sites are columns; each cell is observed minus fit, in SDs (blue below, orange above).
  - Suggested outliers have a dashed outline.
  - Click a row label to drop that time point at every site, which takes the reaction out of this fit. Click a cell to drop one point.
  - "Stage N suggestions" stages them all at once. Drops are staged, hatched, until you re-fit.
- **Inline re-fit:** "↻ Re-fit without them" runs in place. It then shows what changed from the previous version: what was dropped, median R², and how many sites moved k_obs by more than 1.5×. Then you Accept (`A`).
- **Accept:** replaces pick. Accept moves to the next item in the queue.
- **Comparisons:** none in Process. The version menu only switches versions; comparing lives in Interpret.

### Save and History

- **Save:**
  - The last step. It lists every accepted result that isn't in the lab, with what each brings.
  - Above the list, one card per earlier step shows its status and links to what's left.
  - Mut. counts aren't listed: they travel with the fits that use them.
  - "◆ Save N to lab" makes them final, with a link to Interpret.
- **History:** replaces the Activity panel. It lists runs, drops, re-fits, accepts and saves for the experiment, by day.

### Data invented for v7

- **Unreviewed re-fits:** 25_4, 37_4, 52_1 and 70_3 each have a newer version nobody has accepted yet (52_1's has a QC warning). This is what fills the group-fit queue.
- **Residuals and suggestions:** these are made up but fixed. One time point in some groups (026 in 25_4) sits well off the fit.

### Still open

- How a drop is recorded in nerd, as `exclude:` plus a point-level exclude, and whether the drop reason is stored.
- Whether Accept should be per person (a pick) or per experiment.
- What Interpret's second level becomes.

### v7.1: calmer

- **No stripe:** the black-and-yellow stripe is gone. Process keeps a thin amber line at the top and an amber accent; Interpret keeps its violet line.
- **Mode icons:** a wrench for Process and a brain for Interpret, on the switch, the collapsed rail and the badge. History keeps its button, now with a clock icon.
- **The step bar is plain:** Mut. count ▮ › Group fit ▮ › Series fit ▮ › Save ▮. It has no counts and no "Next to review"; that link stays in the verdict bar and on `N`. Series fit is in italics, and its hover says it's optional. Hovering a step's tic-tac gives its counts, for example "7 accepted · 2 QC warning · 2 to review".
- **The tic-tac has one segment per step,** so it reads the same as the bar.
  - Probing reactions and groups have four segments: Mut. count · Group fit · Series fit · Lab.
  - NMR reactions have three: Reaction fit · Series fit · Lab.
  - The steps' tic-tacs have one segment each, summing up everything in the step.
- **What the segments mean.** Hovering any tic-tac gives each segment in words.

  | Look | Meaning |
  |---|---|
  | empty | not run yet |
  | gray | ran, waiting for your verdict |
  | green | accepted (a mut count that passed QC is accepted without a click) |
  | yellow | QC warning, needs a look |
  | red | failed |
  | pulsing blue | running |
  | half green | partly (some sequencing samples counted) |
  | hatched | left out of the fit, or dropped |
  | violet | in the lab (the last segment only) |
  | dashed | doesn't apply (no group fit for an endpoint group, not in a series) |

  A step's single segment takes the worst state among its items, in this order: running, failed, QC warning, to review. Otherwise it's green when everything is settled, half when some is.
- **Sidebar header:** the legend next to "Experiments" is gone.

### v7.2: accepting is saving

- **No Save step.** The bar is Mut. count › Group fit › Series fit (NMR: Reaction fit › Series fit). The old `/save` route goes to the experiment's first step.
- **Accept makes a result final.** Accepting it saves it, with everything it uses, and it shows in Interpret. Undo right after works in the prototype.
- **Green means accepted.** Every analysis goes through review (Check › Drop › Re-fit › Accept) and turns green only once its latest version is accepted. Mut. counts that pass QC are still accepted without a click.
- **No Lab segment.** The tic-tac has one segment per step: three for probing, two for NMR. Violet is no longer a tic-tac color.
- **Plainer tooltips.** The tooltip lists each step and its state in words, with no tic-tac drawn inside it.
- **Cleaner tables.** The ⚑ and ◆ marks are gone from the result tables; the "accepted" tag replaces them.

### v7.3: three progress colors

- **No tic-tacs in the step bar:** it's just the step names. Series fit is in italics, and its hover says it's optional.
- **Three colors, everywhere a tic-tac appears:**

  | Look | Meaning |
  |---|---|
  | empty outline | imported, no analysis run yet |
  | gray | analysis ran, not reviewed yet |
  | green | reviewed and accepted |

- **Partly done:** a group's segment, or a reaction whose sequencing samples aren't all counted, fills in proportion from the bottom: green for accepted, then gray for ran, then empty for not yet. This shows "partly analyzed" and "partly reviewed" in one mark.
- **Marks that aren't progress:**
  - hatched: left out on purpose (dropped or excluded from the fit);
  - dashed: doesn't apply (no group fit for a group of one or an endpoint group; not in a series);
  - running: the gray pulses.
- **Gone from the tic-tac:** QC warnings and failures. A warning is an analysis waiting for review (gray), and the hover names the check. A failed run leaves the step not analyzed (empty), and the hover says the last run failed.

### v7.4: empty, yellow, green

- **Yellow replaces gray** for "analysis ran, not reviewed yet". Partly done segments fill green, then yellow, then empty. Running pulses yellow.

### v7.5: the mutation count pages

- **Name:** "Mut. count" is now **Mutation count** everywhere: page title, step bar, tags and back links. Tic-tac hovers keep the short form.
- **No tool name on the page.** The description says what the step does, not which program does it: it aligns each sequencing sample's reads to the construct and counts the mutations at every site, giving a modification rate per nucleotide. The counting tool stays a run option in the Run dialog.
- **The how-to is one line of plain text** above the table, in body colour rather than grey: select sequencing samples, then Run to count them; click a row to check its alignment, depth and profile, then accept or drop it.
- **The sample page, top to bottom:**
  - the verdict bar;
  - five numbers: read pairs, % merged, % aligned, median depth and median mutation rate (a card turns yellow when it's below its threshold);
  - **Alignment:** a funnel (read pairs → merged → aligned → counted) beside two tables from the run log, read merging (% merged, mean merged length, too short, not merged) and alignment (overall rate, aligned once, more than once, not aligned), with a link to open the full log;
  - read depth;
  - the reactivity profile.
- **The structure view moved out of Process** and lives in Interpret only, since it's interpretation, not a check.
- **Prototype numbers:** the merge and alignment figures are invented from each result. Median depth is the QC value when QC flagged it, so the page, the table and the verdict bar agree.
- **Open:** which run-log fields nerd should store. Candidates: merger % merged and length; aligner overall rate, unique and multi-mapped; counted reads after filtering.

### v7.6: global k_deg on the group fit page

A group fit shares one probe degradation rate, k_deg, across every site in its global round. It now gets its own section between the verdict bar and the residual grid.

- **Five numbers:**
  - k_deg ± SE, with the half-life;
  - the 95 % CI, warning above ±30 %;
  - sites in the global fit, warning below 50 %;
  - the global round's reduced χ², warning above 1.5;
  - the ratio to the NMR degradation rate at the same temperature, warning outside 0.5–2×.
  - A failing check turns its card yellow.
- **k_deg across groups:** log k_deg against temperature for every time group. This group is in the accent colour, the NMR degradation measurements (EKC.07.00.002) are squares, and their Arrhenius fit is a dashed line. A group off the trend stands out.
- **Is one k_deg enough?:** a histogram of the free round's per-site k_deg with the global value marked. A broad or two-humped spread means a single shared k_deg is a poor fit.
- **The verdict bar's QC line** names any failed k_deg check, for example "k_deg: wide CI, 2.4× NMR", and links to the section.
- **Prototype numbers:** k_deg values are invented around the real NMR reference. 52_1's unreviewed re-fit is made 2.4× NMR, so it shows the warnings.
- **Open:**
  - Which of these nerd should store: k_deg, its SE, the per-site free-round k_deg values, the number of sites and χ². Only the per-site rates and the round name are stored today.
  - Which NMR series counts as a group's reference: same probe, buffer and concentration.

### v7.7: new samples in five steps

The create page now works as five steps: Source › Extract from names › Fill details › Reaction groups › Create. It reuses the pieces of the 0.2 web UI create (`nerd/webui/static`). The steps sit in their own row under the title. A step's number turns to a green ✓ when nothing in it needs fixing. One sample sheet stays below every step. The columns the current step fills are highlighted, and each cell is coloured by where its value came from: the FASTQ file, the name, a bulk fill, the group, typed by hand, or needs a fix.

1. **Source.** A Local | Quest switch, with SRA greyed out as coming soon.
   - Choosing Quest runs a quick connection check and shows "checking…". When the check passes, the dot turns light green and the line reads "Connected to quest-login as ekc · /projects/b1044 is readable", with a link to check again.
   - "List folder and pair reads" fills sample_name, r1 and r2. If the folder can't be listed, two folds take a pasted listing or pasted sample names, and a link starts from a CSV.
2. **Extract from names.** A token palette (hover shows what each token means), the pattern shown as coloured tokens, Apply, and "overwrite cells I edited by hand". An example name is coloured to match its tokens.
   - The count line reads "N of 84 names read" and gives one name that didn't match.
   - **Several patterns:** "Add a pattern for names like this" suggests a pattern from the first name still unread. Each added pattern shows how many names it reads, and ✕ removes it. The fixture needs four patterns to read all 84 names: the hyphenated time-course names, the endpoints, names joined with underscores, and names like `WT10c`, with no gap before the temperature.
3. **Fill details.** A column, a value, then set it on all rows or on the selected rows. Suggested values appear as chips (probe, concentration, buffer, RT, done_by, sequencing run), and "Fill all suggested" sets them all at once.
   - A construct the experiment doesn't have (`EKC_WT`) is flagged, with "Use 4U_wt" or "+ New construct…".
   - There are buttons for a new construct, buffer or sequencing run.
4. **Reaction groups.** Find time courses, then a label pattern (`{temperature}_{n}`) and the group table. Time points in names are indexes, so each group picks a saved time ladder for its reaction times.
   - A side panel lists the saved ladders, with "Use by temperature for all", a new ladder, and a paste grid.
   - reaction_time stays empty until the groups are found.
5. **Create.** A checklist in which every item links back to its step, then a summary ("84 samples in 12 reaction groups").
   - Import into the experiment, or write config files (optionally every table as CSV). Both stay disabled until the checklist is clear.
   - After an import the page says the samples are in the sidebar but not counted yet, and offers "Count them →".

- **Open:**
  - Whether Quest listing runs over the user's own SSH session or a nerd service account.
  - Whether a saved draft (`.nerd_sample_draft.json`) belongs to one person or to the experiment.
  - Whether suggested patterns should be inferred from all unread names (`nerd samples infer`) rather than a fixed list.
