<script lang="ts">
  /**
   * New samples: the five-step create wizard over the server's draft (S10).
   * Every change goes to the server, which reads names, fills cells and checks;
   * the browser only shows the draft and sends edits.
   */
  import { untrack } from "svelte";
  import { SHEET_COLUMNS, type CheckItem, type Draft, type DraftGroup, type EntityFields, type EntityType, type KnownEntry, type RegistryStatus, type StagedFiles, type ExecutorCheck, type Ladder, type SheetColumn, type Token } from "../api/types";
  import { fmtTime, parseTimes, timesText } from "../format";
  import { hrefOf, route } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { isOwner, proj, refresh } from "../stores/experiment.svelte";
  import { droppedFolders } from "../folders";
  import { api, expName, netid } from "../stores/session.svelte";
  import { tip } from "../components/charts/tip";
  import { toast, ui } from "../stores/ui.svelte";
  import Mark from "../components/Mark.svelte";
  import EntityDialog from "../components/EntityDialog.svelte";

  const STEPS = [["source", "Source"], ["names", "Extract from names"], ["details", "Fill details"], ["groups", "Reaction groups"], ["create", "Create"]] as const;
  type StepKey = (typeof STEPS)[number][0];
  const STEPCOLS: Record<string, SheetColumn[]> = {
    source: ["sample", "r1", "r2"], names: ["construct", "temperature", "replicate", "tp", "treated"],
    details: ["probe", "probe_concentration", "buffer", "RT", "done_by", "sequencing_run", "construct"], groups: ["reaction_time"],
  };
  const SRC_CLASS: Record<string, string> = { fastq: "f", name: "pt", bulk: "b", group: "g", hand: "h", bad: "bad" };
  const EDITABLE = new Set<SheetColumn>(SHEET_COLUMNS.map(([k]) => k).filter((k) => !["sample", "r1", "r2"].includes(k)));

  const p = $derived(ctx.experiment);
  const step = $derived<StepKey>((STEPS.find((s) => s[0] === route.q.step)?.[0] ?? "source") as StepKey);
  const ro = $derived(!isOwner());

  let draft = $state<Draft | null>(null);
  let tokens = $state<Token[]>([]);
  let ladders = $state<Ladder[]>([]);
  let checks = $state<CheckItem[]>([]);
  let err = $state("");
  let sel = $state<number[]>([]);
  let quest = $state<{ state: "idle" | "checking" | "ok" | "fail"; check?: ExecutorCheck }>({ state: "idle" });
  let patterns = $state<string[]>([]);
  let preview = $state<{ read: number; total: number; firstBad: string } | null>(null);
  let suggestion = $state<{ pattern: string; note: string } | null>(null);
  let col = $state<SheetColumn>("probe");
  let val = $state("");
  let csv = $state(false);
  let pasteListing = $state("");
  let pasteNames = $state("");
  let editing = $state<{ row: number; col: SheetColumn; value: string } | null>(null);
  let patEl = $state<HTMLInputElement | null>(null);
  let written = $state<string[]>([]);

  async function load(experiment: string) {
    err = "";
    try {
      const a = api();
      [draft, tokens, ladders] = await Promise.all([a.draft(experiment), a.tokens(), a.ladders()]);
      patterns = [...draft.patterns];
      checks = await a.checkDraft(experiment);
    } catch (e) { err = (e as Error).message; }
  }
  $effect(() => { const id = p; if (id) untrack(() => load(id)); });

  /**
   * Send one draft mutation, then take the server's draft and re-check.
   * Mutations queue, one at a time, so a click made while another is saving
   * is applied after it rather than dropped.
   */
  let pending = $state(0);
  let chain: Promise<void> = Promise.resolve();
  function mutate(fn: () => Promise<Draft>, ok?: (d: Draft) => void): Promise<void> {
    if (ro) return Promise.resolve();
    pending++;
    chain = chain.then(async () => {
      err = "";
      try {
        const d = await fn();
        draft = d;
        patterns = [...d.patterns];
        checks = await api().checkDraft(p);
        ok?.(d);
      } catch (e) { err = (e as Error).message; toast({ icon: "✕", title: "Not saved", body: err }); }
      finally { pending--; }
    });
    return chain;
  }
  const busy = $derived(pending > 0);

  const issues = (k: string) => checks.filter((c) => c.step === k && !c.ok);
  const done = $derived<Record<StepKey, boolean>>({
    source: !!draft?.summary,
    names: !!draft?.pattern_counts.length && !issues("names").length,
    details: !!draft?.pattern_counts.length && !issues("details").length,
    groups: !!draft?.groups && !issues("groups").length,
    create: !!draft?.created,
  });
  const blocking = $derived(checks.filter((c) => !c.ok));
  const stepIx = $derived(STEPS.findIndex((s) => s[0] === step));
  const stepHref = (k: string) => hrefOf(`/p/${p}/import`, { step: k });

  // the command line for this step
  $effect(() => {
    const dir = draft?.source.dirs[draft.source.kind] ?? "FASTQ_DIR";
    ui.cli = step === "source" ? `nerd samples infer "${dir}" -o samples.csv` : step === "names" ? "nerd samples tokens" : step === "create" ? "nerd create samples samples.csv --dry-run" : "nerd samples check samples.csv";
    return () => (ui.cli = "");
  });

  // ---------------------------------------------------------------- source
  async function setSource(kind: "local" | "quest") {
    if (!draft || ro) return;
    draft.source.kind = kind;
    if (kind === "quest" && quest.state !== "ok") checkQuest();
  }
  async function checkQuest() {
    quest = { state: "checking" };
    try {
      const c = await api().checkExecutor("quest");
      quest = { state: c.ok ? "ok" : "fail", check: c };
    } catch (e) { quest = { state: "fail", check: { ok: false, host: "quest", user: "", message: (e as Error).message, checked_at: "" } }; }
  }
  const canList = $derived(!!draft && !ro && (draft.source.kind === "local" || quest.state === "ok"));
  function list(body: { listing?: string; names?: string } = {}) {
    if (!draft) return;
    const kind = draft.source.kind;
    mutate(() => api().draftList(p, { source: kind, dir: draft!.source.dirs[kind], ...body }), () => (sel = []));
  }

  // ---------------------------------------------------------------- names
  const tokColor = (name: string) => tokens.find((t) => t.name === name)?.color ?? "var(--ink-3)";
  function insertToken(name: string) {
    if (ro) return;
    const el = patEl;
    const t = `{${name}}`;
    const cur = patterns[0] ?? "";
    const at = el && document.activeElement === el ? el.selectionStart ?? cur.length : cur.length;
    patterns[0] = cur.slice(0, at) + t + cur.slice(at);
    queueMicrotask(() => { el?.focus(); el?.setSelectionRange(at + t.length, at + t.length); });
  }
  // a live preview of what the patterns read, from the server
  let pvTimer: ReturnType<typeof setTimeout> | undefined;
  $effect(() => {
    const pats = [...patterns];
    const id = p;
    const rows = draft?.rows.length ?? 0;
    clearTimeout(pvTimer);
    if (!rows || step !== "names") { preview = null; return; }
    pvTimer = setTimeout(async () => {
      try {
        const r = await api().previewPatterns(id, pats.filter(Boolean));
        preview = { read: r.rows.length - r.unmatched.length, total: r.rows.length, firstBad: r.unmatched[0] ?? "" };
        suggestion = r.unmatched[0] ? await api().suggestPattern(id, r.unmatched[0]) : null;
      } catch { preview = null; }
    }, 200);
  });
  const applied = $derived(!!draft && draft.pattern_counts.length > 0 && draft.patterns.join("\n") === patterns.filter(Boolean).join("\n"));
  function applyPatterns(next = patterns) {
    if (!draft) return;
    const d = { ...$state.snapshot(draft), patterns: next.filter(Boolean) };
    mutate(() => api().putDraft(p, d));
  }
  function setOverwrite(v: boolean) {
    if (!draft) return;
    const d = { ...$state.snapshot(draft), overwrite_hand_edits: v };
    mutate(() => api().putDraft(p, d));
  }
  const example = $derived(draft?.rows[3]?.cells.sample.value ?? draft?.rows[0]?.cells.sample.value ?? "");
  const exampleParts = $derived.by(() => {
    if (!preview || !example || !draft) return null;
    // colour the example by the tokens of the pattern that reads it
    const pat = patterns.filter(Boolean)[0];
    if (!pat) return null;
    const parts = pat.split(/(\{\w+\})/).filter(Boolean);
    const out: { text: string; tok: string | null }[] = [];
    let rest = example;
    for (let i = 0; i < parts.length; i++) {
      const m = parts[i].match(/^\{(\w+)\}$/);
      if (!m) {
        if (!rest.startsWith(parts[i])) return null;
        out.push({ text: parts[i], tok: null });
        rest = rest.slice(parts[i].length);
        continue;
      }
      const next = parts[i + 1];
      const end = next && !next.startsWith("{") ? rest.indexOf(next) : rest.length;
      if (end < 0) return null;
      out.push({ text: rest.slice(0, end), tok: m[1] });
      rest = rest.slice(end);
    }
    return rest ? null : out;
  });

  // ---------------------------------------------------------------- details
  const empties = $derived(draft ? draft.fills.filter((f) => draft!.rows.some((r) => !r.cells[f.column].value)) : []);
  $effect(() => { const c = col; untrack(() => { val = draft?.fills.find((f) => f.column === c)?.suggested ?? ""; }); });
  function fill(column: SheetColumn, value: string, rows?: number[]) {
    mutate(() => api().fill(p, { column, value, rows }));
  }
  function fillAll() {
    for (const f of empties) mutate(() => api().fill(p, { column: f.column, value: f.suggested }));
  }

  const badRows = $derived(draft ? draft.rows.flatMap((r, i) => (r.cells.construct.source === "bad" ? [i] : [])) : []);
  /** the experiment's construct, offered in one click for a name it doesn't know */
  const known = $derived(proj.inputs?.registry.constructs[0]?.disp_name ?? "");

  // new constructs, buffers and sequencing runs (0.2's "+ create"): staged in the draft, created with the samples
  const ENT_LABEL: Record<EntityType, string> = { construct: "construct", buffer: "buffer", sequencing_run: "sequencing run" };
  const ENT_TYPES: EntityType[] = ["construct", "buffer", "sequencing_run"];
  let entFields = $state<EntityFields | null>(null);
  let dialog = $state<{ type: EntityType; value: string; mode: "new" | "existing" } | null>(null);
  /** Values the sheet names that are in neither the experiment, the lab registry nor this draft. */
  const unknown = $derived(draft ? ENT_TYPES.flatMap((t) => Object.entries(draft!.resolution[t] ?? {})
    .filter(([v, s]) => v && s === "missing")
    .map(([v]) => ({ type: t, value: v, rows: draft!.rows.filter((r) => r.cells[t].value === v).length }))) : []);
  const stagedList = $derived(draft ? ENT_TYPES.flatMap((t) => (draft!.staged[t] ?? []).map((r) => ({ type: t, value: String(r[entFields?.lookup[t] ?? (t === "sequencing_run" ? "run_name" : "disp_name")] ?? "") }))) : []);
  const copyable = $derived(draft ? [...new Set([
    ...(proj.inputs?.registry.constructs ?? []).map((c) => c.disp_name),
    ...Object.entries(draft.resolution.construct ?? {}).filter(([, s]) => s !== "missing").map(([v]) => v),
    ...(draft.staged.construct ?? []).map((r) => String(r.disp_name ?? "")),
  ].filter(Boolean))] : []);
  async function newEntry(type: EntityType, value = "", mode: "new" | "existing" = "new") {
    if (ro) return;
    try { entFields ??= await api().entityFields(); dialog = { type, value, mode }; }
    catch (e) { toast({ icon: "✕", title: "Couldn't open the form", body: (e as Error).message }); }
  }
  /** Saved: take the draft, then open the next unknown value, as 0.2 did. */
  const WHERE: Record<string, string> = {
    added_to_lab: "It goes into this experiment and the lab registry when you import.",
    copied: "The lab registry already has it, identical; the import uses that entry.",
    unchanged: "This experiment already has it.",
    experiment_only: "No lab is joined, so it stays in this experiment.",
  };
  function staged(d: Draft, registry: RegistryStatus) {
    const was = dialog!;
    dialog = null;
    draft = d;
    toast({ icon: "＋", title: `Added ${ENT_LABEL[was.type]}`, body: registry ? WHERE[registry] : "It goes into this experiment and the lab registry when you import." });
    api().checkDraft(p).then((c) => (checks = c)).catch(() => {});
    const next = unknown.find((u) => !(u.type === was.type && u.value === was.value));
    if (next) setTimeout(() => newEntry(next.type, next.value), 200);
  }
  /** Assigned an existing construct: take the draft, then open the next unknown value. */
  function assigned(d: Draft, ref: string, n: number, copied: KnownEntry | null) {
    const was = dialog!;
    dialog = null;
    draft = d;
    const from = copied?.sources.find((s) => s.kind === "other")?.experiment;
    toast({ icon: "✓", title: `${n} sample${n === 1 ? "" : "s"} now name ${ref}`,
      body: copied ? `Copied from ${from ?? "another experiment"}${was.type === "construct" ? " with its numbering" : ""}; it goes into this experiment and the lab registry when you import.` : `Was ${was.value}.` });
    api().checkDraft(p).then((c) => (checks = c)).catch(() => {});
    const next = unknown.find((u) => !(u.type === was.type && u.value === was.value));
    if (next) setTimeout(() => newEntry(next.type, next.value, next.type === "sequencing_run" ? "new" : "existing"), 200);
  }

  // entry files (.construct, .buffer, .seqrun), as `nerd export entries` writes them
  let filesOpen = $state(false);
  let filesPath = $state("");
  let filesBusy = $state(false);
  let filesResult = $state<StagedFiles | null>(null);
  async function pickEntries(folder: boolean) {
    try {
      const chosen = folder ? (await api().chooseFolder())?.path : await api().chooseFile();
      if (chosen) filesPath = chosen;
    } catch (e) { toast({ icon: "✕", title: "Nothing chosen", body: (e as Error).message }); }
  }
  async function stageFiles() {
    const paths = filesPath.split("\n").map((s) => s.trim()).filter(Boolean);
    if (!paths.length || ro) return;
    filesBusy = true;
    try {
      const r = await api().stageFiles(p, paths);
      draft = r.draft;
      filesResult = r.result;
      const n = r.result.staged.length, bad = r.result.errors.length;
      toast({ icon: bad ? "!" : "＋", title: `Added ${n} entr${n === 1 ? "y" : "ies"} from files`,
        body: bad ? `${bad} file${bad === 1 ? "" : "s"} could not be added; see the list.` : "They go into this experiment and the lab registry when you import." });
      api().checkDraft(p).then((c) => (checks = c)).catch(() => {});
    } catch (e) { toast({ icon: "✕", title: "Not added", body: (e as Error).message }); }
    finally { filesBusy = false; }
  }
  function unstage(type: EntityType, value: string) {
    mutate(() => api().unstageEntity(p, type, value));
  }

  // ---------------------------------------------------------------- groups
  const timeGroups = $derived(draft?.groups?.filter((g) => g.varies === "time") ?? []);

  // ---------------------------------------------------------------- reaction times
  /** A group's times: its saved ladder's, or the times typed for it (ladder -1). */
  const groupTimes = (g: DraftGroup): number[] | null =>
    g.ladder == null ? null : g.ladder >= 0 && ladders[g.ladder] ? ladders[g.ladder].times_s : g.ladder_points ?? null;
  let typing = $state<{ label: string; text: string } | null>(null);
  function startTyping(g: DraftGroup) { typing = { label: g.label, text: timesText(groupTimes(g) ?? []) }; }
  function saveTyped() {
    const t = typing;
    if (!t) return;
    if (!parseTimes(t.text).length) { toast({ icon: "✕", title: "No times", body: "Write them like 30s, 5min, 1h, or seconds." }); return; }
    typing = null;
    mutate(() => api().setLadderTimes(p, t.label, t.text));
  }
  let ladName = $state(""), ladText = $state("");
  const ladPreview = $derived(parseTimes(ladText));
  async function saveNewLadder() {
    try {
      ladders = await api().saveLadder(ladName.trim(), ladText);
      toast({ icon: "✓", title: `Saved ${ladName.trim()}`, body: `${ladPreview.length} times` });
      ladName = ""; ladText = "";
      if (p) draft = await api().draft(p);   // indexes into the ladders may have moved
    } catch (e) { toast({ icon: "✕", title: "Not saved", body: (e as Error).message }); }
  }
  let gridText = $state("");
  /** One line per time-course group, in the order listed; an empty line leaves that group as it is. */
  async function applyGrid() {
    const lines = gridText.split("\n");
    const groups = timeGroups;
    let n = 0;
    for (let i = 0; i < groups.length && i < lines.length; i++) {
      if (!parseTimes(lines[i]).length) continue;
      const label = groups[i].label, text = lines[i];
      n++;
      void mutate(() => api().setLadderTimes(p, label, text));
    }
    await chain;
    if (n) { toast({ icon: "✓", title: `Times set for ${n} group${n > 1 ? "s" : ""}` }); gridText = ""; }
    else toast({ icon: "✕", title: "No times", body: "Paste one line of times per group." });
  }

  // ---------------------------------------------------------------- create
  let created = $state<{ samples: number; reaction_groups: number } | null>(null);
  let toLab = $state<{ kind: string; name: string }[]>([]);
  async function doImport() {
    if (ro || blocking.length) return;
    await chain;
    pending++;
    try {
      const r = await api().importDraft(p);
      if (!r.ok) { toast({ icon: "✕", title: "Not imported", body: (r.errors ?? []).join(" · ") }); checks = await api().checkDraft(p); return; }
      created = r.counts ?? null;
      toLab = r.added_to_lab ?? [];
      draft = await api().draft(p);
    } catch (e) { toast({ icon: "✕", title: "Not imported", body: (e as Error).message }); }
    finally { pending--; }
  }
  /** Import a sample sheet or create config straight away (nerd create samples SHEET). */
  let sheetBusy = $state(false);
  async function importSheet() {
    if (ro) return;
    sheetBusy = true;
    try {
      const path = await api().chooseFile();
      if (!path) return;
      const r = await api().importSheet(p, path);
      if (!r.ok) { toast({ icon: "✕", title: "Not imported", body: r.errors.map((x) => x.line).join(" · ") || r.status }, 10000); return; }
      const n = Object.entries(r.counts).filter(([, v]) => v).map(([k, v]) => `${v} ${k}`).join(" · ");
      toast({ icon: "✓", title: "Imported the sheet", body: n || "Nothing new: everything in it was already imported." }, 6000);
      await refresh(["tree", "tasks"]);
    } catch (e) { toast({ icon: "✕", title: "Not imported", body: (e as Error).message }, 10000); }
    finally { sheetBusy = false; }
  }
  /** The FASTQ folder from the native picker, or a folder dropped from Finder. */
  async function chooseFastq() {
    if (!draft || ro) return;
    try { const f = await api().chooseFolder(); if (f) draft.source.dirs.local = f.path; }
    catch (e) { toast({ icon: "✕", title: "No folder", body: (e as Error).message }); }
  }
  async function dropFastq(e: DragEvent) {
    if (!draft || ro || draft.source.kind !== "local") return;
    try {
      const r = await droppedFolders(e);
      if (r.folders.length) draft.source.dirs.local = r.folders[0].path;
      if (r.folders.length > 1) toast({ icon: "?", title: "Several folders have that name", body: `Using the latest: ${r.folders[0].path}. Choose… picks another.` }, 8000);
      else if (r.error) toast({ icon: "✕", title: "No folder", body: r.error });
    } catch (err) { toast({ icon: "✕", title: "No folder", body: (err as Error).message }); }
  }
  async function doWrite() {
    try {
      written = (await api().writeConfig(p, csv)).paths;
      toast({ icon: "✓", title: `Wrote ${written.length} files`, body: written.join(" · ") });
    } catch (e) { toast({ icon: "✕", title: "Not written", body: (e as Error).message }); }
  }

  // ---------------------------------------------------------------- the sheet
  const rows = $derived(draft?.rows ?? []);
  const hi = $derived(new Set(STEPCOLS[step] ?? []));
  function toggleSel(i: number) { sel = sel.includes(i) ? sel.filter((x) => x !== i) : [...sel, i]; }
  function toggleAll() { sel = sel.length === rows.length ? [] : rows.map((_, i) => i); }
  function startEdit(i: number, k: SheetColumn) {
    if (ro || !EDITABLE.has(k) || !draft) return;
    editing = { row: i, col: k, value: draft.rows[i].cells[k].value };
  }
  function commitEdit() {
    const e = editing;
    editing = null;
    if (!e || !draft || draft.rows[e.row].cells[e.col].value === e.value) return;
    const d = $state.snapshot(draft) as Draft;
    d.rows[e.row].cells[e.col] = { value: e.value, source: "hand" };
    mutate(() => api().putDraft(p, d));
  }
  const autofocus = (el: HTMLInputElement) => { el.focus(); el.select(); };
</script>

<h1>New samples <span class="faint" style="font-size:13px;font-weight:400">in {expName(p)}{draft ? ` · draft saved` : ""}{busy ? " · saving…" : ""}</span></h1>
<div style="margin:12px 0 18px">
  <nav class="steps7 cr7">
    {#each STEPS as [k, l], i (k)}
      {#if i > 0}<span class="chev">›</span>{/if}
      <a href={stepHref(k)} class="st7" class:on={step === k}><span class="n7" class:ok={done[k]}>{done[k] ? "✓" : i + 1}</span>{l}</a>
    {/each}
  </nav>
</div>

{#if ro && draft}
  <div class="notice lock" style="margin-bottom:14px">Only {netid(draft.owner)} can create samples in this experiment.</div>
{/if}
{#if err && !draft}<div class="notice warn">{err}</div>{/if}

{#if draft}
  <div class="crbody">
    {#if step === "source"}
      <h2>Where are the reads?</h2>
      <p class="muted">Point nerd at the FASTQ folder. It lists the files and pairs R1 with R2, which fills sample_name, fq_dir, r1_file and r2_file.</p>
      <div class="srcseg">
        <button class:on={draft.source.kind === "local"} onclick={() => setSource("local")} disabled={ro}>Local <span class="faint">this computer</span></button>
        <button class:on={draft.source.kind === "quest"} onclick={() => setSource("quest")} disabled={ro}>
          <i class="qdot" class:ok={quest.state === "ok"} class:chk={quest.state === "checking"}></i>Quest
          <span class="faint">{quest.state === "ok" ? "connected" : quest.state === "checking" ? "checking…" : "HPC over SSH"}</span>
        </button>
        <button disabled title="Coming soon">SRA <span class="faint">coming soon</span></button>
      </div>
      {#if draft.source.kind === "quest"}
        <div class="qline" class:ok={quest.state === "ok"}>
          {#if quest.state === "ok" && quest.check}
            <Mark s="completed" /> Connected to <span class="mono">{quest.check.host}</span> as {quest.check.user} · {quest.check.message}
            <a href={"#"} onclick={(e) => { e.preventDefault(); checkQuest(); }}>check again</a>
          {:else if quest.state === "fail"}
            <Mark s="failed" /> {quest.check?.message ?? "Can't reach Quest"} <a href={"#"} onclick={(e) => { e.preventDefault(); checkQuest(); }}>check again</a>
          {:else}
            <span class="mk run"></span> Checking the connection to Quest…
          {/if}
        </div>
      {/if}
      <label class="srow" style="margin-top:14px">
        <span class="k">FASTQ folder <span class="faint mono">fq_dir</span></span>
        <span class="row" style="gap:6px">
          <input class="input mono grow" bind:value={draft.source.dirs[draft.source.kind]} disabled={ro}
            ondragover={(e) => e.preventDefault()} ondrop={dropFastq} placeholder={draft.source.kind === "local" ? "type a path, choose, or drag a folder here" : ""} />
          {#if draft.source.kind === "local"}<button class="btn" onclick={(e) => { e.preventDefault(); chooseFastq(); }} disabled={ro}>Choose…</button>{/if}
          <button class="btn primary" onclick={() => list()} disabled={!canList || busy}>List folder and pair reads</button>
        </span>
      </label>
      {#if draft.summary}
        <div class="notice" style="margin-top:12px">
          <Mark s="completed" /> {draft.summary.files} files · <b>{draft.summary.pairs} pairs</b>, R1 and R2 paired automatically · {draft.summary.unpaired} files without a mate{draft.source.kind === "quest" ? " · listed on Quest" : ""}
        </div>
      {/if}
      <details class="fold7">
        <summary>Can't list the folder? Paste its listing</summary>
        <p class="faint">The output of <span class="mono">ls</span>, local or on Quest.</p>
        <textarea class="input mono" rows="3" bind:value={pasteListing} placeholder={"001_fourU_WT_18c_a_1_p_S97_R1.fastq.gz\n001_fourU_WT_18c_a_1_p_S97_R2.fastq.gz"}></textarea>
        <button class="btn sm" style="margin-top:6px" disabled={ro || !pasteListing.trim()} onclick={() => list({ listing: pasteListing })}>Pair reads and build rows</button>
      </details>
      <details class="fold7">
        <summary>No FASTQ files yet? Paste sample names</summary>
        <textarea class="input mono" rows="3" bind:value={pasteNames} placeholder="one sample name per line"></textarea>
        <button class="btn sm" style="margin-top:6px" disabled={ro || !pasteNames.trim()} onclick={() => list({ names: pasteNames })}>Build rows from names</button>
      </details>
      <div class="row" style="margin-top:10px;gap:8px"><span class="faint">Or start from a sample sheet you already have:</span><button class="btn sm" onclick={importSheet} disabled={ro || sheetBusy}>{sheetBusy ? "Importing…" : "Import a sample sheet…"}</button></div>

    {:else if step === "names"}
      <h2>Read the details out of the names</h2>
      <p class="muted">Click tokens to build a pattern, typing your own delimiters between them. A token takes everything up to the next delimiter.</p>
      <div class="tokpal">
        {#each tokens as t (t.name)}
          <button class="tokb" style="--tc:{tokColor(t.name)}" use:tip={`<b>{${t.name}}</b><br>${t.help}`} onclick={() => insertToken(t.name)} disabled={ro}>{t.name}</button>
        {/each}
        <button class="tokb add" onclick={() => toast({ icon: "＋", title: "New token", body: "A name, the column it fills, and its type (text, whole number, number). Saved with the experiment." })}>＋ Token</button>
      </div>
      <div class="patrow">
        <input class="patin mono" bind:this={patEl} bind:value={patterns[0]} disabled={ro} spellcheck="false" aria-label="Name pattern" />
        <button class="btn primary" onclick={() => applyPatterns()} disabled={ro || busy || !draft.rows.length || applied}>{applied ? "Applied" : "Apply to table"}</button>
      </div>
      {#each patterns.slice(1) as pat, j (j)}
        <div class="patrow">
          <input class="patin mono" bind:value={patterns[j + 1]} disabled={ro} spellcheck="false" aria-label="Extra pattern" />
          <span class="faint" style="font-size:12px;width:150px">
            {draft.pattern_counts[j + 1] ?? 0} names
            <a href={"#"} title="Remove this pattern" style="margin-left:8px" onclick={(e) => { e.preventDefault(); applyPatterns(patterns.filter((_, x) => x !== j + 1)); }}>✕</a>
          </span>
        </div>
        {void pat}
      {/each}
      <label class="checkline"><input type="checkbox" checked={draft.overwrite_hand_edits} disabled={ro} onchange={(e) => setOverwrite(e.currentTarget.checked)} /> overwrite cells I edited by hand</label>
      {#if exampleParts}
        <div class="exname">e.g. <span class="mono">{#each exampleParts as part, i (i)}{#if part.tok}<b style="color:{tokColor(part.tok)}">{part.text}</b>{:else}{part.text}{/if}{/each}</span></div>
      {:else if example}
        <div class="exname">e.g. <span class="mono">{example}</span></div>
      {/if}
      {#if !draft.rows.length}
        <div class="faint" style="margin-top:10px">No rows yet. <a href={stepHref("source")}>List the FASTQ folder</a> first.</div>
      {:else if preview}
        <div class="row" style="margin-top:10px;gap:10px">
          <Mark s={preview.read === preview.total ? "completed" : "completed_with_warnings"} />
          <b>{preview.read} of {preview.total} names {applied ? "read" : "match"}</b>
          {#if preview.firstBad}
            <span class="muted">{preview.total - preview.read} don't match, e.g. <span class="mono">{preview.firstBad}</span></span>
            {#if suggestion && !ro}
              <button class="btn sm" use:tip={`<span class="mono">${suggestion.pattern}</span><br>${suggestion.note}`} onclick={() => applyPatterns([...patterns, suggestion!.pattern])}>Add a pattern for names like this</button>
            {/if}
            <a href={"#"} onclick={(e) => { e.preventDefault(); toast({ icon: "✎", title: "Fill them by hand", body: "Double-click a cell in the sheet below; hand-typed cells are protected from later fills." }); }}>fill them by hand</a>
          {/if}
          {#if !applied}<span class="faint">· not applied yet</span>{/if}
        </div>
      {/if}

    {:else if step === "details"}
      <h2>Fill the other details</h2>
      <p class="muted">Most of these are the same for a whole run: probe, concentration, buffer, RT, who did it, the sequencing run. Set a column on every row at once, or on the rows you select.</p>
      <div class="fillbar">
        <select class="input" bind:value={col} disabled={ro}>
          {#each draft.fills as f (f.column)}<option value={f.column}>{f.column}</option>{/each}
          <option value="construct">construct</option>
        </select>
        <input class="input" bind:value={val} style="width:220px" disabled={ro} />
        <button class="btn primary" disabled={ro || busy || !rows.length} onclick={() => fill(col, val)}>Set on all rows</button>
        <button class="btn" disabled={ro || busy || !sel.length} onclick={() => fill(col, val, sel)}>Set on {sel.length || "selected"} rows</button>
      </div>
      <div class="row wrap" style="gap:6px;margin-top:8px">
        <span class="faint">Still empty:</span>
        {#each empties as f (f.column)}
          <button class="fchip" disabled={ro || !rows.length} onclick={() => fill(f.column, f.suggested)}>{f.column} = <b>{f.suggested}</b></button>
        {:else}
          <span class="faint">nothing ✓</span>
        {/each}
        {#if empties.length > 1 && rows.length && !ro}<button class="btn ghost sm" onclick={fillAll}>Use all suggestions</button>{/if}
      </div>
      {#if unknown.length}
        <div class="notice warn" style="margin-top:14px">
          <b>Not in this experiment or the lab registry yet</b>
          <div class="col" style="gap:6px;margin-top:6px">
            {#each unknown as u (u.type + u.value)}
              <div class="row wrap" style="gap:6px">
                <span>{ENT_LABEL[u.type]} <b class="mono">{u.value}</b> <span class="faint">({u.rows} sample{u.rows === 1 ? "" : "s"})</span></span>
                <button class="btn sm primary" disabled={ro} onclick={() => newEntry(u.type, u.value)}>＋ Create {ENT_LABEL[u.type]}…</button>
                {#if u.type === "construct"}
                  {#if known && known !== u.value}
                    <button class="btn sm" disabled={ro} onclick={() => fill("construct", known, badRows.filter((i) => draft!.rows[i].cells.construct.value === u.value))}>Use {known}</button>
                  {/if}
                {/if}
                {#if u.type !== "sequencing_run"}
                  <button class="btn sm" disabled={ro} onclick={() => newEntry(u.type, u.value, "existing")}>Use an existing {ENT_LABEL[u.type]}…</button>
                {/if}
              </div>
            {/each}
          </div>
        </div>
      {/if}
      <div class="newents">
        <span class="faint">New entries:</span>
        <button class="btn ghost sm" disabled={ro} onclick={() => newEntry("construct")}>＋ Construct</button>
        <button class="btn ghost sm" disabled={ro} onclick={() => newEntry("buffer")}>＋ Buffer</button>
        <button class="btn ghost sm" disabled={ro} onclick={() => newEntry("sequencing_run")}>＋ Sequencing run</button>
        <button class="btn ghost sm" disabled={ro} onclick={() => (filesOpen = !filesOpen)} aria-expanded={filesOpen}>⇪ From files…</button>
      </div>
      {#if filesOpen}
        <div class="entfiles">
          <div class="muted">Add constructs, buffers and sequencing runs from <span class="mono">.construct</span>, <span class="mono">.buffer</span> and <span class="mono">.seqrun</span> files, or a folder of them (write them from an old <span class="mono">nerd.sqlite</span> with <span class="mono">nerd export entries --from-db FILE -o FOLDER</span>). A construct keeps its numbering.</div>
          <div class="row wrap" style="gap:6px;margin-top:6px">
            <textarea class="input mono grow" rows="1" bind:value={filesPath} placeholder="~/entries  (a folder, or files: one per line)" aria-label="Entry files or folder"></textarea>
            <button class="btn sm" disabled={ro} onclick={() => pickEntries(true)}>Choose folder…</button>
            <button class="btn sm" disabled={ro} onclick={() => pickEntries(false)}>Choose file…</button>
            <button class="btn sm primary" disabled={ro || filesBusy || !filesPath.trim()} onclick={stageFiles}>{filesBusy ? "Adding…" : "Add"}</button>
          </div>
          {#if filesResult}
            <div class="col" style="gap:2px;margin-top:6px;font-size:12px">
              {#each filesResult.staged as s (s.file)}<div>✓ {ENT_LABEL[s.type]} <b class="mono">{s.value}</b> <span class="faint">{s.file}</span></div>{/each}
              {#each filesResult.errors as x (x.file)}<div class="bad">✕ <span class="mono">{x.file}</span>: {x.error}{#if x.hint} <span class="faint">{x.hint}</span>{/if}</div>{/each}
            </div>
          {/if}
        </div>
      {/if}
      {#if stagedList.length}
        <div class="row wrap" style="gap:6px;margin-top:8px">
          <span class="faint">New in this import:</span>
          {#each stagedList as e (e.type + e.value)}
            <span class="tag">{ENT_LABEL[e.type]} <b class="mono">{e.value}</b>
              {#if !ro}<button class="btn ghost sm" style="padding:0 4px" aria-label="Remove {e.value}" onclick={() => unstage(e.type, e.value)}>✕</button>{/if}</span>
          {/each}
        </div>
      {/if}

    {:else if step === "groups"}
      <h2>Group the reactions</h2>
      <p class="muted">A group is one set of conditions (construct, buffer, temperature, replicate) measured over time. Time points in the names are indexes (tp1, tp2, …), so each group needs its reaction times, in order: pick a saved time ladder, type the times, or paste them for many groups at once.</p>
      <div class="row" style="gap:8px;margin-bottom:12px">
        <button class="btn" class:primary={!draft.groups} disabled={ro || busy || !draft.pattern_counts.length} onclick={() => mutate(() => api().findGroups(p))}>{draft.groups ? "Find again" : "Find time courses"}</button>
        {#if !draft.pattern_counts.length}<span class="faint">Read the names first.</span>{/if}
      </div>
      {#if draft.groups}
        <div class="grp7">
          <div class="tablewrap">
            <table class="t">
              <thead><tr><th>Label</th><th>Conditions</th><th>Samples</th><th>Time points</th><th>Reaction times</th></tr></thead>
              <tbody>
                {#each draft.groups as g (g.label)}
                  {@const ep = g.varies !== "time"}
                  <tr>
                    <td class="mono"><b>{g.label}</b></td>
                    <td class="muted">{g.conditions}</td>
                    <td class="tabnum">{g.n_samples}</td>
                    <td class="tabnum">{ep ? "–" : g.n_time_points}</td>
                    <td>
                      {#if ep}
                        <span class="faint">fixed: 10 min</span>
                      {:else if typing?.label === g.label}
                        <span class="row" style="gap:4px">
                          <!-- svelte-ignore a11y_autofocus -->
                          <input class="input sm mono grow" autofocus placeholder="30s, 1min, 2min, 5min" bind:value={typing.text}
                            onkeydown={(e) => { if (e.key === "Enter") saveTyped(); else if (e.key === "Escape") typing = null; }} />
                          <button class="btn sm primary" onclick={saveTyped}>Set</button>
                          <button class="btn sm ghost" onclick={() => (typing = null)}>Cancel</button>
                        </span>
                        <span class="faint" style="font-size:11px">{parseTimes(typing.text).length} of {g.n_time_points} times{parseTimes(typing.text).length ? ": " + parseTimes(typing.text).map(fmtTime).join(" · ") : ""}</span>
                      {:else if groupTimes(g)}
                        {@const ts = groupTimes(g) ?? []}
                        {#if g.ladder != null && g.ladder >= 0}<b class="ladname">{ladders[g.ladder]?.name}</b>{/if}
                        <span class="ladder">{ts.map(fmtTime).join(" · ")}</span>
                        {#if ts.length < g.n_time_points}<span class="ladwarn">only {ts.length} times for {g.n_time_points} time points</span>{/if}
                        {#if !ro}
                          <span class="ladlinks">
                            <a href={"#"} onclick={(e) => { e.preventDefault(); startTyping(g); }}>edit</a>
                            <a href={"#"} onclick={(e) => { e.preventDefault(); mutate(() => api().setLadder(p, g.label, null)); }}>clear</a>
                          </span>
                        {/if}
                      {:else}
                        <span class="row" style="gap:4px 8px;flex-wrap:wrap">
                          <select class="input sm" disabled={ro} onchange={(e) => { const v = e.currentTarget.value; if (v !== "") mutate(() => api().setLadder(p, g.label, +v)); }}>
                            <option value="">choose a ladder…</option>
                            {#each ladders as l, i (i)}<option value={i} disabled={l.times_s.length < g.n_time_points}>{l.name} ({l.times_s.length})</option>{/each}
                          </select>
                          {#if !ro}<a class="ladtype" href={"#"} onclick={(e) => { e.preventDefault(); startTyping(g); }}>or type times</a>{/if}
                        </span>
                        <span class="faint" style="font-size:11px">needs {g.n_time_points} times</span>
                      {/if}
                    </td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
          <aside class="ladders">
            <h4>Saved time ladders</h4>
            {#each ladders as l, i (i)}
              <div class="lad"><b>{l.name}</b><span class="faint">{l.times_s.map(fmtTime).join(" · ")}</span></div>
            {:else}
              <div class="faint" style="font-size:12px">None yet. Save one below and reuse it across groups; a handful usually cover a whole run.</div>
            {/each}
            {#if ladders.length}
              <button class="btn sm primary ladfill" disabled={ro || busy} onclick={() => mutate(() => api().setLadder(p, "*", null))}>Fill the rest with the first ladder that fits</button>
            {/if}
            {#if !ro}
              <div class="ladnew">
                <h4>New ladder</h4>
                <input class="input sm" placeholder="name, e.g. 45C standard" bind:value={ladName} />
                <textarea class="input sm mono" rows="2" placeholder="30, 60, 120, 300  or  3min, 6min, 10min" bind:value={ladText}></textarea>
                {#if ladPreview.length}<span class="faint" style="font-size:11px">{ladPreview.length} times: {ladPreview.map(fmtTime).join(" · ")}</span>{/if}
                <button class="btn sm" disabled={!ladName.trim() || !ladPreview.length} onclick={saveNewLadder}>Save ladder</button>
              </div>
              <details class="fold7">
                <summary>Paste times for many groups at once</summary>
                <p class="faint" style="font-size:11px;margin:6px 0 0">One line per group, in the order listed ({timeGroups.map((g) => g.label).join(", ")}). Tabs, commas or spaces between times; bare numbers are seconds. An empty line skips a group.</p>
                <textarea class="input sm mono" rows="5" placeholder={"30\t60\t1200\t2400\n180\t360\t600\t1500"} bind:value={gridText}></textarea>
                <button class="btn sm" style="margin-top:6px" disabled={busy || !gridText.trim()} onclick={applyGrid}>Set times</button>
              </details>
            {/if}
          </aside>
        </div>
      {/if}

    {:else}
      {#if draft.created || created}
        <div class="empty" style="text-align:left;padding:24px 0">
          <div style="font-size:24px;font-weight:600"><Mark s="completed" /> {created?.samples ?? rows.length} samples created in {created?.reaction_groups ?? draft.groups?.length ?? 0} reaction groups</div>
          <div class="muted" style="margin:6px 0 16px">They're in the sidebar, not counted yet.</div>
          {#if toLab.length}<div class="muted" style="margin:-8px 0 16px">Added to the lab registry: {toLab.map((x) => `${x.kind} ${x.name}`).join(", ")}.</div>{/if}
          <a class="btn primary" href={hrefOf(`/p/${p}/count`, { f: "notrun" })}>Count them →</a>
        </div>
      {:else}
        <h2>Check and create</h2>
        <div class="checks7">
          {#each checks as c (c.step)}
            <a href={stepHref(c.step)} class={c.ok ? "ok" : "bad"}>
              <Mark s={c.ok ? "completed" : "completed_with_warnings"} /><span>{c.message}</span>{#if !c.ok}<b>Fix ›</b>{/if}
            </a>
          {/each}
        </div>
        <div style="font-size:24px;font-weight:600;margin-top:18px">{rows.length} samples in {draft.groups?.length ?? 0} reaction groups</div>
        <div class="muted">into {expName(p)}</div>
        <div class="row" style="margin-top:16px;gap:10px">
          <button class="btn primary" disabled={!!blocking.length || ro || busy} onclick={doImport}>Import into {expName(p)}</button>
          <button class="btn" disabled={!!blocking.length} onclick={doWrite}>Write config files</button>
          <label class="checkline" style="margin:0"><input type="checkbox" bind:checked={csv} /> write every table as CSV instead</label>
        </div>
        <div class="faint" style="margin-top:6px">
          {ro ? `Only ${netid(draft.owner)} can create samples in this experiment.` : blocking.length ? "Fix the items above first." : "All or nothing: every sample is imported, or none."}
        </div>
        {#if written.length}<div class="faint mono" style="margin-top:6px">{written.join(" · ")}</div>{/if}
      {/if}
    {/if}

    <div class="row between" style="margin-top:18px">
      {#if stepIx > 0}<a class="btn ghost" href={stepHref(STEPS[stepIx - 1][0])}>← {STEPS[stepIx - 1][1]}</a>{:else}<span></span>{/if}
      {#if stepIx < STEPS.length - 1}<a class="btn" href={stepHref(STEPS[stepIx + 1][0])}>{STEPS[stepIx + 1][1]} →</a>{/if}
    </div>
  </div>

  <div class="row between" style="margin:18px 0 6px">
    <b>Sample sheet <span class="faint" style="font-weight:400">· {rows.length} rows</span></b>
    <div class="legend7">
      <span><i class="f"></i>from FASTQ</span><span><i class="pt"></i>from the name</span><span><i class="b"></i>filled in bulk</span>
      <span><i class="g"></i>from the group</span><span><i class="h"></i>typed by hand</span><span><i class="bad"></i>needs a fix</span>
    </div>
  </div>
  <div class="tablewrap sheet7">
    <table class="t">
      <thead>
        <tr>
          <th class="ck"><input type="checkbox" checked={!!rows.length && sel.length === rows.length} onchange={toggleAll} aria-label="Select every row" /></th>
          {#each SHEET_COLUMNS as [k, l] (k)}<th class:hi={hi.has(k)}>{l}</th>{/each}
        </tr>
      </thead>
      <tbody>
        {#each rows as r, i (i)}
          <tr class:sel={sel.includes(i)}>
            <td class="ck"><input type="checkbox" checked={sel.includes(i)} onchange={() => toggleSel(i)} aria-label="Select row {i + 1}" /></td>
            {#each SHEET_COLUMNS as [k] (k)}
              {@const c = r.cells[k]}
              <td class="c7 {SRC_CLASS[c.source] ?? ''}" class:hi={hi.has(k)} class:mono={k === "sample" || k === "r1" || k === "r2"} ondblclick={() => startEdit(i, k)}>
                {#if editing && editing.row === i && editing.col === k}
                  <input class="input sm" style="width:9em" bind:value={editing.value} use:autofocus onblur={commitEdit}
                    onkeydown={(e) => { if (e.key === "Enter") commitEdit(); if (e.key === "Escape") editing = null; }} />
                {:else if c.value}{c.value}{:else}<span class="faint">–</span>{/if}
              </td>
            {/each}
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
  {#if !rows.length}
    <div class="empty7">No rows yet. <a href={stepHref("source")}>List the FASTQ folder</a> in step 1 to fill the sheet: one row per R1/R2 pair.</div>
  {/if}
{:else if !err}
  <div class="faint">Loading the draft…</div>
{/if}

{#if dialog && entFields && draft}
  <EntityDialog experiment={p} type={dialog.type} value={dialog.value} mode={dialog.mode} fields={entFields} constructs={copyable}
    onclose={() => (dialog = null)} onsaved={staged} onassigned={assigned} />
{/if}

