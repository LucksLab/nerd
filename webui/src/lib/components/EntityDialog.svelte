<script lang="ts">
  /**
   * New construct, buffer or sequencing run, for the sample draft (as 0.2's
   * create page had). Saving stages it in the draft (POST .../draft/stage);
   * the import creates it together with the samples, all or nothing.
   *
   * A construct also takes its numbering: one row per base with its site and
   * primer-site label (0 5' primer, 1 target, 2 3' primer/RT). nerd seeds it
   * from the sequence's case (lowercase primers, UPPERCASE target) or copies
   * another construct's sites and labels; cells can be typed or pasted
   * (tab-separated, as from a spreadsheet).
   *
   * For a construct or buffer the samples name (``value``), "Use an
   * existing construct/buffer" assigns those samples one nerd already knows
   * instead: the lab's, this experiment's, one staged in this import, or one
   * from your other experiments (copied into this import; a construct with
   * its numbering). A name need not mean the same entry in every run.
   */
  import type { ConstructSource, Draft, EntityFields, EntityType, KnownEntry, NtRow, RegistryStatus } from "../api/types";
  import { api } from "../stores/session.svelte";

  let { experiment, type, value = "", fields, constructs = [], mode = "new", onclose, onsaved, onassigned }: {
    experiment: string;
    type: EntityType;
    /** the name the samples use, filled in for a value the sheet names */
    value?: string;
    fields: EntityFields;
    /** constructs whose numbering can be copied */
    constructs?: string[];
    onclose: () => void;
    onsaved: (d: Draft, registry: RegistryStatus) => void;
    /** open on "Use an existing construct/buffer" */
    mode?: "new" | "existing";
    /** the samples naming `value` now name an existing construct or buffer (`ref`) */
    onassigned?: (d: Draft, ref: string, rows: number, staged: KnownEntry | null) => void;
  } = $props();

  // ---- use an existing construct or buffer (only for a value the samples name)
  const canAssign = $derived((type === "construct" || type === "buffer") && !!value && !!onassigned);
  const noun = $derived(type.replace("_", " "));
  let tab = $state<"new" | "existing">("new");
  let known = $state<KnownEntry[] | null>(null);
  let query = $state("");
  let pickKey = $state("");
  $effect(() => { tab = canAssign && mode === "existing" ? "existing" : "new"; });
  $effect(() => {
    if (tab !== "existing" || known) return;
    api().knownEntries(experiment, type as "construct" | "buffer").then((k) => { known = k; pickKey ||= k.find((c) => similar(c))?.key ?? ""; })
      .catch((e) => (error = (e as Error).message));
  });
  const norm = (s: string | null | undefined) => String(s ?? "").toLowerCase().replace(/[^a-z0-9]/g, "");
  function similar(c: KnownEntry) {
    const v = norm(value);
    return !!v && [c.disp_name, c.name].some((n) => { const x = norm(n); return !!x && (x.includes(v) || v.includes(x)); });
  }
  const shown = $derived((known ?? []).filter((c) => {
    const q = query.trim().toLowerCase();
    return !q || [c.disp_name, c.name, c.family, c.composition, c.id, ...c.sources.map((s) => s.experiment)].some((x) => String(x ?? "").toLowerCase().includes(q));
  }).sort((a, b) => Number(similar(b)) - Number(similar(a))));
  const picked = $derived((known ?? []).find((c) => c.key === pickKey) ?? null);
  const SOURCE: Record<ConstructSource["kind"], string> = { staged: "new in this import", experiment: "this experiment", lab: "lab", other: "" };
  const sourceText = (s: ConstructSource) => (s.kind === "other" ? `from ${s.experiment ?? "another experiment"}` : SOURCE[s.kind]);
  async function assign() {
    if (!picked || !onassigned) return;
    busy = "assign"; error = "";
    try {
      const r = await api().assignEntity(experiment, type as "construct" | "buffer", value, picked.key);
      onassigned(r.draft, r.ref, r.rows, r.staged ? picked : null);
    } catch (e) { error = (e as Error).message; }
    finally { busy = ""; }
  }

  const TITLE: Record<EntityType, string> = { construct: "New construct", buffer: "New buffer", sequencing_run: "New sequencing run" };
  const NT_FIELDS = ["site", "base", "base_region"] as const;
  const list = $derived(fields.fields[type]);
  const lookup = $derived(fields.lookup[type]);

  let record = $state<Record<string, string>>({});
  let rows = $state<NtRow[]>([]);
  let rowsFor = $state("");
  let copyFrom = $state("");
  let busy = $state(""), error = $state(""), note = $state("");
  $effect(() => {
    const r: Record<string, string> = {};
    for (const f of fields.fields[type]) r[f.name] = "";
    r[fields.lookup[type]] = value;
    if (type === "construct") r.name = value;
    record = r; rows = []; rowsFor = ""; error = ""; note = "";
  });
  const seq = $derived((record.sequence ?? "").replace(/\s+/g, ""));
  const stale = $derived(type === "construct" && rows.length > 0 && rowsFor !== seq);

  async function number(from?: string) {
    busy = "rows"; error = "";
    try {
      const r = await api().ntRows(experiment, seq, from);
      rows = r.nt_rows.map((x) => ({ site: String(x.site), base: String(x.base), base_region: String(x.base_region) }));
      rowsFor = seq;
      note = from ? `Sites and primer-site labels copied from ${from}; bases from the sequence above.`
        : "Numbered 1… from the sequence's case: lowercase primers (0 at the 5' end, 2 at the 3' end), UPPERCASE target (1). Check the labels.";
    } catch (e) { error = (e as Error).message; }
    finally { busy = ""; }
  }

  /** Paste a block (tab-separated rows) starting at one cell. */
  function paste(e: ClipboardEvent, row: number, col: number) {
    const text = e.clipboardData?.getData("text/plain") ?? "";
    if (!text.includes("\t") && !text.includes("\n")) return;
    e.preventDefault();
    const lines = text.replace(/\r/g, "").replace(/\n$/, "").split("\n").map((l) => l.split("\t"));
    lines.forEach((vals, dr) => {
      const target = rows[row + dr];
      if (!target) return;
      vals.forEach((v, dc) => { const k = NT_FIELDS[col + dc]; if (k) (target as any)[k] = v.trim(); });
    });
  }
  /** Set a label on a run of rows: "0" for rows a..b. */
  let label = $state({ from: "", to: "", region: "0" });
  function labelRange() {
    const a = rows.findIndex((r) => String(r.site) === label.from.trim());
    const b = rows.findIndex((r) => String(r.site) === label.to.trim());
    if (a < 0 || b < 0) { error = "Name two sites from the table."; return; }
    for (let i = Math.min(a, b); i <= Math.max(a, b); i++) rows[i].base_region = label.region;
    error = "";
  }
  const counts = $derived(rows.reduce((n, r) => { n[r.base_region] = (n[r.base_region] ?? 0) + 1; return n; }, {} as Record<string, number>));

  async function save() {
    busy = "save"; error = "";
    try {
      if (type === "construct" && (!rows.length || stale)) await number();
      if (error) return;
      const r = await api().stageEntity(experiment, type, $state.snapshot(record), type === "construct" ? $state.snapshot(rows) : undefined);
      onsaved(r.draft, r.registry);
    } catch (e) { error = (e as Error).message; }
    finally { busy = ""; }
  }
</script>

<div class="modal-bg" role="presentation" onclick={(e) => { if (e.target === e.currentTarget) onclose(); }}>
  <div class="modal ent" role="dialog" aria-label={TITLE[type]} style={type === "construct" ? "width:640px" : ""}>
    <h2 style="margin:0 0 4px">{canAssign ? `${type === "construct" ? "Construct" : "Buffer"} ${value}` : TITLE[type]}</h2>
    {#if canAssign}
      <div class="tabs7" role="tablist">
        <button role="tab" aria-selected={tab === "existing"} class:on={tab === "existing"} onclick={() => (tab = "existing")}>Use an existing {noun}</button>
        <button role="tab" aria-selected={tab === "new"} class:on={tab === "new"} onclick={() => (tab = "new")}>New {noun}</button>
      </div>
    {/if}
    {#if tab === "existing"}
      <div class="muted" style="margin-bottom:10px">
        The samples name <b class="mono">{value}</b>, but a name need not mean the same {noun} in every run. Pick the {noun} these samples are: the lab's, this experiment's, or one from your other experiments (copied into this import{type === "construct" ? " with its numbering" : ""}).
      </div>
      <input class="input" style="width:100%;box-sizing:border-box" bind:value={query} placeholder={type === "construct" ? "Search by name, family, ID or experiment…" : "Search by name, composition, ID or experiment…"} aria-label="Search {noun}s" />
      <div class="known">
        {#if known === null}
          <div class="faint" style="padding:8px">Loading {noun}s…</div>
        {:else if !shown.length}
          <div class="faint" style="padding:8px">{known.length ? "None match." : `nerd knows no ${noun} yet: make a new one.`}</div>
        {:else}
          {#each shown as c (c.key)}
            <button class="kc" class:on={c.key === pickKey} onclick={() => (pickKey = c.key)} aria-label="{type === 'construct' ? 'Construct' : 'Buffer'} {c.disp_name}">
              <span class="mono"><b>{c.disp_name}</b>{#if c.name && c.name !== c.disp_name} <span class="faint">· {c.name}</span>{/if}</span>
              {#if type === "construct"}
                <span class="faint">{c.family ?? ""}{c.version ? ` v${c.version}` : ""} · {c.length} nt</span>
              {:else}
                <span class="faint">pH {c.ph ?? "?"}{c.composition ? ` · ${c.composition}` : ""}</span>
              {/if}
              <span class="grow"></span>
              {#each c.sources as s, i (i)}<span class="tag src-{s.kind}">{sourceText(s)}</span>{/each}
            </button>
          {/each}
        {/if}
      </div>
      {#if picked}
        <div class="preview">
          {#if type === "construct"}
            <div class="mono seq">{picked.sequence}</div>
          {:else}
            <div class="seq">pH {picked.ph ?? "?"} · {picked.composition || "no composition"}</div>
          {/if}
          <div class="faint">
            {picked.id ? `ID ${picked.id} · ` : ""}{#if type === "construct"}{picked.sites ? `sites ${picked.sites}` : "numbered 1… from the case"} · {/if}samples will name it <b class="mono">{picked.ref}</b>{picked.ref === picked.id ? ` (another ${noun} has its disp_name)` : ""}
            {#if picked.copy} · copied into this import, then into this experiment and the lab when you import{/if}
          </div>
        </div>
      {/if}
      {#if error}<div class="err" style="margin-top:8px">{error}</div>{/if}
      <div class="row" style="justify-content:flex-end;gap:8px;margin-top:16px">
        <button class="btn ghost" onclick={onclose}>Cancel</button>
        <button class="btn primary" disabled={!picked || !!busy} onclick={assign}>{busy === "assign" ? "Assigning…" : picked ? `Use ${picked.disp_name} for these samples` : `Pick a ${noun}`}</button>
      </div>
    {:else}
    <div class="muted" style="margin-bottom:12px">
      Created together with the samples when you import them, in this experiment and in the lab registry. Samples name it by its <span class="mono">{lookup}</span>.
      nerd checks it against the lab registry first: {type === "construct" ? "a sequence" : type === "buffer" ? "a name" : "a run name"} already registered with other content is refused.
    </div>
    <div class="col" style="gap:10px">
      {#each list as f (f.name)}
        <label class="f">
          <span>{f.label}{#if f.required}<span class="faint"> *</span>{/if}{#if f.help}<span class="faint"> · {f.help}</span>{/if}</span>
          {#if f.type === "textarea"}
            <textarea class="input mono" rows="3" bind:value={record[f.name]} placeholder={f.name === "sequence" ? "ggaaACGUUCGAcgcuu (lowercase primers, UPPERCASE target)" : ""}></textarea>
          {:else}
            <input class="input" class:mono={f.name !== "composition"} type={f.type === "number" ? "number" : "text"} step="any" bind:value={record[f.name]} />
          {/if}
        </label>
      {/each}

      {#if type === "construct"}
        <div class="f">
          <span>Numbering and primer sites</span>
          <div class="row wrap" style="gap:6px">
            <button class="btn sm" disabled={!seq || !!busy} onclick={() => number()}>Number from the sequence</button>
            <span class="faint">or copy from</span>
            <input class="input sm mono" list="ent-constructs" bind:value={copyFrom} placeholder="construct…" style="width:12em" />
            <datalist id="ent-constructs">{#each constructs as c (c)}<option value={c}></option>{/each}</datalist>
            <button class="btn sm" disabled={!seq || !copyFrom.trim() || !!busy} onclick={() => number(copyFrom.trim())}>Copy</button>
          </div>
        </div>
        {#if note}<div class="faint">{note}</div>{/if}
        {#if stale}<div class="notice warn">The sequence changed since it was numbered. Number it again, or Save numbers it from the case.</div>{/if}
        {#if rows.length}
          <div class="row wrap" style="gap:6px">
            <span class="faint">{rows.length} bases · {counts["0"] ?? 0} 5' primer · {counts["1"] ?? 0} target · {counts["2"] ?? 0} 3' primer</span>
            <span class="grow"></span>
            <span class="faint">Label sites</span>
            <input class="input sm mono" style="width:4.5em" bind:value={label.from} placeholder="from" />
            <input class="input sm mono" style="width:4.5em" bind:value={label.to} placeholder="to" />
            <select class="input sm" bind:value={label.region}><option value="0">0 · 5' primer</option><option value="1">1 · target</option><option value="2">2 · 3' primer</option></select>
            <button class="btn sm" onclick={labelRange}>Set</button>
          </div>
          <div class="ntwrap">
            <table class="t nt">
              <thead><tr><th>site</th><th>base</th><th>base_region</th></tr></thead>
              <tbody>
                {#each rows as r, i (i)}
                  <tr class="r{r.base_region}">
                    {#each NT_FIELDS as k, j (k)}
                      <td><input class="mono" bind:value={r[k]} onpaste={(e) => paste(e, i, j)} aria-label="{k} of row {i + 1}" /></td>
                    {/each}
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
          <div class="faint" style="font-size:11px">Paste a block from a spreadsheet into any cell. base_region: 0 5' primer, 1 target, 2 3' primer/RT; a target (1) is required, and not every base may be 1.</div>
        {/if}
      {/if}
      {#if error}<div class="err">{error}</div>{/if}
    </div>
    <div class="row" style="justify-content:flex-end;gap:8px;margin-top:16px">
      <button class="btn ghost" onclick={onclose}>Cancel</button>
      <button class="btn primary" disabled={!!busy} onclick={save}>{busy === "save" ? "Saving…" : `Add ${type.replace("_", " ")}`}</button>
    </div>
    {/if}
  </div>
</div>

<style>
  .ent { max-height: 90vh; overflow: auto; }
  .ntwrap { max-height: 260px; overflow: auto; border: 1px solid var(--line); border-radius: 6px; }
  .nt td { padding: 0; }
  .nt input { width: 100%; border: 0; background: transparent; padding: 3px 8px; font-size: 12px; }
  .nt tr.r0 td, .nt tr.r2 td { background: var(--surface-2); }
  .nt th { position: sticky; top: 0; background: var(--surface); }
  .err { color: var(--fail); }
  .tabs7 { display: flex; gap: 4px; margin: 6px 0 12px; border-bottom: 1px solid var(--line); }
  .tabs7 button { background: none; border: 0; border-bottom: 2px solid transparent; padding: 6px 10px; cursor: pointer; color: var(--muted, inherit); font: inherit; }
  .tabs7 button.on { border-bottom-color: var(--accent, currentColor); color: inherit; font-weight: 600; }
  .known { max-height: 240px; overflow: auto; border: 1px solid var(--line); border-radius: 6px; margin-top: 8px; }
  .kc { display: flex; width: 100%; gap: 8px; align-items: center; flex-wrap: wrap; text-align: left; background: none; border: 0; border-bottom: 1px solid var(--line); padding: 6px 10px; cursor: pointer; font: inherit; color: inherit; }
  .kc:last-child { border-bottom: 0; }
  .kc:hover { background: var(--surface-2); }
  .kc.on { background: var(--surface-2); box-shadow: inset 3px 0 0 var(--accent, currentColor); }
  .grow { flex: 1; }
  .preview { margin-top: 10px; }
  .seq { word-break: break-all; font-size: 12px; padding: 6px 8px; background: var(--surface-2); border-radius: 6px; margin-bottom: 4px; }
</style>
