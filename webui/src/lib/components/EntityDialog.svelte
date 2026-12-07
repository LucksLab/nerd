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
   */
  import type { Draft, EntityFields, EntityType, NtRow, RegistryStatus } from "../api/types";
  import { api } from "../stores/session.svelte";

  let { experiment, type, value = "", fields, constructs = [], onclose, onsaved }: {
    experiment: string;
    type: EntityType;
    /** the name the samples use, filled in for a value the sheet names */
    value?: string;
    fields: EntityFields;
    /** constructs whose numbering can be copied */
    constructs?: string[];
    onclose: () => void;
    onsaved: (d: Draft, registry: RegistryStatus) => void;
  } = $props();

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
    <h2 style="margin:0 0 4px">{TITLE[type]}</h2>
    <div class="muted" style="margin-bottom:12px">
      Created together with the samples when you import them{type === "sequencing_run" ? ", in this experiment" : ", in this experiment and in the lab registry"}. Samples name it by its <span class="mono">{lookup}</span>.
      {#if type !== "sequencing_run"}nerd checks it against the lab registry first: {type === "construct" ? "a sequence already registered" : "a name already registered"} with other content is refused.{/if}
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
</style>
