<script lang="ts">
  /** The lab registry: constructs, buffers, sequencing runs, additives, probes and people; add an entry (nerd lab add). */
  import { untrack } from "svelte";
  import type { Registry } from "../api/types";
  import { api, session } from "../stores/session.svelte";
  import { toast } from "../stores/ui.svelte";
  import Person from "./Person.svelte";

  const KINDS = ["constructs", "buffers", "seqruns", "additives", "probes", "people"] as const;
  let { kind = "constructs", onkind }: { kind?: string; onkind: (k: string) => void } = $props();
  const KIND_LABEL: Record<string, string> = { seqruns: "sequencing runs" };
  let reg = $state<Registry | null>(null);
  $effect(() => { untrack(() => { api().registry().then((r) => (reg = r)).catch(() => {}); }); });

  /** Add a registry entry (nerd lab add KIND): the form's fields, by kind. */
  const FIELDS: Record<string, [string, string, string][]> = {
    constructs: [["name", "Name", "fourU_wt"], ["disp_name", "Display name", "4U wt"], ["sequence", "Sequence", "lowercase primers, UPPERCASE target"]],
    buffers: [["name", "Name", "pH6.5_A"], ["ph", "pH", "6.5"], ["components", "Components", "MgCl2=10mM, NaCl=50mM"]],
    additives: [["name", "Name", "Mg2+"], ["kind", "Kind", "ligand, metal or other"]],
    probes: [["name", "Name", "DMS"]],
    seqruns: [["run_name", "Run name", "260904_VH01990"], ["date", "Date (YYMMDD)", "260904"], ["sequencer", "Sequencer", "NextSeq"], ["run_manager", "Run manager", "EKC"]],
  };
  const firstField = $derived(FIELDS[kind]?.[0]?.[0] ?? "name");
  let adding = $state(false), busy = $state(false), addErr = $state("");
  let form = $state<Record<string, string>>({});
  $effect(() => { void kind; adding = false; });
  function startAdd() { adding = true; addErr = ""; form = kind === "additives" ? { kind: "ligand" } : {}; }
  async function add() {
    busy = true; addErr = "";
    try {
      const fields: Record<string, string | number> = {};
      for (const [k] of FIELDS[kind]) if (form[k]?.trim()) fields[k] = k === "ph" ? Number(form[k]) : form[k].trim();
      const r = await api().addRegistryEntry(kind.slice(0, -1) as "construct", fields);
      reg = await api().registry();
      adding = false;
      toast({ icon: "✓", title: r.status === "unchanged" ? "Already in the registry" : `Added ${fields[firstField]}`, body: r.id });
    } catch (e) { addErr = (e as Error).message; }
    finally { busy = false; }
  }
</script>

  <div class="row" style="margin-bottom:12px">
    <div class="seg">{#each KINDS as k (k)}<button class:on={k === kind} onclick={() => onkind(k)}>{KIND_LABEL[k] ?? k}</button>{/each}</div>
    <span class="grow"></span>{#if kind !== "people" && session.me?.lab}<button class="btn" onclick={startAdd}>Add {(KIND_LABEL[kind] ?? kind).slice(0, -1)}…</button>{:else if kind === "people"}<span class="faint">People join with nerd's setup.</span>{/if}
  </div>
  {#if adding && kind !== "people"}
    <div class="card" style="margin-bottom:12px">
      <div class="col" style="gap:8px">
        {#each FIELDS[kind] as [k, label, ph] (k)}
          {#if k === "kind"}
            <label class="f"><span>{label}</span><select class="input" bind:value={form[k]}><option>ligand</option><option>metal</option><option>other</option></select></label>
          {:else}
            <label class="f"><span>{label}</span><input class="input {k === 'sequence' ? 'mono' : ''}" bind:value={form[k]} placeholder={ph} /></label>
          {/if}
        {/each}
        {#if addErr}<div class="notice warn">{addErr}</div>{/if}
        <div class="row" style="justify-content:flex-end;gap:8px"><button class="btn ghost" onclick={() => (adding = false)}>Cancel</button><button class="btn primary" onclick={add} disabled={busy || !form[firstField]?.trim()}>{busy ? "Adding…" : "Add to the lab registry"}</button></div>
      </div>
    </div>
  {/if}
  {#if !reg}<div class="loading">Loading…</div>{:else}
    <div class="tablewrap">
      <table class="t">
        {#if kind === "constructs"}
          <thead><tr><th>name</th><th>family</th><th>version</th><th>length</th><th>sequence</th></tr></thead>
          <tbody>{#each reg.constructs as c (c.id)}<tr><td><b>{c.disp_name}</b></td><td>{c.family}</td><td>v{c.version}</td><td>{c.length_nt} nt</td><td><span class="mono" style="font-size:11px">{c.sequence.slice(0, 48)}…</span></td></tr>{/each}</tbody>
        {:else if kind === "buffers"}
          <thead><tr><th>name</th><th>pH</th><th>composition</th><th>added by</th></tr></thead>
          <tbody>{#each reg.buffers as b (b.id)}<tr><td><b>{b.disp_name}</b> <span class="faint">{b.name}</span></td><td>{b.pH}</td><td>{b.composition_text}</td><td><Person id={b.added_by} /></td></tr>{/each}</tbody>
        {:else if kind === "additives"}
          <thead><tr><th>name</th><th>kind</th><th>unit</th><th>added by</th></tr></thead>
          <tbody>{#each reg.additives as a (a.id)}<tr><td><b>{a.name}</b></td><td>{a.kind}</td><td>{a.default_unit}</td><td><Person id={a.added_by} /></td></tr>{/each}</tbody>
        {:else if kind === "seqruns"}
          <thead><tr><th>run name</th><th>date</th><th>sequencer</th><th>run manager</th><th>added by</th></tr></thead>
          <tbody>{#each reg.sequencing_runs ?? [] as s (s.id)}<tr><td><b class="mono">{s.name}</b></td><td>{s.date}</td><td>{s.sequencer}</td><td>{s.run_manager}</td><td>{#if s.added_by}<Person id={s.added_by} />{/if}</td></tr>{/each}</tbody>
        {:else if kind === "probes"}
          <thead><tr><th>name</th><th>solvent</th></tr></thead>
          <tbody>{#each reg.probes as p (p.id)}<tr><td><b>{p.disp_name}</b></td><td>{p.solvent}</td></tr>{/each}</tbody>
        {:else}
          <thead><tr><th>netid</th><th>name</th></tr></thead>
          <tbody>{#each reg.people as p (p.id)}<tr><td><Person id={p.id} /></td><td>{p.name}</td></tr>{/each}</tbody>
        {/if}
      </table>
    </div>
  {/if}
