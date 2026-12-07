<script lang="ts">
  /** Experiments on this computer: one card per experiment folder. */
  import { ago } from "../format";
  import { defaultTab } from "../stores/ctx.svelte";
  import { api, meId, nowMs, refreshExperiments, session } from "../stores/session.svelte";
  import { ui } from "../stores/ui.svelte";
  import type { Folder } from "../api/types";
  import { droppedFolders } from "../folders";
  import { go } from "../router.svelte";
  import Mark from "../components/Mark.svelte";
  import Person from "../components/Person.svelte";

  const ps = $derived(session.experiments);
  let busy = $state(false), over = $state(false), error = $state(""), matches = $state<Folder[]>([]);

  /** Open an experiment folder (nerd experiment open) and go to it. */
  async function open(path: string) {
    busy = true; error = ""; matches = [];
    try {
      const x = await api().openFolder(path);
      await refreshExperiments();
      if (x.id) go(`#/p/${x.id}/${defaultTab(x.id)}`);
    } catch (e) { error = (e as Error).message; }
    finally { busy = false; }
  }
  async function openFolder() {
    error = "";
    try { const f = await api().chooseFolder(); if (f) await pick(f); }
    catch (e) { error = (e as Error).message; }
  }
  async function pick(f: Folder) {
    if (!f.experiment) { matches = []; error = `${f.path} isn't an experiment (it has no .nerd/experiment.toml). Use New experiment to make one.`; return; }
    await open(f.path);
  }
  async function drop(e: DragEvent) {
    over = false; error = ""; matches = [];
    try {
      const r = await droppedFolders(e);
      const exps = r.folders.filter((f) => f.experiment);
      if (exps.length === 1) await open(exps[0].path);
      else if (exps.length > 1) matches = exps;
      else if (r.folders.length) await pick(r.folders[0]);
      else error = r.error;
    } catch (err) { error = (err as Error).message; }
  }
</script>

<svelte:window ondragover={(e) => { if (!ui.newexp) { e.preventDefault(); over = true; } }} ondragleave={(e) => { if (!e.relatedTarget) over = false; }} ondrop={(e) => { if (!ui.newexp) drop(e); }} />
<div class="row between" style="margin-bottom:20px">
  <div><h1>Experiments</h1><div class="muted">An experiment is a folder. Open one to work in it, or drag its folder here from Finder.</div></div>
  <div class="row"><button class="btn" onclick={openFolder} disabled={busy}>{busy ? "Opening…" : "Open folder…"}</button><button class="btn primary" onclick={() => (ui.newexp = true)}>New experiment</button></div>
</div>
{#if over}<div class="notice" style="margin-bottom:12px;border:2px dashed var(--accent)">Drop the experiment's folder to open it.</div>{/if}
{#if error}<div class="notice warn" style="margin-bottom:12px">{error}</div>{/if}
{#if matches.length}
  <div class="notice" style="margin-bottom:12px"><div class="muted">Several experiments have that folder name. Which one?</div>
    {#each matches as m (m.path)}<button class="btn ghost sm mono" onclick={() => open(m.path)}>{m.path}</button>{/each}
  </div>
{/if}
<div style="display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:24px">
  <div class="col">
    {#each ps as p (p.id)}
      <a class="pcard" href="#/p/{p.id}/{defaultTab(p.id)}">
        <div>
          <div class="row"><b style="font-size:15px">{p.name}</b><span class="tag">{p.owner === meId() ? "owner" : "collaborator"}</span>{#if p.kind === "nmr"}<span class="tag">NMR</span>{/if}</div>
          <div>{p.title}</div>
          <div class="faint mono" style="font-size:11px">{p.path}</div>
        </div>
        <div style="text-align:right" class="col"><Person id={p.owner} /><span class="faint">{ago(p.last_activity, nowMs())}</span></div>
        <div class="row muted" style="grid-column:1/-1;gap:16px">
          {#if p.counts.samples}<span>{p.counts.samples} samples</span>{/if}
          {#if p.counts.reaction_groups}<span>{p.counts.reaction_groups} reaction groups</span>{/if}
          {#if p.counts.nmr_reactions}<span>{p.counts.nmr_reactions} NMR reactions</span>{/if}
          <span>{p.counts.results} results</span>
          <span class="grow"></span>
          {#if p.running_tasks}<span class="row" style="gap:4px"><Mark s="running" /> {p.running_tasks} task{p.running_tasks > 1 ? "s" : ""} running</span>{/if}
          {#if !p.loaded}<span class="tag">not readable here</span>{/if}
        </div>
      </a>
    {:else}
      <div class="empty" style="padding:20px"><div class="big">📁</div>No experiments on this computer yet.<br /><span class="faint">Open a experiment folder someone shared, or start a new one.</span></div>
    {/each}
  </div>
  <div class="col">
    <div class="card">
      <h3>Lab</h3>
      {#if session.me?.lab}
        <div class="muted">{session.me.lab.name} · <span class="mono">{session.me.lab.path}</span></div>
        <div class="row" style="margin-top:10px"><a class="btn" href="#/lab?tab=accepted">Accepted results</a><a class="btn" href="#/lab?tab=registry">Registry</a></div>
      {:else}
        <div class="muted">You haven't joined a lab. <a href="#/setup?s=2">Join one</a></div>
      {/if}
    </div>
    <div class="card"><h3>Before first run</h3><a href="#/setup">See the first-run screens</a></div>
  </div>
</div>
