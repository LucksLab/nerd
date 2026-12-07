<script lang="ts">
  /** Experiments on this computer: one card per experiment folder. */
  import { ago } from "../format";
  import { defaultTab } from "../stores/ctx.svelte";
  import { meId, nowMs, session } from "../stores/session.svelte";
  import { toast, ui } from "../stores/ui.svelte";
  import Mark from "../components/Mark.svelte";
  import Person from "../components/Person.svelte";

  const ps = $derived(session.experiments);
  function openFolder() {
    navigator.clipboard?.writeText("nerd experiment open PATH").catch(() => {});
    toast({ icon: "›_", title: "Open a folder from a terminal", body: "Copied: nerd experiment open PATH. The browser can't pick folders on this computer." });
  }
</script>

<div class="row between" style="margin-bottom:20px">
  <div><h1>Experiments</h1><div class="muted">An experiment is a folder. Open one to work in it.</div></div>
  <div class="row"><button class="btn" onclick={openFolder}>Open folder…</button><button class="btn primary" onclick={() => (ui.newexp = true)}>New experiment</button></div>
</div>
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
