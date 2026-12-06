<script lang="ts">
  /** A project whose folder this computer can't read (or, in the mock, has no example data). */
  import { ctx } from "../stores/ctx.svelte";
  import { openProject, proj } from "../stores/project.svelte";
  import { netid, session } from "../stores/session.svelte";

  const p = $derived(session.projects.find((x) => x.id === ctx.project) ?? proj.header);
  const sample = $derived(session.projects.find((x) => x.loaded));
</script>

<h1>{ctx.project}</h1>
<div class="muted">{p?.title ?? ""}</div><br />
{#if p}<div class="notice lock">Only {netid(p.owner)} can change inputs in this experiment. You can run steps and review results.</div><br />{/if}
<div class="empty">
  <div class="big">∅</div>
  <div class="notice fail" style="display:inline-flex;gap:8px;align-items:center">
    Can't read <span class="mono">{p?.path ?? ctx.project}/.nerd/inputs.sqlite</span>: the folder isn't readable here, or Dropbox hasn't finished syncing it.
    <button class="btn sm" onclick={() => openProject(ctx.project)}>Retry</button>
  </div>
  {#if sample}<br /><br /><span class="faint">The mock has example data for <a href="#/p/{sample.id}/">{sample.id}</a>.</span>{/if}
</div>
