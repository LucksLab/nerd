<script lang="ts">
  /** Breadcrumb, mode badge, History, the CLI command; the step bar under it in Process. */
  import { pathOf, tabUrl } from "../nodes";
  import { STEPS_OF, STEP_LABEL } from "../queue";
  import { ctx } from "../stores/ctx.svelte";
  import { activeTasks, isOwner, proj } from "../stores/experiment.svelte";
  import { expName } from "../stores/session.svelte";
  import { setCollapsed, toast, ui } from "../stores/ui.svelte";
  import Icon from "./Icon.svelte";

  const PLACE: Record<string, string> = { home: "All experiments", settings: "Settings", lab: "Lab", setup: "Set up nerd" };
  const MODEDESC = { process: "drafts · nothing is final until you accept it", interpret: "accepted results · final" };
  const crumbs = $derived(ctx.scope ? pathOf(ctx.scope).filter((n) => n.level !== "series" || n === ctx.scope) : []);
  const crumbName = (n: (typeof crumbs)[number]) => (n.level === "reaction" ? n.name : n.level === "nmr" ? n.short : n.name);
  const proc = $derived(ctx.mode === "process");
  function copyCli() {
    navigator.clipboard?.writeText(ctx.cli).catch(() => {});
    toast({ icon: "›_", title: "Copied", body: ctx.cli });
  }
</script>

<div class="trow1">
  <div class="crumb">
    {#if ctx.experiment}
      <a href="#/p/{ctx.experiment}/{ctx.module}">{expName(ctx.experiment)}</a>
      {#each crumbs as n (n.id)}<span class="sep">›</span><a href={tabUrl(ctx.experiment, ctx.module, n)} class={n === ctx.scope ? "cur" : ""}>{crumbName(n)}</a>{/each}
      {#if ctx.module === "history"}<span class="sep">›</span><span class="cur">History</span>{/if}
      {#if ctx.module === "import"}<span class="sep">›</span><span class="cur">New samples</span>{/if}
      {#if ctx.loaded && !isOwner()} <span class="tag">collaborator</span>{/if}
    {:else}
      <span>{PLACE[ctx.module] ?? ""}</span>
    {/if}
  </div>
  {#if ctx.experiment && ctx.mode}
    <span class="mbadge {proc ? 'p' : 'i'}" title={MODEDESC[ctx.mode]}>{#if proc}<Icon name="wrench" size={13} /> Process{:else}<Icon name="brain" size={13} /> Interpret{/if}</span>
  {:else}<span></span>{/if}
  <div class="tright">
    {#if ctx.experiment && ctx.loaded}
      <a class="btn ghost sm {ctx.module === 'history' ? 'on' : ''}" href="#/p/{ctx.experiment}/history" title="Runs, drops, accepts and saves in this experiment"><Icon name="history" size={14} /> History</a>
    {/if}
    <button class="btn ghost sm mono" onclick={copyCli} title="Command line: {ctx.cli} (click to copy)">›_</button>
    {#if ui.rightCollapsed}
      {@const n = activeTasks().length}
      <button class="btn ghost sm" onclick={() => setCollapsed("right", false)} title="Open panel  ]">{#if n}<span class="mk run"></span>{n} running{:else}Tasks{/if} ⇤</button>
    {/if}
  </div>
</div>
{#if proc && ctx.loaded && ctx.module !== "import" && proj.tree}
  <div class="trow2 s7">
    <nav class="steps7">
      {#each STEPS_OF(proj.tree.kind) as k, i (k)}
        {#if i}<span class="chev">›</span>{/if}
        <a href={tabUrl(ctx.experiment, k, ctx.scope)} class="st7 {ctx.module === k ? 'on' : ''} {k === 'series' ? 'opt' : ''}" title={k === "series" ? "Optional: not every experiment has a series" : undefined}>{STEP_LABEL[k]}</a>
      {/each}
    </nav>
  </div>
{/if}
