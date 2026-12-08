<script lang="ts">
  /**
   * The run tables' pills: what is shown (the whole experiment, or the group, reaction or series picked in the
   * sidebar, with ✕ back to the whole experiment), then Not run and Needs attention within it.
   */
  import type { Node } from "../nodes";
  import { go, hrefOf, route, setQ } from "../router.svelte";
  let { counts = null, hint = "", scope = null, experiment = "", tab = "" }: {
    counts?: { notrun: number; attention: number } | null; hint?: string; scope?: Node | null; experiment?: string; tab?: string;
  } = $props();
  const f = $derived(route.q.f || "all");
  const label = $derived(scope ? (scope.level === "reaction" ? `${scope.parent?.name ?? ""} · ${scope.short}` : scope.level === "nmr" ? scope.short : scope.name) : "");
  function whole(e: MouseEvent) { e.stopPropagation(); go(hrefOf(`/p/${experiment}/${tab}`, route.q.f ? { f: route.q.f } : {})); }
</script>

<div class="row" style="margin-bottom:10px;gap:6px">
  {#if scope}
    <span class="fchip scopechip {f === 'all' ? 'on' : ''}" title="Only {label}; ✕ shows the whole experiment">
      <button class="sc-l" onclick={() => setQ({ f: "" })}>{label}</button><button class="sc-x" onclick={whole} aria-label="Show the whole experiment" title="Show the whole experiment">✕</button>
    </span>
  {:else}
    <button class="fchip {f === 'all' ? 'on' : ''}" onclick={() => setQ({ f: "" })}>All</button>
  {/if}
  {#if counts}
    <button class="fchip {f === 'notrun' ? 'on' : ''}" onclick={() => setQ({ f: "notrun" })}>Not run <b>{counts.notrun}</b></button>
    <button class="fchip {f === 'attention' ? 'on' : ''}" onclick={() => setQ({ f: "attention" })}>Needs attention <b>{counts.attention}</b></button>
  {/if}
  <span class="grow"></span><span class="faint" style="font-size:12px">{hint}</span>
</div>
