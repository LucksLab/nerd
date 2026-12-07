<script lang="ts">
  /** Shared pieces of the run tables: filter chips and the scope note. */
  import { route, setQ } from "../router.svelte";
  let { counts, hint = "" }: { counts: { notrun: number; attention: number }; hint?: string } = $props();
  const f = $derived(route.q.f || "all");
</script>

<div class="row" style="margin-bottom:10px">
  <button class="fchip {f === 'all' ? 'on' : ''}" onclick={() => setQ({ f: "" })}>All</button>
  <button class="fchip {f === 'notrun' ? 'on' : ''}" onclick={() => setQ({ f: "notrun" })}>Not run <b>{counts.notrun}</b></button>
  <button class="fchip {f === 'attention' ? 'on' : ''}" onclick={() => setQ({ f: "attention" })}>Needs attention <b>{counts.attention}</b></button>
  <span class="grow"></span><span class="faint" style="font-size:12px">{hint}</span>
</div>
