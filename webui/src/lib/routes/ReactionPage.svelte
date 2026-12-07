<script lang="ts">
  /** An NMR reaction fit: the trace and its fit, and where it sits among the others. */
  import type { NmrPayload, Result } from "../api/types";
  import { route, setQ } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { fullResult, versionsOf } from "../stores/experiment.svelte";
  import NmrRates from "../components/NmrRates.svelte";
  import ResultShell from "../components/ResultShell.svelte";
  import VerdictBar from "../components/VerdictBar.svelte";
  import NmrTraceChart from "../components/charts/NmrTraceChart.svelte";

  const node = $derived(ctx.scope!);
  const versions = $derived(versionsOf(node.id, "nmr_kinetic_fit"));
  const cur = $derived(versions.find((r) => route.q.r && r.id.endsWith(route.q.r)) ?? versions[0] ?? null);
  let full = $state<Result<NmrPayload> | null>(null);
  $effect(() => { const id = cur?.id; full = null; if (id) fullResult(id).then((r) => { if (cur?.id === id) full = r as Result<NmrPayload>; }); });
</script>

<ResultShell {node} {versions} {cur} subject={node.id}>
  {#if !cur}
    <div class="empty"><div class="big">∅</div>No reaction fit for {node.short} yet.<br /><br /><button class="btn primary" onclick={() => setQ({ run: "nmr_kinetic_fit", on: "nmr/" + node.key })}>Run reaction fit…</button></div>
  {:else}
    <VerdictBar {node} {cur} />
    {#if full}<NmrTraceChart p={full.payload} sub="{node.parent?.name ?? ''} · {node.name}" />{:else}<div class="loading">Loading…</div>{/if}
    <div style="margin-top:16px"><NmrRates type={node.x!.reaction_type} highlight={node.id} /></div>
  {/if}
</ResultShell>
