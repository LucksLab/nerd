<script lang="ts">
  /** Loads the NMR reaction fits and draws k against T. */
  import type { NmrPayload, Result } from "../api/types";
  import { fullResult, proj } from "../stores/experiment.svelte";
  import { vlabel } from "../stores/session.svelte";
  import NmrRatesChart from "./charts/NmrRatesChart.svelte";

  let { type = null, highlight = "", ids = null }: { type?: "deg" | "add" | null; highlight?: string; ids?: string[] | null } = $props();
  let got = $state<Record<string, Result<NmrPayload>>>({});
  const nodes = $derived(proj.ix!.nmrs.filter((n) => (!type || n.x!.reaction_type === type) && (!ids || ids.includes(n.id))));
  $effect(() => { for (const n of nodes) if (n.latest && !got[n.latest]) fullResult(n.latest).then((r) => (got = { ...got, [r.id]: r as Result<NmrPayload> })); });
  const rows = $derived(nodes.filter((n) => n.latest && got[n.latest]).map((n) => { const r = got[n.latest!]; return { id: n.id, type: n.x!.reaction_type, T: n.x!.temperature_c, rep: n.x!.replicate, substrate: n.x!.substrate ?? "–", k: r.payload.k_per_s, err: r.payload.k_err_per_s, label: vlabel(r) }; }));
</script>

{#if rows.length}<NmrRatesChart {rows} {highlight} />{:else if nodes.some((n) => n.latest)}<div class="loading">Loading the reaction fits…</div>{:else}<div class="faint">None of these reactions has a reaction fit yet.</div>{/if}
