<script lang="ts">
  /** A series fit: melt or Arrhenius; for a series with no fit, what it would use. */
  import type { MutCountPayload, Result, TempgradPayload, TimecoursePayload } from "../api/types";
  import { route, setQ } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { fullResult, proj, versionsOf } from "../stores/experiment.svelte";
  import { vlabel } from "../stores/session.svelte";
  import NmrRates from "../components/NmrRates.svelte";
  import ResultShell from "../components/ResultShell.svelte";
  import VerdictBar from "../components/VerdictBar.svelte";
  import EndpointChart from "../components/charts/EndpointChart.svelte";
  import TempgradCharts from "../components/charts/TempgradCharts.svelte";

  const node = $derived(ctx.scope!);
  const kind = $derived(node.s!.kind);
  const versions = $derived(versionsOf(node.id, "tempgrad"));
  const cur = $derived(versions.find((r) => route.q.r && r.id.endsWith(route.q.r)) ?? versions[0] ?? null);
  /** melt or Arrhenius (HttpApi lifts it from the first fit's settings) */
  const mode = $derived(String(cur?.settings.mode ?? "two_state_melt"));
  let full = $state<Result<TempgradPayload> | null>(null);
  let used = $state<{ label: string; payload: TimecoursePayload }[]>([]);
  $effect(() => {
    const c = cur, id = c?.id; full = null; used = [];
    if (!c || !id) return;
    fullResult(id).then((r) => { if (cur?.id === id) full = r as Result<TempgradPayload>; });
    Promise.all(c.uses.filter((u) => u.kind === "result").map((u) => fullResult(u.id).catch(() => null))).then((rs) => {
      if (cur?.id === id) used = rs.filter((r): r is Result => !!r && r.step === "timecourse").map((r) => ({ label: `${proj.ix?.byId.get(r.subject.id)?.name ?? ""} ${vlabel(r)}`, payload: r.payload as TimecoursePayload }));
    });
  });
  // endpoint series: the reactions' reactivity against temperature
  let counts = $state<Record<string, Result<MutCountPayload>>>({});
  const epReactions = $derived(kind === "endpoint" ? node.children.flatMap((g) => g.children) : []);
  $effect(() => { for (const c of epReactions) { const id = c.rx!.samples[0].latest_result; if (id && !counts[id]) fullResult(id).then((r) => (counts = { ...counts, [id]: r as Result<MutCountPayload> })); } });
  const epPts = $derived(epReactions.map((c) => { const m = counts[c.rx!.samples[0].latest_result ?? ""]; return m ? { T: c.rx!.temperature_c, f: m.payload.reactivity.modrate, site: m.payload.reactivity.site, name: c.name, t: c.rx!.reaction_time_s } : null; }).filter(Boolean) as { T: number; f: number[]; site: number[]; name: string; t: number }[]);
  const epSites = $derived.by(() => { const m = Object.values(counts)[0]; return m ? m.payload.reactivity.site.map((s, i) => ({ site: s, base: m.payload.reactivity.base[i] })) : []; });
</script>

<ResultShell {node} {versions} {cur} subject={node.id}>
  {#if kind === "endpoint"}
    <div class="notice" style="margin-bottom:12px">No series fit yet: there is no fit engine for endpoint groups. Its reactions' reactivity against temperature is below.</div>
    {#if epPts.length}<EndpointChart pts={epPts} sites={epSites} />{:else}<div class="loading">Loading…</div>{/if}
  {:else if !cur}
    {#if kind === "nmr"}
      <div class="notice" style="margin-bottom:12px">No series fit on this series yet. The reaction fits it would use:</div>
      <NmrRates ids={node.s!.member_ids} />
    {/if}
    <div class="empty" style="margin-top:12px"><div class="big">∅</div>No series fit for {node.name} yet.<br /><br /><button class="btn primary" onclick={() => setQ({ run: "tempgrad", on: "series/" + node.key })}>Run series fit…</button></div>
  {:else}
    <VerdictBar {node} {cur} />
    {#if !full}<div class="loading">Loading the fit…</div>
    {:else if kind === "nmr"}
      <!-- an NMR series has one Arrhenius fit through its reactions' rates, no sites -->
      <div class="mstrip" style="margin-bottom:12px">
        {#each full.payload.sites as s, i (i)}
          {@const a = s as any}
          <div class="m7"><span class="faint">E<sub>a</sub> · {a.target_label ?? a.fit_kind ?? ""}</span><b class="tabnum">{Number(a.activation_energy_kcal_per_mol).toFixed(1)} <span style="font-size:12px;font-weight:400">kcal/mol</span></b><span class="faint">{a.activation_energy_err_kcal_per_mol != null ? `± ${Number(a.activation_energy_err_kcal_per_mol).toFixed(1)} · ` : ""}ln A {Number(a.ln_prefactor).toFixed(2)}{a.r2 != null ? ` · R² ${Number(a.r2).toFixed(3)}` : ""}</span></div>
        {/each}
      </div>
      <NmrRates ids={node.s!.member_ids} />
    {:else}<TempgradCharts p={full.payload} mode={mode} label={vlabel(cur)} {used} />{/if}
  {/if}
</ResultShell>
