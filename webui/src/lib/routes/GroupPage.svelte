<script lang="ts">
  /** A group fit: verdict bar, k_deg section, residual grid, rates and one site's time course. */
  import type { KdegContext, MutCountPayload, Residuals, Result, TimecoursePayload } from "../api/types";
  import { ago } from "../format";
  import { route, setQ } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { fullResult, proj, stagedFor, summaryOf, versionsOf } from "../stores/experiment.svelte";
  import { api, netid, nowMs, vlabel } from "../stores/session.svelte";
  import KdegSection from "../components/KdegSection.svelte";
  import Mark from "../components/Mark.svelte";
  import ResidualGrid from "../components/ResidualGrid.svelte";
  import ResultShell from "../components/ResultShell.svelte";
  import VerdictBar from "../components/VerdictBar.svelte";
  import EndpointChart from "../components/charts/EndpointChart.svelte";
  import RatesChart from "../components/charts/RatesChart.svelte";
  import TimecourseChart from "../components/charts/TimecourseChart.svelte";
  import type { TcPoint } from "../components/charts/types";

  const node = $derived(ctx.scope!);
  const ep = $derived(node.g!.varies !== "time");
  const versions = $derived(versionsOf(node.id, "timecourse"));
  const cur = $derived(versions.find((r) => route.q.r && r.id.endsWith(route.q.r)) ?? versions[0] ?? null);
  const staged = $derived(stagedFor(node.id));
  let loadError = $state("");
  let full = $state<Result<TimecoursePayload> | null>(null), res = $state<Residuals | null>(null), kctx = $state<KdegContext | null>(null);
  $effect(() => {
    const id = cur?.id; full = null; res = null; kctx = null;
    if (!id) return;
    loadError = "";
    fullResult(id).then((r) => { if (cur?.id === id) full = r as Result<TimecoursePayload>; }).catch((e) => { if (cur?.id === id) loadError = (e as Error).message; });
    api().residuals(id).then((r) => { if (cur?.id === id) res = r; }).catch(() => {});
    api().kdegContext(id).then((k) => { if (cur?.id === id) kctx = k; }).catch(() => {});
  });
  // the mut counts this version uses (and the latest of any left out), for the time-course points
  let counts = $state<Record<string, Result<MutCountPayload>>>({});
  $effect(() => {
    const ids = node.children.map((c) => { const s = c.rx!.samples[0]; const used = cur?.uses.find((u) => summaryOf(u.id)?.subject.id === s.id); return used?.id ?? s.latest_result; }).filter(Boolean) as string[];
    for (const id of ids) if (!counts[id]) fullResult(id).then((r) => (counts = { ...counts, [id]: r as Result<MutCountPayload> }));
  });
  const points = $derived.by((): TcPoint[] => {
    if (!cur) return [];
    const site = +(route.q.site || full?.payload.sites[Math.min(28, (full?.payload.sites.length ?? 1) - 1)]?.site || 0);
    return node.children.flatMap((c) => {
      const s = c.rx!.samples[0];
      const used = cur!.uses.find((u) => summaryOf(u.id)?.subject.id === s.id);
      const m = counts[used?.id ?? s.latest_result ?? ""];
      if (!m) return [];
      const k = m.payload.reactivity.site.indexOf(site);
      return k < 0 ? [] : [{ t: c.rx!.reaction_time_s, y: m.payload.reactivity.modrate[k], treated: c.rx!.treated, name: c.name, uses: `mut count ${vlabel(m)}`, out: !used }];
    });
  });
  const epPts = $derived(ep ? node.children.map((c) => { const m = counts[c.rx!.samples[0].latest_result ?? ""]; return m ? { T: c.rx!.temperature_c, f: m.payload.reactivity.modrate, site: m.payload.reactivity.site, name: c.name, t: c.rx!.reaction_time_s } : null; }).filter(Boolean) as { T: number; f: number[]; site: number[]; name: string; t: number }[] : []);
  const epSites = $derived.by(() => { const m = Object.values(counts)[0]; return m ? m.payload.reactivity.site.map((s, i) => ({ site: s, base: m.payload.reactivity.base[i] })) : []; });
  const fail = $derived(node.g!.last_failure);
</script>

<ResultShell {node} {versions} {cur} subject={node.id}>
  {#if ep}
    <div class="notice" style="margin-bottom:12px">No fit engine for endpoint groups yet, so there is no group fit to review. Its reactions' reactivity against temperature is below.</div>
    {#if epPts.length}<EndpointChart pts={epPts} sites={epSites} />{:else}<div class="loading">Loading…</div>{/if}
  {:else if !cur}
    <div class="empty">
      <div class="big">∅</div>No group fit for {node.name} yet.<br /><br />
      <button class="btn primary" onclick={() => setQ({ run: "timecourse", on: "group/" + node.key })}>Run group fit…</button>
    </div>
    {#if fail}<div class="notice fail" style="margin-top:12px">{netid(fail.owner)}'s attempt {ago(fail.at, nowMs())} failed: {fail.message}</div>{/if}
  {:else}
    {#if fail && fail.at > cur.created_at}<div class="notice fail" style="margin-bottom:12px"><Mark s="failed" /> {netid(fail.owner)}'s newer attempt {ago(fail.at, nowMs())} failed: {fail.message}</div>{/if}
    <VerdictBar {node} {cur} {staged} {res} payload={full?.payload} />
    {#if full}
      <svelte:boundary failed={chartFailed}>
      {#if full.payload.kdeg}
        <KdegSection k={full.payload.kdeg} {kctx} groupId={node.id} groupLabel={node.name} temperature={full.payload.temperature_c} p={full.payload} settings={cur.settings} />
      {:else}
        <div class="notice" style="margin-bottom:16px">No global k<sub>deg</sub> in this fit: its best round ({full.payload.best_round}) fits each site on its own. Re-fit with a global round to check k<sub>deg</sub> against the NMR reference.</div>
      {/if}
      </svelte:boundary>
      <svelte:boundary failed={chartFailed}>{#if res}<ResidualGrid {res} groupId={node.id} version={vlabel(cur)} {staged} readonly={!cur.is_latest} />{/if}</svelte:boundary>
      <svelte:boundary failed={chartFailed}><div style="margin-top:16px"><RatesChart p={full.payload} label={vlabel(cur)} /></div></svelte:boundary>
      <svelte:boundary failed={chartFailed}><div style="margin-top:16px"><TimecourseChart p={full.payload} {points} label={vlabel(cur)} /></div></svelte:boundary>
    {:else if loadError}<div class="notice fail">Couldn't load this fit: {loadError}</div>
    {:else}<div class="loading">Loading the fit…</div>{/if}
  {/if}
</ResultShell>

{#snippet chartFailed(error: unknown)}
  <div class="notice warn" style="margin:12px 0">This part of the page could not be drawn: {(error as Error)?.message ?? error}. The fit itself is unaffected; the rest of the page is below.</div>
{/snippet}
