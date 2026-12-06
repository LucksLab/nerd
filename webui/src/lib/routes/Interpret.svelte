<script lang="ts">
  /**
   * Interpret: accepted results only. A gallery with compare ticks, a page per
   * series, group, reaction and NMR reaction, and Compare (?cmp=A,B).
   */
  import type { MutCountPayload, NmrPayload, Result, ResultSummary, TempgradPayload, TimecoursePayload } from "../api/types";
  import { sid6, STEPNAME } from "../format";
  import { PARAM, type Node } from "../nodes";
  import { hrefOf, route, setQ } from "../router.svelte";
  import { ctx, defaultTab } from "../stores/ctx.svelte";
  import { lab, loadLab } from "../stores/lab.svelte";
  import { fullResult, proj } from "../stores/project.svelte";
  import { vlabel } from "../stores/session.svelte";
  import { toggleIn, ui } from "../stores/ui.svelte";
  import NmrRates from "../components/NmrRates.svelte";
  import NmrTraceChart from "../components/charts/NmrTraceChart.svelte";
  import RatesChart from "../components/charts/RatesChart.svelte";
  import ReactivityChart from "../components/charts/ReactivityChart.svelte";
  import Spark from "../components/charts/Spark.svelte";
  import TempgradCharts from "../components/charts/TempgradCharts.svelte";
  import TimecourseChart from "../components/charts/TimecourseChart.svelte";
  import type { TcPoint } from "../components/charts/types";

  const p = $derived(ctx.project);
  const sc = $derived(ctx.scope);
  $effect(() => { void proj.rev; loadLab(); });

  const accepted = $derived<ResultSummary[]>((lab.accepted[p] ?? []).slice().sort((a, b) => b.created_at.localeCompare(a.created_at)));
  const savedOf = (n: Node): ResultSummary[] =>
    n.level === "reaction" ? accepted.filter((r) => r.step === "mut_count" && n.rx!.samples.some((s) => s.id === r.subject.id)) : accepted.filter((r) => r.subject.id === n.id && r.step !== "mut_count");
  const iUrl = (n: Node | null, extra: Record<string, string> = {}) => (n ? hrefOf(`/p/${p}/interpret`, { [PARAM[n.level]]: n.key, ...extra }) : `#/p/${p}/interpret`);
  const procUrl = (n: Node | null) => (n ? hrefOf(`/p/${p}/${n.level === "series" ? "series" : n.level === "group" ? "group" : n.level === "nmr" ? "reaction" : "count"}`, { [PARAM[n.level]]: n.key }) : `#/p/${p}/${defaultTab(p)}`);
  const nodeOfR = (r: ResultSummary) => proj.ix?.byId.get(r.subject.id) ?? proj.ix?.bySample.get(r.subject.id) ?? null;

  // full payloads, fetched on demand and kept
  let fulls = $state<Record<string, Result>>({});
  function need(id: string | undefined | null): Result | null {
    if (!id) return null;
    if (!fulls[id]) fullResult(id).then((r) => (fulls = { ...fulls, [id]: r })).catch(() => {});
    return fulls[id] ?? null;
  }
  const tc = (id: string) => need(id) as Result<TimecoursePayload> | null;

  const sparkOf = (r: ResultSummary): number[] => {
    const f = need(r.id);
    if (!f) return [];
    if (r.step === "tempgrad") return (f.payload as TempgradPayload).sites.map((d) => ("tm_c" in d ? d.tm_c : "activation_energy_kcal_per_mol" in d ? d.activation_energy_kcal_per_mol * 3 : 0) || 0);
    if (r.step === "timecourse") return (f.payload as TimecoursePayload).sites.map((d) => (d.log_kobs ?? -14) + 18);
    if (r.step === "nmr_kinetic_fit") return (f.payload as NmrPayload).trace?.fraction ?? [];
    return [];
  };

  // ---------------------------------------------------------------- gallery
  const seriesCards = $derived(proj.ix ? proj.ix.series.flatMap((n) => savedOf(n).map((r) => ({ n, r }))) : []);
  const groupCards = $derived(proj.ix ? proj.ix.groups.flatMap((n) => savedOf(n).slice(0, 1).map((r) => ({ n, r }))) : []);
  const nmrCards = $derived(proj.ix ? proj.ix.nmrs.flatMap((n) => savedOf(n).slice(0, 1).map((r) => ({ n, r }))) : []);
  const nCounted = $derived(proj.ix ? proj.ix.reactions.filter((n) => savedOf(n).length).length : 0);
  const ticked = $derived(ui.icmp.filter((id) => accepted.some((r) => r.id === id)));
  const cardLabel = (n: Node, r: ResultSummary) => (r.step === "tempgrad" ? (r.settings.mode === "arrhenius" ? "Arrhenius" : "Two-state melt") : n.level === "nmr" ? n.short : n.name);

  // ---------------------------------------------------------------- series
  const sRes = $derived(sc?.level === "series" ? savedOf(sc) : []);
  const sModes = $derived([...new Set(sRes.map((r) => String(r.settings.mode ?? "")))]);
  function usedOf(r: ResultSummary): { label: string; payload: TimecoursePayload }[] {
    return r.uses.filter((u) => u.kind === "result").map((u) => tc(u.id)).filter((x): x is Result<TimecoursePayload> => !!x && x.step === "timecourse")
      .map((x) => ({ label: `${proj.ix?.byId.get(x.subject.id)?.name ?? ""} ${vlabel(x)}`, payload: x.payload }));
  }

  // ---------------------------------------------------------------- group
  const gRes = $derived(sc?.level === "group" ? savedOf(sc) : []);
  const gCur = $derived(gRes[0] ?? null);
  const peers = $derived(sc?.level === "group" && sc.parent?.level === "series" ? sc.parent.children.filter((g) => g !== sc && savedOf(g).length) : []);
  const withNode = $derived(route.q.with ? peers.find((g) => g.key === route.q.with) ?? null : null);
  const withR = $derived(withNode ? savedOf(withNode)[0] : null);
  function pointsOf(n: Node, r: ResultSummary, site: number): TcPoint[] {
    return n.children.flatMap((c) => {
      const s = c.rx!.samples[0];
      const u = r.uses.find((x) => fulls[x.id]?.subject.id === s.id || x.id === s.latest_result);
      const m = need(u?.id ?? s.latest_result) as Result<MutCountPayload> | null;
      if (!m) return [];
      const k = m.payload.reactivity.site.indexOf(site);
      return k < 0 ? [] : [{ t: c.rx!.reaction_time_s, y: m.payload.reactivity.modrate[k], treated: c.rx!.treated, name: c.name, uses: `mut count ${vlabel(m)}`, out: !u }];
    });
  }

  // ---------------------------------------------------------------- compare
  const cmpRs = $derived((route.q.cmp ?? "").split(",").filter(Boolean).map((s) => accepted.find((r) => r.id.endsWith(s)) ?? proj.results.find((r) => r.id.endsWith(s))).filter((r): r is ResultSummary => !!r));
  const nameOf = (r: ResultSummary) => { const n = nodeOfR(r); return n ? (n.level === "nmr" ? n.short : n.name) : r.subject.id; };
  const settingRows = (a: ResultSummary, b: ResultSummary) =>
    [...new Set([...Object.keys(a.settings), ...Object.keys(b.settings)])].filter((k) => typeof a.settings[k] !== "object" || Array.isArray(a.settings[k]))
      .map((k) => [k, String(a.settings[k] ?? "–"), String(b.settings[k] ?? "–")] as const);
  function doneCompare() { ui.icmp = []; location.hash = `#/p/${p}/interpret`; }
  const siteOf = (f: Result<TimecoursePayload> | null) => +(route.q.site || f?.payload.sites[Math.min(28, (f?.payload.sites.length ?? 1) - 1)]?.site || 0);
</script>

{#snippet emptyFor(label: string, n: Node | null)}
  <div class="empty"><div class="big">◆</div>Nothing from {label} is accepted yet.<br /><span class="faint"><a href={procUrl(n)}>Process it</a> and accept a result.</span></div>
{/snippet}

{#snippet card(n: Node, r: ResultSummary, sub: string)}
  <div class="icard" class:on={ui.icmp.includes(r.id)}>
    <label class="faint"><input type="checkbox" checked={ui.icmp.includes(r.id)} onchange={() => (ui.icmp = toggleIn(ui.icmp, r.id))} /> compare</label>
    <a href={iUrl(n)}>
      <b>{cardLabel(n, r)}</b> <span class="faint">{vlabel(r)}</span>
      <div class="faint" style="font-size:11px">{sub}</div>
      <Spark vals={sparkOf(r)} w={180} h={28} />
    </a>
  </div>
{/snippet}

{#snippet tempgrad(r: ResultSummary)}
  {@const f = need(r.id) as Result<TempgradPayload> | null}
  {#if f}<TempgradCharts p={f.payload} mode={String(r.settings.mode ?? "two_state_melt")} label={vlabel(r)} used={usedOf(r)} />{:else}<div class="loading">Loading…</div>{/if}
{/snippet}

{#if !proj.ix}
  <div class="loading">Loading…</div>
{:else if route.q.cmp}
  <div class="row between" style="margin-bottom:12px">
    <div>
      <h1>Compare</h1>
      <div class="muted">{#each cmpRs as r, i (r.id)}<b>{"AB"[i] ?? i + 1}</b> {nameOf(r)} · {r.step === "tempgrad" ? `${r.settings.mode} · ` : ""}{vlabel(r)}&nbsp;&nbsp; {/each}</div>
    </div>
    <button class="btn ghost" onclick={doneCompare}>Done</button>
  </div>
  {#if cmpRs.length < 2}
    <div class="empty">Pick two accepted results to compare.</div>
  {:else}
    {@const a = cmpRs[0]}
    {@const b = cmpRs[1]}
    {#if a.step !== b.step}
      <div class="notice">A {STEPNAME[a.step].toLowerCase()} and a {STEPNAME[b.step].toLowerCase()} can't be compared directly. Pick two of the same level.</div>
    {:else}
      {@const fa = need(a.id)}
      {@const fb = need(b.id)}
      {#if !fa || !fb}
        <div class="loading">Loading…</div>
      {:else if a.step === "tempgrad" && a.settings.mode !== b.settings.mode}
        <div class="notice" style="margin-bottom:12px">Different fit modes: shown side by side.</div>
        <div class="i2"><div>{@render tempgrad(a)}</div><div>{@render tempgrad(b)}</div></div>
      {:else if a.step === "tempgrad"}
        <TempgradCharts p={fa.payload as TempgradPayload} mode={String(a.settings.mode)} label="A {vlabel(a)}" used={usedOf(a)} cmp={fb.payload as TempgradPayload} cmpLabel="B {vlabel(b)}" />
      {:else if a.step === "timecourse"}
        {@const na = nodeOfR(a)}
        <RatesChart p={fa.payload as TimecoursePayload} label="A {nameOf(a)}" cmp={fb.payload as TimecoursePayload} cmpLabel="B {nameOf(b)}" />
        {#if na}
          <div style="margin-top:16px"><TimecourseChart p={fa.payload as TimecoursePayload} points={pointsOf(na, a, siteOf(fa as Result<TimecoursePayload>))} label="A {nameOf(a)}" cmp={fb.payload as TimecoursePayload} cmpLabel="B {nameOf(b)}" /></div>
        {/if}
      {:else if a.step === "mut_count"}
        <ReactivityChart r={(fa.payload as MutCountPayload).reactivity} cmp={(fb.payload as MutCountPayload).reactivity} label="A {nameOf(a)}" cmpLabel="B {nameOf(b)}" />
      {:else}
        <div class="i2">
          {#each [a, b] as r, i (r.id)}
            {@const f = i ? fb : fa}
            <div><NmrTraceChart p={f.payload as NmrPayload} sub={nameOf(r)} /></div>
          {/each}
        </div>
      {/if}
      <h3 class="sh">Settings</h3>
      <div class="tablewrap" style="max-width:640px">
        <table class="t">
          <thead><tr><th></th><th>A</th><th>B</th></tr></thead>
          <tbody>
            {#each settingRows(a, b) as [k, va, vb] (k)}
              <tr><td class="muted">{k}</td><td class="mono">{va}</td><td class="mono" class:diff={va !== vb}>{vb}</td></tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
  {/if}

{:else if !sc}
  <h1>Interpret</h1>
  {#if !lab.loaded}
    <div class="loading">Loading…</div>
  {:else if !seriesCards.length && !groupCards.length && !nmrCards.length && !nCounted}
    <div class="muted" style="margin-bottom:16px">Accepted results in {p}</div>
    {@render emptyFor(p, null)}
  {:else}
    <div class="muted" style="margin-bottom:6px">Accepted results in {p}. They're final: to change one, process it again and accept the new version.</div>
    <div class="faint" style="margin-bottom:16px;font-size:12px">Tick any two to compare them: two groups, two people's fits, or two fit modes of one series.</div>
    {#if ticked.length >= 2}
      <div class="notice" style="margin-bottom:12px">
        {ticked.length} ticked. <a class="btn sm primary" href={hrefOf(`/p/${p}/interpret`, { cmp: ticked.slice(0, 2).map(sid6).join(",") })}>Compare {ticked.length > 2 ? "the first two" : "them"} →</a>
        <button class="btn ghost sm" onclick={() => (ui.icmp = [])}>Clear</button>
      </div>
    {/if}
    {#if seriesCards.length}
      <h3 class="sh">Series fits</h3>
      <div class="igrid">{#each seriesCards as { n, r } (r.id)}{@render card(n, r, `${n.name} · temperature series`)}{/each}</div>
    {/if}
    {#if groupCards.length}
      <h3 class="sh">Group fits</h3>
      <div class="igrid">{#each groupCards as { n, r } (r.id)}{@render card(n, r, n.sub)}{/each}</div>
    {/if}
    {#if nmrCards.length}
      <h3 class="sh">Reaction fits</h3>
      <div class="igrid">{#each nmrCards as { n, r } (r.id)}{@render card(n, r, n.sub)}{/each}</div>
    {/if}
    {#if nCounted}
      <h3 class="sh">Mut. counts</h3>
      <div class="faint">{nCounted} reactions have an accepted mut count (accepted with the fits that use them). Open a reaction in the sidebar to see its profile.</div>
    {/if}
  {/if}

{:else if sc.level === "series"}
  {#if !sRes.length}{@render emptyFor(sc.name, sc)}{:else}
    <h1>{sc.name}</h1>
    <div class="muted" style="margin-bottom:12px">Temperature series · {sRes.length} accepted fit{sRes.length > 1 ? "s" : ""}</div>
    {#if sModes.length > 1}
      <div class="notice" style="margin-bottom:12px">Two fit modes are accepted for this series. They have different parameters, so they're shown side by side, not overlaid.</div>
      <div class="i2">
        {#each sRes as r (r.id)}
          <div><div class="row" style="gap:8px;margin-bottom:6px"><b>{r.settings.mode}</b><span class="faint">{vlabel(r)}</span></div>{@render tempgrad(r)}</div>
        {/each}
      </div>
    {:else}
      {@render tempgrad(sRes[0])}
    {/if}
    {@const kids = sc.children.filter((g) => savedOf(g).length)}
    {#if kids.length}
      <h3 class="sh">Its groups</h3>
      <div class="igrid">
        {#each kids as g (g.id)}
          <a class="icard" href={iUrl(g)}><b class="mono">{g.name}</b> <span class="faint">{g.sub}</span><Spark vals={sparkOf(savedOf(g)[0])} w={180} h={24} /></a>
        {/each}
      </div>
    {/if}
  {/if}

{:else if sc.level === "group"}
  {#if !gCur}{@render emptyFor(sc.name, sc)}{:else}
    {@const f = tc(gCur.id)}
    {@const wf = withR ? tc(withR.id) : null}
    <h1>{sc.name} <span class="faint" style="font-weight:400">{sc.sub}</span></h1>
    <div class="muted" style="margin-bottom:10px">Group fit · kinetic time course · {vlabel(gCur)} · accepted</div>
    {#if peers.length}
      <div class="row wrap" style="gap:6px;margin-bottom:12px">
        <span class="faint">Compare with</span>
        {#each peers as g (g.id)}
          <button class="fchip" class:on={withNode === g} onclick={() => setQ({ with: withNode === g ? null : g.key })}>{g.name} <span class="faint">{g.sub}</span></button>
        {/each}
      </div>
    {/if}
    {#if f}
      <RatesChart p={f.payload} label={sc.name} cmp={wf?.payload ?? null} cmpLabel={withNode?.name ?? ""} />
      <div style="margin-top:16px"><TimecourseChart p={f.payload} points={pointsOf(sc, gCur, siteOf(f))} label={sc.name} cmp={wf?.payload ?? null} cmpLabel={withNode?.name ?? ""} /></div>
    {:else}<div class="loading">Loading…</div>{/if}
  {/if}

{:else if sc.level === "reaction"}
  {@const r = savedOf(sc)[0]}
  {#if !r}{@render emptyFor(sc.name, sc)}{:else}
    {@const f = need(r.id) as Result<MutCountPayload> | null}
    <h1 class="mono">{sc.name}</h1>
    <div class="muted" style="margin-bottom:12px">Mut. count · {vlabel(r)} · accepted with the {sc.parent?.name ?? ""} group fit</div>
    {#if f}<ReactivityChart r={f.payload.reactivity} label={vlabel(r)} />{:else}<div class="loading">Loading…</div>{/if}
  {/if}

{:else}
  {@const r = savedOf(sc)[0]}
  {#if !r}{@render emptyFor(sc.short, sc)}{:else}
    {@const f = need(r.id) as Result<NmrPayload> | null}
    <h1>{sc.short}</h1>
    <div class="muted" style="margin-bottom:12px">Reaction fit · {vlabel(r)} · accepted</div>
    {#if f}<NmrTraceChart p={f.payload} sub="{sc.parent?.name ?? ''} · {sc.name}" />{:else}<div class="loading">Loading…</div>{/if}
    <div style="margin-top:16px"><NmrRates type={sc.x!.reaction_type} highlight={sc.id} /></div>
  {/if}
{/if}
