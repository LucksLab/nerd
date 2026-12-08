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
  import { fullResult, proj } from "../stores/experiment.svelte";
  import { expName, vlabel } from "../stores/session.svelte";
  import { toggleIn, ui } from "../stores/ui.svelte";
  import NmrRates from "../components/NmrRates.svelte";
  import NmrTraceChart from "../components/charts/NmrTraceChart.svelte";
  import RatesChart from "../components/charts/RatesChart.svelte";
  import ReactivityChart from "../components/charts/ReactivityChart.svelte";
  import Spark from "../components/charts/Spark.svelte";
  import TempgradCharts from "../components/charts/TempgradCharts.svelte";
  import TcSites from "../components/charts/TcSites.svelte";
  import { letter, seriesColor } from "../components/charts/series";
  import type { TcFit, TcPoint } from "../components/charts/types";

  const p = $derived(ctx.experiment);
  const sc = $derived(ctx.scope);
  $effect(() => { void proj.rev; loadLab(); });

  const accepted = $derived<ResultSummary[]>((lab.accepted[p] ?? []).slice().sort((a, b) => b.created_at.localeCompare(a.created_at)));
  const savedOf = (n: Node): ResultSummary[] =>
    n.level === "reaction" ? accepted.filter((r) => r.step === "mut_count" && n.rx!.samples.some((s) => s.id === r.subject.id)) : accepted.filter((r) => r.subject.id === n.id && r.step !== "mut_count");
  const iUrl = (n: Node | null, extra: Record<string, string> = {}) => (n ? hrefOf(`/p/${p}/interpret`, { [PARAM[n.level]]: n.key, ...extra }) : `#/p/${p}/interpret`);
  const procUrl = (n: Node | null) => (n ? hrefOf(`/p/${p}/${n.level === "series" ? "series" : n.level === "group" ? "group" : n.level === "nmr" ? "reaction" : "count"}`, { [PARAM[n.level]]: n.key }) : `#/p/${p}/${defaultTab(p)}`);
  const nodeOfR = (r: ResultSummary) => {
    for (const ix of [proj.ix, lab.ix[r.experiment], ...Object.values(lab.ix)]) {
      const n = ix?.byId.get(r.subject.id) ?? ix?.bySample.get(r.subject.id);
      if (n) return n;
    }
    return null;
  };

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
  // results from every experiment the lab view has loaded (the sidebar can tick any of them), then this one's
  const anyResults = $derived([...Object.values(lab.accepted).flat(), ...proj.results]);
  const cmpRs = $derived([...new Set((route.q.cmp ?? "").split(",").filter(Boolean))].map((s) => anyResults.find((r) => r.id.endsWith(s))).filter((r): r is ResultSummary => !!r));
  /** the compared results by step, in the order first ticked */
  const cmpSteps = $derived([...new Set(cmpRs.map((r) => r.step))].map((step) => [step, cmpRs.filter((r) => r.step === step)] as const));
  const nameOf = (r: ResultSummary) => { const n = nodeOfR(r); const name = n ? (n.level === "nmr" ? n.short : n.name) : r.subject.id; return r.experiment && r.experiment !== p ? `${expName(r.experiment)} · ${name}` : name; };
  const tagOf = (rs: readonly ResultSummary[], r: ResultSummary) => `${letter(rs.indexOf(r))} ${nameOf(r)}`;
  const flat = (v: unknown) => (v === undefined || v === null ? "–" : typeof v === "object" ? JSON.stringify(v) : String(v));
  /** settings by key (nested ones as key.sub), one column per result */
  function settingRows(rs: readonly ResultSummary[]): [string, string[]][] {
    const flatten = (o: Record<string, unknown>, pre = ""): [string, unknown][] => Object.entries(o ?? {}).flatMap(([k, v]) => (v && typeof v === "object" && !Array.isArray(v) ? flatten(v as Record<string, unknown>, `${pre}${k}.`) : [[`${pre}${k}`, v] as [string, unknown]]));
    const maps = rs.map((r) => new Map(flatten(r.settings as Record<string, unknown>)));
    const keys = [...new Set(maps.flatMap((m) => [...m.keys()]))].filter((k) => k !== "notes" && !k.startsWith("notes."));
    return keys.map((k) => [k, maps.map((m) => flat(m.get(k)))]);
  }
  function doneCompare() { ui.icmp = []; location.hash = `#/p/${p}/interpret`; }
  const siteOf = (f: Result<TimecoursePayload> | null) => +(route.q.site || f?.payload.sites[Math.min(28, (f?.payload.sites.length ?? 1) - 1)]?.site || 0);

  // ---------------------------------------------------------------- sites for the time courses (?sites=12,15)
  const MAXSITES = 12;
  function sitesFor(f: Result<TimecoursePayload> | null): number[] {
    const listed = (route.q.sites ?? "").split(",").filter((s) => s.trim() !== "").map(Number).filter(Number.isFinite);
    return listed.length ? listed.slice(0, MAXSITES) : [siteOf(f)];
  }
  function setSites(list: number[]) { setQ({ sites: list.length ? list.join(",") : "", site: "" }); }
  function pickSite(current: number[], site: number, add: boolean) {
    if (!add) return setSites([site]);
    const next = current.includes(site) ? current.filter((s) => s !== site) : [...current, site].sort((a, b) => a - b).slice(0, MAXSITES);
    setSites(next.length ? next : [site]);
  }
  const tcFit = (n: Node | null, r: ResultSummary, f: Result<TimecoursePayload>, color: string, label: string): TcFit =>
    ({ p: f.payload, label, color, pointsAt: (site) => (n ? pointsOf(n, r, site) : []) });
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
      <div class="muted">{cmpRs.length} result{cmpRs.length === 1 ? "" : "s"}{cmpSteps.length > 1 ? `, ${cmpSteps.length} kinds: each kind is compared on its own` : ""}</div>
    </div>
    <button class="btn ghost" onclick={doneCompare}>Done</button>
  </div>
  {#if cmpRs.length < 2}
    <div class="empty">Tick two or more accepted results to compare, in the sidebar or on the cards.</div>
  {:else}
    {#each cmpSteps as [step, rs] (step)}
      {@const fs = rs.map((r) => need(r.id))}
      <section class="cmpstep" data-step={step}>
        {#if cmpSteps.length > 1}<h2 class="sh">{STEPNAME[step]}</h2>{/if}
        <div class="row wrap" style="gap:10px;margin-bottom:10px">{#each rs as r, i (r.id)}<span class="cmptag"><i style="background:{seriesColor(i)}"></i><b>{letter(i)}</b> {nameOf(r)} <span class="faint">· {r.step === "tempgrad" ? `${r.settings.mode} · ` : ""}{vlabel(r)}</span></span>{/each}</div>
        {#if rs.length < 2}
          <div class="notice">Only one {STEPNAME[step].toLowerCase()} is ticked; tick another to compare it.</div>
        {:else if fs.some((f) => !f)}
          <div class="loading">Loading…</div>
        {:else if step === "timecourse"}
          {@const f0 = fs[0] as Result<TimecoursePayload>}
          {@const sites = sitesFor(f0)}
          <div class="i2tc">
            <div><RatesChart p={f0.payload} label={tagOf(rs, rs[0])} others={rs.slice(1).map((r, i) => ({ p: (fs[i + 1] as Result<TimecoursePayload>).payload, label: tagOf(rs, r) }))} picked={sites} onpick={(site, add) => pickSite(sites, site, add)} /></div>
            <div><TcSites {sites} onsites={setSites} fits={rs.map((r, i) => tcFit(nodeOfR(r), r, fs[i] as Result<TimecoursePayload>, seriesColor(i), tagOf(rs, r)))} /></div>
          </div>
        {:else if step === "mut_count" && rs.length === 2}
          <ReactivityChart r={(fs[0]!.payload as MutCountPayload).reactivity} cmp={(fs[1]!.payload as MutCountPayload).reactivity} label={tagOf(rs, rs[0])} cmpLabel={tagOf(rs, rs[1])} />
        {:else if step === "mut_count"}
          <div class="col" style="gap:12px">{#each rs as r, i (r.id)}<div><div class="row" style="gap:6px;margin-bottom:4px"><b>{letter(i)}</b> {nameOf(r)}</div><ReactivityChart r={(fs[i]!.payload as MutCountPayload).reactivity} label={tagOf(rs, r)} /></div>{/each}</div>
        {:else if step === "tempgrad" && rs.length === 2 && rs[0].settings.mode === rs[1].settings.mode}
          <TempgradCharts p={fs[0]!.payload as TempgradPayload} mode={String(rs[0].settings.mode)} label={tagOf(rs, rs[0])} used={usedOf(rs[0])} cmp={fs[1]!.payload as TempgradPayload} cmpLabel={tagOf(rs, rs[1])} />
        {:else if step === "tempgrad"}
          {#if new Set(rs.map((r) => r.settings.mode)).size > 1}<div class="notice" style="margin-bottom:12px">Different fit modes: shown side by side.</div>{/if}
          <div class="i2">{#each rs as r, i (r.id)}<div><div class="row" style="gap:6px;margin-bottom:4px"><b>{letter(i)}</b> {nameOf(r)}</div>{@render tempgrad(r)}</div>{/each}</div>
        {:else}
          <div class="i2">{#each rs as r, i (r.id)}<div><NmrTraceChart p={fs[i]!.payload as NmrPayload} sub="{letter(i)} {nameOf(r)}" /></div>{/each}</div>
        {/if}
        <h3 class="sh">Settings</h3>
        <div class="tablewrap">
          <table class="t">
            <thead><tr><th></th>{#each rs as r, i (r.id)}<th>{letter(i)}</th>{/each}</tr></thead>
            <tbody>
              {#each settingRows(rs) as [k, vals] (k)}
                <tr><td class="muted">{k}</td>{#each vals as v, i (i)}<td class="mono" class:diff={i > 0 && v !== vals[0]}>{v}</td>{/each}</tr>
              {/each}
            </tbody>
          </table>
        </div>
      </section>
    {/each}
  {/if}

{:else if !sc}
  <h1>Interpret</h1>
  {#if !lab.loaded}
    <div class="loading">Loading…</div>
  {:else if !seriesCards.length && !groupCards.length && !nmrCards.length && !nCounted}
    <div class="muted" style="margin-bottom:16px">Accepted results in {expName(p)}</div>
    {@render emptyFor(p, null)}
  {:else}
    <div class="muted" style="margin-bottom:6px">Accepted results in {expName(p)}. They're final: to change one, process it again and accept the new version.</div>
    <div class="faint" style="margin-bottom:16px;font-size:12px">Tick two or more to compare them, here or in the sidebar: groups, people's fits, fit modes of one series, or mut counts.</div>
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
      {@const sites = sitesFor(f)}
      {@const fits = [tcFit(sc, gCur, f, seriesColor(0), sc.name), ...(withR && wf && withNode ? [tcFit(withNode, withR, wf, seriesColor(1), withNode.name)] : [])]}
      <div class="i2tc">
        <div><RatesChart p={f.payload} label={sc.name} cmp={wf?.payload ?? null} cmpLabel={withNode?.name ?? ""} picked={sites} onpick={(site, add) => pickSite(sites, site, add)} /></div>
        <div><TcSites {sites} onsites={setSites} {fits} /></div>
      </div>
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
