<script lang="ts">
  /**
   * Time courses at several sites, one small chart per site, each with every compared fit: its curve
   * (the API's model, evaluated by fitAt; nothing is fitted here) and the points it was fitted to.
   */
  import { esc, fitAt, fmtK, fmtTime, nice, ntName, scale } from "../../format";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { tip } from "./tip";
  import type { TcFit } from "./types";
  let { fits, sites, onsites }: { fits: TcFit[]; sites: number[]; onsites: (sites: number[]) => void } = $props();

  const allSites = $derived([...new Map(fits.flatMap((f) => f.p.sites.map((d) => [d.site, d.base] as const))).entries()].sort((a, b) => a[0] - b[0]));
  const baseOf = (site: number) => allSites.find(([s]) => s === site)?.[1] ?? "";
  // one column (this sits beside the rates chart); several sites get shorter charts
  const cols = 1;
  const W = 480, H = $derived(sites.length > 1 ? 190 : 260), L = 50, top = 10;
  const bot = $derived(H - 34);

  function panel(site: number) {
    const pts = fits.map((f) => f.pointsAt(site));
    const fitsHere = fits.map((f) => f.p.sites.find((x) => x.site === site) ?? null);
    const tMax = Math.max(1, ...pts.flat().map((q) => q.t)) * 1.05;
    const yMax = Math.max(1e-6, ...pts.flat().map((q) => q.y), ...fitsHere.map((d) => (d ? fitAt(d, tMax) : 0)).filter(Number.isFinite)) * 1.15;
    const xs = scale(0, tMax / 3600, L, W - 10), ys = scale(0, yMax, bot, top);
    const curves = fitsHere.map((d) => {
      if (!d) return "";
      let path = "";
      for (let i = 0; i <= 60; i++) { const t = (tMax * i) / 60; const y = fitAt(d, t); if (Number.isFinite(y)) path += (path ? "L" : "M") + xs(t / 3600).toFixed(1) + "," + ys(y).toFixed(1); }
      return path;
    });
    return { pts, fitsHere, tMax, yMax, xs, ys, curves };
  }
  const rows = $derived(sites.flatMap((site) => fits.flatMap((f) => f.pointsAt(site).map((q) => ({ fit: f.label, site, sample: q.name, time_s: q.t, modrate: q.y, treated: q.treated })))));
  function add(e: Event) {
    const v = +(e.target as HTMLSelectElement).value;
    (e.target as HTMLSelectElement).value = "";
    if (v && !sites.includes(v)) onsites([...sites, v].sort((a, b) => a - b));
  }
</script>

<Plot id="tc" title="Time course{sites.length > 1 ? 's' : ''}" sub="modification fraction vs time{sites.length > 1 ? ` · ${sites.length} sites` : ''}" {rows}>
  {#snippet extra()}
    <select class="input" style="padding:2px 6px;margin-left:8px" aria-label="Add a site" onchange={add}>
      <option value="">add a site…</option>
      {#each allSites as [s, b] (s)}{#if !sites.includes(s)}<option value={String(s)}>{ntName(b)}{s}</option>{/if}{/each}
    </select>
  {/snippet}
  <div class="row wrap" style="gap:6px;margin-bottom:6px">
    {#each sites as s (s)}<span class="tag sitechip">{ntName(baseOf(s))}{s}{#if sites.length > 1}<button class="x" aria-label="Remove site {s}" onclick={() => onsites(sites.filter((x) => x !== s))}>×</button>{/if}</span>{/each}
    {#if sites.length > 1}<button class="btn linkish" onclick={() => onsites(sites.slice(0, 1))}>keep one</button>{/if}
  </div>
  <div class="legend" style="margin-bottom:4px">{#each fits as f (f.label)}<span class="line" style="--c:{f.color}">{f.label}</span>{/each}<span class="faint">● treated · ○ untreated (−) or left out</span></div>
  <div class="tcgrid" style="grid-template-columns:repeat({cols}, minmax(0, 1fr))">
    {#each sites as site (site)}
      {@const g = panel(site)}
      <div class="tcpanel" data-site={site}>
        <div class="tch"><b>{ntName(baseOf(site))}{site}</b>
          {#each g.fitsHere as d, i (i)}{#if d}<span class="tcstat" title="{fits[i].label}: k_obs {fmtK(d.kobs_per_s)} 1/s, R² {d.r2}"><i style="background:{fits[i].color}"></i>{fmtK(d.kobs_per_s)} <span class="faint">R² {Number.isFinite(d.r2) ? d.r2.toFixed(2) : "–"}</span></span>{/if}{/each}
        </div>
        <svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Time course at site {site}">
          <YAxis ys={g.ys} ticks={nice(0, g.yMax, 4)} x0={L - 4} x1={W - 10} fmt={(v) => v.toFixed(3)} />
          {#each nice(0, g.tMax / 3600, 6) as t (t)}<text x={g.xs(t)} y={bot + 14} text-anchor="middle" class="tabnum">{t}</text>{/each}
          <text x={(L + W) / 2} y={bot + 28} text-anchor="middle">reaction time (h)</text>
          <line class="ax" x1={L - 4} x2={W - 10} y1={bot} y2={bot} />
          {#each g.curves as path, i (i)}{#if path}<path d={path} fill="none" stroke={fits[i].color} stroke-width="2" />{/if}{/each}
          {#each g.pts as list, i (i)}
            {#each list as q (q.name)}
              <g use:tip={`<b>${esc(q.name)}</b> · ${esc(fits[i].label)}<br>${fmtTime(q.t)} · ${q.y.toFixed(4)}${q.treated ? "" : "<br>untreated (−)"}${q.out ? "<br>left out of this fit" : ""}<br>uses ${esc(q.uses)}`}>
                <circle cx={g.xs(q.t / 3600)} cy={g.ys(q.y)} r={sites.length > 1 ? 4 : 5} fill={q.out || !q.treated ? "var(--surface)" : fits[i].color} stroke={q.out ? "var(--fail)" : q.treated ? "var(--surface)" : fits[i].color} stroke-width="2" />
              </g>
            {/each}
          {/each}
        </svg>
      </div>
    {/each}
  </div>
</Plot>
