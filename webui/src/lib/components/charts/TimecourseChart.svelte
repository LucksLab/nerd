<script lang="ts">
  /**
   * One site's modification fraction vs reaction time, with the fitted curve.
   * The curve is the API's model, y = baseline + amp·(1 − e^(−k·t)), evaluated here; nothing is fitted.
   */
  import type { TimecoursePayload } from "../../api/types";
  import { esc, fmtK, fmtTime, nice, ntName, scale } from "../../format";
  import { route, setQ } from "../../router.svelte";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { tip } from "./tip";
  import type { TcPoint } from "./types";

  let { p, points, label, cmp = null, cmpLabel = "" }: { p: TimecoursePayload; points: TcPoint[]; label: string; cmp?: TimecoursePayload | null; cmpLabel?: string } = $props();
  const site = $derived(+(route.q.site || p.sites[Math.min(28, p.sites.length - 1)]?.site || 0));
  const d = $derived(p.sites.find((x) => x.site === site) ?? p.sites[0]);
  const tMax = $derived(Math.max(1, ...points.map((q) => q.t)) * 1.05);
  const yMax = $derived(Math.max(1e-6, ...points.map((q) => q.y), d.baseline + d.amp * (1 - Math.exp(-d.kobs_per_s * tMax))) * 1.15);
  const W = 560, H = 260, L = 56, top = 12, bot = H - 40;
  const xs = $derived(scale(0, tMax / 3600, L, W - 16)), ys = $derived(scale(0, yMax, bot, top));
  function curve(res: TimecoursePayload) {
    const s = res.sites.find((x) => x.site === site);
    if (!s) return "";
    let path = "";
    for (let i = 0; i <= 80; i++) { const t = (tMax * i) / 80; path += (i ? "L" : "M") + xs(t / 3600).toFixed(1) + "," + ys(s.baseline + s.amp * (1 - Math.exp(-s.kobs_per_s * t))).toFixed(1); }
    return path;
  }
</script>

<Plot id="tc" title="Time course · {ntName(d.base)}{d.site}" sub="modification fraction vs time · k<sub>obs</sub> {fmtK(d.kobs_per_s)} · R² {d.r2}" rows={points.map((q) => ({ sample: q.name, time_s: q.t, modrate: q.y, treated: q.treated }))}>
  {#snippet extra()}
    <select class="input" style="padding:2px 6px;margin-left:8px" aria-label="Site" value={String(d.site)} onchange={(e) => setQ({ site: (e.target as HTMLSelectElement).value })}>
      {#each p.sites as x (x.site)}<option value={String(x.site)}>{ntName(x.base)}{x.site}</option>{/each}
    </select>
  {/snippet}
  <div class="legend" style="margin-bottom:4px"><span style="--c:var(--s1)">samples (+)</span><span style="--c:var(--ink-2)">untreated (−)</span><span class="line" style="--c:var(--s1)">fit {label}</span>{#if cmp}<span class="line" style="--c:var(--s2)">fit {cmpLabel}</span>{/if}</div>
  <svg viewBox="0 0 {W} {H}" width="100%" height={H} role="img" aria-label="Time course for one site">
    <YAxis {ys} ticks={nice(0, yMax, 4)} x0={L - 4} x1={W - 16} fmt={(v) => v.toFixed(3)} />
    {#each nice(0, tMax / 3600, 6) as t (t)}<text x={xs(t)} y={bot + 16} text-anchor="middle" class="tabnum">{t}</text>{/each}
    <text x={(L + W) / 2} y={bot + 32} text-anchor="middle">reaction time (h)</text>
    <line class="ax" x1={L - 4} x2={W - 16} y1={bot} y2={bot} />
    <path d={curve(p)} fill="none" stroke="var(--s1)" stroke-width="2" />
    {#if cmp}<path d={curve(cmp)} fill="none" stroke="var(--s2)" stroke-width="2" />{/if}
    {#each points as q (q.name)}
      <g use:tip={`<b>${esc(q.name)}</b><br>${fmtTime(q.t)} · ${q.y.toFixed(4)}${q.treated ? "" : "<br>untreated (−)"}${q.out ? "<br>left out of this fit" : ""}<br>uses ${esc(q.uses)}`}>
        <circle cx={xs(q.t / 3600)} cy={ys(q.y)} r="5" fill={q.out ? "var(--surface)" : q.treated ? "var(--s1)" : "var(--surface)"} stroke={q.out ? "var(--fail)" : q.treated ? "var(--surface)" : "var(--ink-2)"} stroke-width="2" />
      </g>
    {/each}
  </svg>
</Plot>
