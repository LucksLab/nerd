<script lang="ts">
  /** An endpoint group: reactivity at one site against temperature. (No fit engine yet, so no rates.) */
  import { esc, fmtTime, nice, scale } from "../../format";
  import { route, setQ } from "../../router.svelte";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { tip } from "./tip";

  let { pts, sites }: { pts: { T: number; f: number[]; site: number[]; name: string; t: number }[]; sites: { site: number; base: string }[] } = $props();
  const site = $derived(+(route.q.site || sites[Math.min(28, sites.length - 1)]?.site || 0));
  const vals = $derived(pts.map((p) => ({ ...p, y: p.f[p.site.indexOf(site)] ?? NaN })).filter((p) => Number.isFinite(p.y)).sort((a, b) => a.T - b.T));
  const W = 560, H = 240, L = 60, top = 12, bot = H - 40;
  const xs = scale(0, 90, L, W - 16);
  const ys = $derived(scale(0, Math.max(1e-6, ...vals.map((p) => p.y)) * 1.15, bot, top));
</script>

<Plot id="ep" title="Endpoint series · {sites.find((s) => s.site === site)?.base ?? ''}{site}" sub="reactivity vs temperature · no fit engine for endpoint groups yet" rows={vals.map((p) => ({ sample: p.name, temperature_c: p.T, reactivity: p.y }))}>
  {#snippet extra()}
    <select class="input" style="padding:2px 6px;margin-left:8px" aria-label="Site" value={String(site)} onchange={(e) => setQ({ site: (e.target as HTMLSelectElement).value })}>{#each sites as s (s.site)}<option value={String(s.site)}>{s.base}{s.site}</option>{/each}</select>
  {/snippet}
  <svg viewBox="0 0 {W} {H}" width="100%" height={H} role="img" aria-label="Reactivity against temperature">
    <YAxis {ys} ticks={nice(ys.inv(bot), ys.inv(top), 4)} x0={L - 4} x1={W - 16} fmt={(v) => v.toFixed(3)} title="reactivity" />
    {#each [0, 20, 40, 60, 80] as t (t)}<text x={xs(t)} y={bot + 16} text-anchor="middle">{t}</text>{/each}
    <text x={(L + W) / 2} y={bot + 32} text-anchor="middle">temperature (°C)</text>
    <path d={vals.map((p, i) => (i ? "L" : "M") + xs(p.T) + "," + ys(p.y)).join("")} fill="none" stroke="var(--s1)" stroke-width="2" stroke-opacity=".5" />
    {#each vals as p (p.name)}<g use:tip={`<b>${esc(p.name)}</b><br>${p.T} °C · ${fmtTime(p.t)}<br>reactivity ${p.y.toFixed(4)}`}><circle cx={xs(p.T)} cy={ys(p.y)} r="5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2" /></g>{/each}
  </svg>
</Plot>
