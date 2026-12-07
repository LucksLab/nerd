<script lang="ts">
  /** Read depth per nucleotide, with the QC warn line when there is one. */
  import type { Reactivity } from "../../api/types";
  import { kilo, nice, scale } from "../../format";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { tip } from "./tip";

  let { r, warn = null }: { r: Reactivity; warn?: number | null } = $props();
  const W = 640, H = 170, L = 56, top = 10, bot = H - 30;
  const max = $derived(Math.max(...r.depth, warn ?? 0) * 1.1 || 1);
  const xs = $derived(scale(0, r.site.length, L, W - 10)), ys = $derived(scale(0, max, bot, top));
  const bw = $derived((W - 10 - L) / r.site.length);
</script>

<Plot id="depth" title="Read depth" sub="reads per nucleotide" rows={r.site.map((s, i) => ({ site: s, depth: r.depth[i] }))}>
  <svg viewBox="0 0 {W} {H}" width="100%" height={H} role="img" aria-label="Read depth per nucleotide">
    <YAxis {ys} ticks={nice(0, max, 4)} x0={L - 4} x1={W - 10} fmt={(v) => (v >= 1000 ? kilo(v) : String(v))} />
    {#each r.depth as d, i (i)}
      <rect x={xs(i) + 0.5} y={ys(d)} width={Math.max(1, bw - 1)} height={bot - ys(d)} fill="var(--seq-4)" use:tip={`<b>${r.base[i]}${r.site[i]}</b><br>depth ${d.toLocaleString()}`} />
    {/each}
    {#if warn}<line x1={L - 4} x2={W - 10} y1={ys(warn)} y2={ys(warn)} stroke="var(--warn)" stroke-width="1.5" stroke-dasharray="4 3" /><text x={W - 12} y={ys(warn) - 4} text-anchor="end">QC warn {warn.toLocaleString()}</text>{/if}
    <line class="ax" x1={L - 4} x2={W - 10} y1={bot} y2={bot} />
    {#each r.site as s, i (i)}{#if s % 20 === 0 || s === 1}<text x={xs(i) + bw / 2} y={bot + 14} text-anchor="middle" class="tabnum">{s}</text>{/if}{/each}
  </svg>
</Plot>
