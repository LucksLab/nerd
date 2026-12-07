<script lang="ts">
  /** An NMR reaction's trace and its fit; the curve is e^(−k·t) from the API's k, evaluated here. */
  import type { NmrPayload } from "../../api/types";
  import { fmtK, nice, scale } from "../../format";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { tip } from "./tip";

  let { p, sub }: { p: NmrPayload; sub: string } = $props();
  const W = 560, H = 230, L = 56, top = 12, bot = H - 40;
  const tMax = $derived(Math.max(...p.trace.t_s, 1) * 1.05);
  const xs = $derived(scale(0, tMax / 3600, L, W - 16)), ys = scale(0, 1.05, bot, top);
  const path = $derived.by(() => { let d = ""; for (let i = 0; i <= 80; i++) { const t = (tMax * i) / 80; d += (i ? "L" : "M") + xs(t / 3600).toFixed(1) + "," + ys(Math.exp(-p.k_per_s * t)).toFixed(1); } return d; });
</script>

<Plot id="nmrr" title="NMR trace and fit" {sub} rows={p.trace.t_s.map((t, i) => ({ t_s: t, fraction: p.trace.fraction[i] }))} sql="SELECT * FROM v_nmr_rates WHERE result_id = '…'">
  <div class="legend" style="margin-bottom:4px"><span style="--c:var(--s1)">trace</span><span class="line" style="--c:var(--s1)">fit, k = {fmtK(p.k_per_s)}</span></div>
  <svg viewBox="0 0 {W} {H}" width="100%" height={H} role="img" aria-label="Fraction remaining against time">
    <YAxis {ys} ticks={[0, 0.25, 0.5, 0.75, 1]} x0={L - 4} x1={W - 16} fmt={(v) => v.toFixed(2)} title="fraction remaining" />
    {#each nice(0, tMax / 3600, 6) as t (t)}<text x={xs(t)} y={bot + 16} text-anchor="middle" class="tabnum">{t}</text>{/each}
    <text x={(L + W) / 2} y={bot + 32} text-anchor="middle">time (h)</text>
    <path d={path} fill="none" stroke="var(--s1)" stroke-width="2" />
    {#each p.trace.t_s as t, i (i)}<g use:tip={`${(t / 3600).toFixed(2)} h · ${p.trace.fraction[i].toFixed(3)}`}><circle cx={xs(t / 3600)} cy={ys(p.trace.fraction[i])} r="4.5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2" /></g>{/each}
  </svg>
  <div class="muted">k = {fmtK(p.k_per_s)} ± {p.k_err_per_s.toExponential(1)}{p.species ? ` · ${p.species}` : ""}</div>
</Plot>
