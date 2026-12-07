<script lang="ts">
  /**
   * An NMR reaction's trace and its fit. The API sends the measured points and, when it can
   * evaluate the model, the fitted values at the same times; otherwise the curve is e^(−k·t).
   */
  import type { NmrPayload } from "../../api/types";
  import { fmtK, nice, scale } from "../../format";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { tip } from "./tip";

  let { p, sub }: { p: NmrPayload; sub: string } = $props();
  const tr = $derived(p.trace);
  const W = 560, H = 230, L = 56, top = 12, bot = H - 40;
  const tMax = $derived(Math.max(...(tr?.t_s ?? [1]), 1) * 1.05);
  const vals = $derived([...(tr?.fraction ?? []), ...(tr?.fitted ?? [])].filter(Number.isFinite));
  const y0 = $derived(Math.min(0, ...vals)), y1 = $derived(Math.max(1.05, ...vals) * (vals.some((v) => v > 1.05) ? 1.05 : 1));
  const xs = $derived(scale(0, tMax / 3600, L, W - 16)), ys = $derived(scale(y0, y1, bot, top));
  const fraction = $derived(!tr?.units || tr.units === "fraction");
  const path = $derived.by(() => {
    if (!tr) return "";
    if (tr.fitted?.length) return tr.t_s.map((t, i) => (i ? "L" : "M") + xs(t / 3600).toFixed(1) + "," + ys(tr.fitted![i]).toFixed(1)).join("");
    if (!fraction) return "";
    let d = ""; for (let i = 0; i <= 80; i++) { const t = (tMax * i) / 80; d += (i ? "L" : "M") + xs(t / 3600).toFixed(1) + "," + ys(Math.exp(-p.k_per_s * t)).toFixed(1); } return d;
  });
</script>

<Plot id="nmrr" title="NMR trace and fit" {sub} rows={(tr?.t_s ?? []).map((t, i) => ({ t_s: t, value: tr!.fraction[i], fitted: tr!.fitted?.[i] ?? null }))} sql="SELECT * FROM v_nmr_rates WHERE result_id = '…'">
  {#if tr}
    <div class="legend" style="margin-bottom:4px"><span style="--c:var(--s1)">trace{tr.units && !fraction ? ` (${tr.units})` : ""}</span>{#if path}<span class="line" style="--c:var(--s1)">fit, k = {fmtK(p.k_per_s)}</span>{/if}</div>
    <svg viewBox="0 0 {W} {H}" width="100%" height={H} role="img" aria-label="The NMR trace against time">
      <YAxis {ys} ticks={nice(y0, y1, 4)} x0={L - 4} x1={W - 16} fmt={(v) => v.toFixed(2)} title={fraction ? "fraction" : tr.units ?? ""} />
      {#each nice(0, tMax / 3600, 6) as t (t)}<text x={xs(t)} y={bot + 16} text-anchor="middle" class="tabnum">{t}</text>{/each}
      <text x={(L + W) / 2} y={bot + 32} text-anchor="middle">time (h)</text>
      {#if path}<path d={path} fill="none" stroke="var(--s1)" stroke-width="2" />{/if}
      {#each tr.t_s as t, i (i)}<g use:tip={`${(t / 3600).toFixed(2)} h · ${tr.fraction[i].toFixed(3)}`}><circle cx={xs(t / 3600)} cy={ys(tr.fraction[i])} r="4.5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2" /></g>{/each}
    </svg>
  {:else}
    <div class="faint" style="padding:12px 0">The trace's data file can't be read on this computer, so only the fitted rate is shown.</div>
  {/if}
  <div class="muted">k = {fmtK(p.k_per_s)}{Number.isFinite(p.k_err_per_s) ? ` ± ${p.k_err_per_s.toExponential(1)}` : ""}{p.species ? ` · ${p.species}` : ""}</div>
</Plot>
