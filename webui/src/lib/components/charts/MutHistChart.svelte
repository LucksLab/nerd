<script lang="ts">
  /**
   * Mutations per read (ShapeMapper's --per-read-histograms): the fraction of reads with 0, 1, 2, … mutations,
   * on a log scale, for every mutation and (with --N7) for G→A only.
   */
  import type { MutHistBin } from "../../api/types";
  import { scale } from "../../format";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { decadeTicks, tip } from "./tip";

  let { h }: { h: Partial<Record<"modrate" | "GAmodrate", MutHistBin[]>> } = $props();
  const SERIES: ["modrate" | "GAmodrate", string, string][] = [["modrate", "every mutation", "var(--s1)"], ["GAmodrate", "G→A only (N7)", "var(--s2)"]];
  const series = $derived(SERIES.filter(([k]) => h[k]?.length));
  // up to the last bin any series has reads in (at least 0–5)
  const last = $derived(Math.max(5, ...series.flatMap(([k]) => h[k]!.filter((b) => b.fraction > 0).map((b) => b.mutations))));
  const bins = $derived(Array.from({ length: last + 1 }, (_, i) => i));
  const at = (k: "modrate" | "GAmodrate", i: number) => h[k]?.find((b) => b.mutations === i)?.fraction ?? 0;
  const pos = $derived(series.flatMap(([k]) => bins.map((i) => at(k, i))).filter((f) => f > 0));
  const y0 = $derived(Math.floor(Math.log10(Math.min(...pos, 1e-4)))), y1 = 0;
  const W = 640, H = 200, L = 56, top = 10, bot = H - 34;
  const xs = $derived(scale(0, bins.length, L, W - 10)), ys = $derived(scale(y0, y1, bot, top));
  const bw = $derived((W - 10 - L) / bins.length);
  const mean = (k: "modrate" | "GAmodrate") => (h[k] ?? []).reduce((a, b) => a + b.mutations * b.fraction, 0);
  const pctOf = (f: number) => (f >= 0.01 ? (f * 100).toFixed(1) : f >= 1e-4 ? (f * 100).toFixed(3) : (f * 100).toExponential(1)) + " %";
</script>

<Plot id="muthist" title="Mutations per read" sub="fraction of reads with each number of mutations (log scale) · {series.map(([k, l]) => `${l}: mean ${mean(k).toFixed(2)}`).join(' · ')}" rows={bins.map((i) => Object.fromEntries([["mutations", i], ...series.map(([k]) => [k, at(k, i)])]))}>
  {#if series.length > 1}<div class="legend" style="margin-bottom:6px">{#each series as [, l, c] (l)}<span style="--c:{c}">{l}</span>{/each}</div>{/if}
  <svg viewBox="0 0 {W} {H}" width="100%" height={H} role="img" aria-label="Mutations per read">
    <YAxis {ys} ticks={decadeTicks(y0, y1)} x0={L - 4} x1={W - 10} log />
    {#each bins as i (i)}
      {#each series as [k, l, c], si (k)}
        {@const f = at(k, i)}
        {@const w = Math.max(1, (bw - 4) / series.length)}
        {#if f > 0}<rect data-bin={i} data-series={k} x={xs(i) + 2 + si * w} y={ys(Math.log10(f))} width={Math.max(1, w - 1)} height={Math.max(0, bot - ys(Math.log10(f)))} fill={c} use:tip={`<b>${i} mutation${i === 1 ? "" : "s"}</b> · ${l}<br>${pctOf(f)} of reads`} />{/if}
      {/each}
      <text x={xs(i) + bw / 2} y={bot + 14} text-anchor="middle" class="tabnum">{i}{i === last && last >= 20 ? "+" : ""}</text>
    {/each}
    <line class="ax" x1={L - 4} x2={W - 10} y1={bot} y2={bot} />
    <text x={(L + W - 10) / 2} y={H - 4} text-anchor="middle" class="faint">mutations in the read</text>
  </svg>
</Plot>
