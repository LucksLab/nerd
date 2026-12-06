<script lang="ts">
  /** NMR rates against temperature, degradation and adduction. */
  import { esc, fmtK, nice, scale } from "../../format";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { tip } from "./tip";

  let { rows, highlight = "" }: { rows: { id: string; type: "deg" | "add"; T: number; rep: number; substrate: string; k: number; err: number; label: string }[]; highlight?: string } = $props();
  const W = 640, H = 260, L = 64, top = 12, bot = H - 40;
  const lk = $derived(rows.map((d) => Math.log10(d.k)));
  const Ts = $derived(rows.map((d) => d.T));
  const xs = $derived(scale(Math.min(...Ts) - 5, Math.max(...Ts) + 5, L, W - 16));
  const ys = $derived(scale(Math.floor(Math.min(...lk)) - 0.2, Math.ceil(Math.max(...lk)) + 0.2, bot, top));
  const COL = { deg: "var(--s1)", add: "var(--s2)" };
</script>

<Plot id="nmr" title="NMR rates vs temperature" sub="{rows.length} reaction fits" rows={rows.map((r) => ({ type: r.type, temperature_c: r.T, replicate: r.rep, k_per_s: r.k, k_err_per_s: r.err }))} sql="SELECT * FROM v_nmr_rates">
  <div class="legend"><span style="--c:var(--s1)">degradation</span><span style="--c:var(--s2)">adduction</span></div>
  <svg viewBox="0 0 {W} {H}" width="100%" height={H} role="img" aria-label="NMR rate against temperature">
    <YAxis {ys} ticks={nice(ys.inv(bot), ys.inv(top), 4).filter(Number.isInteger)} x0={L - 4} x1={W - 16} log title="k (1/s)" />
    {#each nice(xs.inv(L), xs.inv(W - 16), 6) as t (t)}<text x={xs(t)} y={bot + 16} text-anchor="middle">{t}</text>{/each}
    <text x={(L + W) / 2} y={bot + 32} text-anchor="middle">temperature (°C)</text>
    {#each rows as r (r.id)}
      {@const off = (r.rep - 1.5) * 6 + (r.type === "add" ? 3 : -3)}
      {@const e = r.err / r.k / Math.LN10}
      <g use:tip={`<b>${r.type === "deg" ? "degradation" : "adduction"}</b> · ${r.T} °C · rep ${r.rep}<br>substrate ${esc(r.substrate)}<br>k ${fmtK(r.k)} · ${esc(r.label)}`}>
        <line x1={xs(r.T) + off} x2={xs(r.T) + off} y1={ys(Math.log10(r.k) - e)} y2={ys(Math.log10(r.k) + e)} stroke={COL[r.type]} stroke-opacity=".5" />
        <circle cx={xs(r.T) + off} cy={ys(Math.log10(r.k))} r={r.id === highlight ? 6.5 : 4.5} fill={COL[r.type]} stroke={r.id === highlight ? "var(--ink)" : "var(--surface)"} stroke-width="2" />
      </g>
    {/each}
  </svg>
</Plot>
