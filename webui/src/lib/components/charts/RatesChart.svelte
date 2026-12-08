<script lang="ts">
  /** k_obs per nucleotide on a log scale, ±1 s.e.; click a site to see its time course. */
  import type { TimecoursePayload } from "../../api/types";
  import { esc, fmtK, ntColor, ntName, scale } from "../../format";
  import { route, setQ } from "../../router.svelte";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { decadeTicks, tip } from "./tip";

  let { p, label, cmp = null, cmpLabel = "" }: { p: TimecoursePayload; label: string; cmp?: TimecoursePayload | null; cmpLabel?: string } = $props();
  const sel = $derived(+(route.q.site || p.sites[Math.min(28, p.sites.length - 1)]?.site || 0));
  const all = $derived([...p.sites, ...(cmp?.sites ?? [])]);
  // log_kobs is natural log; the axis is in decades. A fit without an error has no bar. An error wider than
  // MAXERR (a site the fit could not pin down, with s.e. in the millions) is drawn to the axis's edge and
  // does not set the axis.
  const MAXERR = 3 * Math.LN10;
  const er = (d: { log_kobs_err: number }) => (Number.isFinite(d.log_kobs_err) ? Math.min(d.log_kobs_err, MAXERR) : 0);
  const wide = (d: { log_kobs_err: number }) => Number.isFinite(d.log_kobs_err) && d.log_kobs_err > MAXERR;
  const ok = $derived(all.filter((d) => Number.isFinite(d.log_kobs)));
  const lo = $derived((ok.length ? Math.min(...ok.map((d) => d.log_kobs - er(d))) : -10) / Math.LN10), hi = $derived((ok.length ? Math.max(...ok.map((d) => d.log_kobs + er(d))) : 0) / Math.LN10 + (ok.length > 1 ? 0 : 1));
  const n = $derived(p.sites.length), W = $derived(60 + n * 10 + 20), H = 260, top = 12, bot = H - 40;
  const ys = $derived(scale(lo, hi, bot, top)), xs = (i: number) => 64 + i * 10;
  const series = $derived([[p, cmp ? "var(--s1)" : null, label], ...(cmp ? [[cmp, "var(--s2)", cmpLabel]] : [])] as [TimecoursePayload, string | null, string][]);
  const L10 = (v: number) => v / Math.LN10;
</script>

<Plot id="rates" title="Rates along the sequence" sub="k<sub>obs</sub> per nucleotide (1/s, log scale) · {p.temperature_c} °C" rows={p.sites.map((d) => ({ site: d.site, base: d.base, kobs_per_s: d.kobs_per_s, r2: d.r2, round: d.round }))} sql="SELECT * FROM v_timecourse_rates WHERE result_id = '…'">
  <div class="legend" style="margin-bottom:6px">
    {#if cmp}<span style="--c:var(--s1)">{label}</span><span style="--c:var(--s2)">{cmpLabel}</span>
    {:else}{#each ["A", "C", "G", "U"] as b (b)}<span style="--c:var(--nt-{b})">{b}</span>{/each}<span class="faint">bars: ±1 s.e. · click a site to see its time course</span>{/if}
  </div>
  <div class="scroll">
    <svg width={W} height={H} role="img" aria-label="Observed rate per nucleotide">
      <YAxis {ys} ticks={decadeTicks(lo, hi)} x0={56} x1={W - 10} log />
      {#each series as [res, col, lbl], si (si)}
        {#each res.sites as d, i (d.site)}
          {@const x = xs(i) + (cmp ? (si ? 2.5 : -2.5) : 0)}
          {@const c = col || ntColor(d.base)}
          <g use:tip={`<b>${ntName(d.base)}${d.site}</b> · ${esc(lbl)}<br>k<sub>obs</sub> ${fmtK(d.kobs_per_s)}<br>R² ${d.r2} · round ${esc(d.round)}${wide(d) ? "<br>s.e. of ln k<sub>obs</sub> " + d.log_kobs_err.toPrecision(3) + ": not pinned down" : ""}`} onclick={() => setQ({ site: d.site })} role="button" tabindex="-1" onkeydown={() => {}} style="cursor:pointer">
            <rect x={x - 5} y={top} width="10" height={bot - top} fill="transparent" />
            {#if Number.isFinite(d.log_kobs)}
            {#if er(d)}<line x1={x} x2={x} y1={ys(Math.max(lo, L10(d.log_kobs - er(d))))} y2={ys(Math.min(hi, L10(d.log_kobs + er(d))))} stroke={c} stroke-opacity=".5" stroke-width="1.5" stroke-dasharray={wide(d) ? "2 2" : undefined} />{/if}
            <circle cx={x} cy={ys(L10(d.log_kobs))} r={d.site === sel ? 5 : 4} fill={c} stroke={d.site === sel ? "var(--ink)" : "var(--surface)"} stroke-width="2" />
            {/if}
          </g>
        {/each}
      {/each}
      {#each p.sites as d, i (d.site)}
        {#if d.site % 10 === 0 || d.site === 1}<text x={xs(i)} y={bot + 16} text-anchor="middle" class="tabnum">{d.site}</text>{/if}
        <text x={xs(i)} y={bot + 30} text-anchor="middle" style="font:8px var(--mono);fill:{ntColor(d.base)}">{ntName(d.base)}</text>
      {/each}
    </svg>
  </div>
</Plot>
