<script lang="ts">
  /**
   * A series fit. Two-state melt: Tm per site, and one site's ln k against 1/T from the group fits it uses.
   * Arrhenius: Ea per site, and ln k against 1/T with the API's fitted line (evaluated, not fitted, here).
   */
  import type { ArrheniusSite, MeltSite, TempgradPayload, TimecoursePayload } from "../../api/types";
  import { esc, nice, ntColor, ntName, scale } from "../../format";
  import { route, setQ } from "../../router.svelte";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { tip } from "./tip";

  let { p, mode, label, used, cmp = null, cmpLabel = "" }: { p: TempgradPayload; mode: string; label: string; used: { label: string; payload: TimecoursePayload }[]; cmp?: TempgradPayload | null; cmpLabel?: string } = $props();
  const arr = $derived(mode === "arrhenius");
  const sites = $derived(p.sites);
  const sel = $derived(+(route.q.site || sites[0]?.site || 0));
  const d = $derived(sites.find((x) => x.site === sel) ?? sites[0]);
  const W = 600, H = 240, L = 56, top = 12, bot = H - 40;
  const val = (s: MeltSite | ArrheniusSite) => (arr ? (s as ArrheniusSite).activation_energy_kcal_per_mol : (s as MeltSite).tm_c);
  const allS = $derived([...new Set([...sites, ...(cmp?.sites ?? [])].map((s) => s.site))].sort((a, b) => a - b));
  const xs = (k: number) => L + 10 + k * ((W - L - 30) / Math.max(1, allS.length - 1));
  const vals = $derived([...sites, ...(cmp?.sites ?? [])].map(val));
  const ys = $derived(arr ? scale(0, Math.ceil(Math.max(...vals) / 5) * 5, bot, top) : scale(Math.floor(Math.min(...vals) / 5) * 5 - 5, Math.ceil(Math.max(...vals) / 5) * 5 + 5, bot, top));
  // ln k against 1/T: one point per group fit used, at the selected site (log_kobs is ln k)
  const pts = $derived(used.map((u) => { const s = u.payload.sites.find((x) => x.site === d.site); return s ? { T: u.payload.temperature_c, lnk: s.log_kobs, err: s.log_kobs_err, label: u.label } : null; }).filter(Boolean) as { T: number; lnk: number; err: number; label: string }[]);
  const invT = (T: number) => 1000 / (T + 273.15);
  const R = 1.987e-3;
  const line = (T: number) => (arr ? (d as ArrheniusSite).ln_prefactor - (d as ArrheniusSite).activation_energy_kcal_per_mol / (R * (T + 273.15)) : NaN);
  const Tlo = $derived(Math.min(5, ...pts.map((q) => q.T)) ), Thi = $derived(Math.max(45, ...pts.map((q) => q.T)));
  const xa = $derived(scale(invT(Thi + 5), invT(Tlo), L, W - 16));
  const lks = $derived([...pts.flatMap((q) => [q.lnk - q.err, q.lnk + q.err]), ...(arr ? [line(Tlo), line(Thi)] : [])].filter(Number.isFinite));
  const ya = $derived(scale(Math.min(...lks, 0) - 0.5, Math.max(...lks, 0) + 0.5, bot, top));
  const tip1 = (s: MeltSite | ArrheniusSite, lbl: string) => arr ? `<b>${ntName(s.base)}${s.site}</b><br>E<sub>a</sub> ${(s as ArrheniusSite).activation_energy_kcal_per_mol} kcal/mol<br>ln A ${(s as ArrheniusSite).ln_prefactor}` : `<b>${ntName(s.base)}${s.site}</b> · ${esc(lbl)}<br>T<sub>m</sub> ${(s as MeltSite).tm_c} °C · ΔH ${(s as MeltSite).dh_kcal_per_mol} kcal/mol<br>R² ${(s as MeltSite).r2}`;
</script>

<div class="col" style="gap:16px">
  <Plot id={arr ? "ea" : "tm"} title={arr ? "Activation energy along the sequence" : "Melting temperature along the sequence"} sub="{arr ? 'E<sub>a</sub> (kcal/mol)' : 'T<sub>m</sub> (°C)'} per fitted site · {sites.length} sites · click a site" rows={sites.map((s) => ({ ...s }))} sql="SELECT * FROM v_tempgrad_fits WHERE result_id = '…'">
    <div class="legend">{#if cmp}<span style="--c:var(--s1)">{label}</span><span style="--c:var(--s2)">{cmpLabel}</span>{:else}{#each ["A", "C", "G", "U"] as b (b)}<span style="--c:var(--nt-{b})">{b}</span>{/each}{/if}</div>
    <svg viewBox="0 0 {W} {H}" width="100%" height={H} role="img" aria-label="Per-site parameter">
      <YAxis {ys} ticks={nice(ys.inv(bot), ys.inv(top), 5)} x0={L - 4} x1={W - 10} title={arr ? "Ea (kcal/mol)" : "Tm (°C)"} />
      {#each allS as s, k (s)}{#if allS.length < 30 || k % 3 === 0}<text x={xs(k)} y={bot + 16} text-anchor="middle" class="tabnum">{s}</text>{/if}{/each}
      <text x={(L + W) / 2} y={bot + 32} text-anchor="middle">site</text>
      {#each [[p, cmp ? "var(--s1)" : null, label, cmp ? -3 : 0], ...(cmp ? [[cmp, "var(--s2)", cmpLabel, 3]] : [])] as [res, col, lbl, off] (lbl)}
        {#each (res as TempgradPayload).sites as s (s.site)}
          <g use:tip={tip1(s, lbl as string)} onclick={() => setQ({ site: s.site })} role="button" tabindex="-1" onkeydown={() => {}} style="cursor:pointer">
            <circle cx={xs(allS.indexOf(s.site)) + (off as number)} cy={ys(val(s))} r={s.site === sel ? 6 : 4.5} fill={(col as string | null) || ntColor(s.base)} stroke={s.site === sel ? "var(--ink)" : "var(--surface)"} stroke-width="2" />
          </g>
        {/each}
      {/each}
    </svg>
  </Plot>
  <Plot id="arr" title="Temperature dependence · {ntName(d.base)}{d.site}" sub={arr ? `ln k vs 1/T · E<sub>a</sub> ${(d as ArrheniusSite).activation_energy_kcal_per_mol} kcal/mol, ln A ${(d as ArrheniusSite).ln_prefactor}` : "ln k vs 1/T (Arrhenius), points from the group fits it uses"} rows={pts.map((q) => ({ temperature_c: q.T, ln_k: q.lnk, err: q.err, group_fit: q.label }))}>
    {#if pts.length}
      <svg viewBox="0 0 {W} {H}" width="100%" height={H} role="img" aria-label="ln k against 1/T">
        <YAxis ys={ya} ticks={nice(ya.inv(bot), ya.inv(top), 5)} x0={L - 4} x1={W - 16} title="ln k" />
        {#each nice(invT(Thi + 5), invT(Tlo), 5) as t (t)}<text x={xa(t)} y={bot + 16} text-anchor="middle" class="tabnum">{t.toFixed(2)}</text>{/each}
        <text x={(L + W) / 2} y={bot + 32} text-anchor="middle">1000 / T (1/K) · top axis °C</text>
        {#each [10, 25, 37, 52, 80].filter((c) => c >= Tlo && c <= Thi + 5) as c (c)}<text x={xa(invT(c))} y={top + 2} text-anchor="middle" class="faint" style="font-size:10px">{c}°</text>{/each}
        {#if arr}<path d="M{xa(invT(Thi))},{ya(line(Thi))}L{xa(invT(Tlo))},{ya(line(Tlo))}" stroke="var(--s1)" stroke-width="2" />
        {:else}<line x1={xa(invT((d as MeltSite).tm_c))} x2={xa(invT((d as MeltSite).tm_c))} y1={top + 6} y2={bot} stroke="var(--ink-3)" stroke-dasharray="3 3" /><text x={xa(invT((d as MeltSite).tm_c)) + 4} y={bot - 6}>Tm {(d as MeltSite).tm_c} °C</text>{/if}
        {#each pts as q (q.label)}
          <g use:tip={`<b>${q.T} °C</b> · group fit ${esc(q.label)}<br>ln k ${q.lnk.toFixed(2)} ± ${q.err.toFixed(2)}`}>
            <line x1={xa(invT(q.T))} x2={xa(invT(q.T))} y1={ya(q.lnk - q.err)} y2={ya(q.lnk + q.err)} stroke="var(--s1)" stroke-opacity=".5" stroke-width="1.5" />
            <circle cx={xa(invT(q.T))} cy={ya(q.lnk)} r="5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2" />
          </g>
        {/each}
      </svg>
    {:else}<div class="faint">Loading the group fits it uses…</div>{/if}
  </Plot>
</div>
