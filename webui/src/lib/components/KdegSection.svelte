<script lang="ts">
  /**
   * The global k_deg (probe degradation, shared by every site), checked three ways:
   * precision, coverage, and the NMR reference. Every number comes from the API.
   */
  import type { Kdeg, KdegContext, TimecoursePayload, TimecourseSite } from "../api/types";
  import { esc, halfLife, sciHtml, scale } from "../format";
  import Plot from "./charts/Plot.svelte";
  import R2Strip from "./charts/R2Strip.svelte";
  import YAxis from "./charts/YAxis.svelte";
  import { decadeTicks, tip } from "./charts/tip";

  let { k, kctx, groupId, groupLabel, temperature, p = null, settings = {} }: {
    k: Kdeg; kctx: KdegContext | null; groupId: string; groupLabel: string; temperature: number;
    p?: TimecoursePayload | null; settings?: Record<string, unknown>;
  } = $props();
  // the R² strip: round 1's sites (one value type), the global fit's sites, and the filters that chose them
  const round1 = $derived.by((): TimecourseSite[] => {
    const rows = p?.rounds?.find((r) => r.round_id === "round1_free")?.sites ?? [];
    const vt = rows.some((r) => r.valtype === "modrate") ? "modrate" : rows[0]?.valtype;
    return rows.filter((r) => !r.valtype || r.valtype === vt).slice().sort((a, b) => a.site - b.site);
  });
  const used = $derived(new Set((k.sites_used ?? []).map((s) => s.site)));
  const filt = $derived.by(() => {
    const eo = (settings?.engine_options ?? {}) as Record<string, any>, gf = (eo.global_filters ?? {}) as Record<string, any>;
    const mode = String(eo.global_selection ?? "").toLowerCase();
    const bases: string[] | null = gf.bases?.length ? gf.bases.map((b: string) => String(b).toUpperCase()) : mode.startsWith("acg") ? ["A", "C", "G"] : mode.startsWith("ac") || mode === "a_c" ? ["A", "C"] : null;
    const r2 = gf.r2_threshold == null ? null : Number(gf.r2_threshold);
    return { bases, r2: Number.isFinite(r2) ? r2 : null };
  });
  const th = $derived(kctx?.thresholds);
  const set = (v: number | undefined) => v !== undefined && Number.isFinite(v);
  const rel = $derived((k.ci95[1] - k.ci95[0]) / 2 / k.value_per_s);
  const cov = $derived(k.n_sites / k.n_sites_total);
  const bad = $derived({
    ci: set(th?.ci_rel) && rel > th!.ci_rel, cov: false, chi: set(th?.chi2_red) && k.chi2_red > th!.chi2_red,
    ref: set(th?.nmr_ratio[0]) && (k.nmr_ratio < th!.nmr_ratio[0] || k.nmr_ratio > th!.nmr_ratio[1]),
  });
  const nbad = $derived(Object.values(bad).filter(Boolean).length);

  // plot 1: k_deg vs temperature for every time group, NMR points and the NMR Arrhenius line (evaluated from the API's Ea and ln A)
  const W = 470, H = 210, L = 54, top = 10, bot = H - 36;
  const xs = scale(5, 85, L, W - 12);
  const R = 1.987e-3;
  const nmrAt = (T: number) => (kctx?.nmr_fit ? Math.exp(kctx.nmr_fit.ln_a - kctx.nmr_fit.ea_kcal_per_mol / (R * (T + 273.15))) : NaN);
  const groupsK = $derived((kctx?.groups ?? []).map((g) => (g.group_id === groupId ? { ...g, kdeg_per_s: k.value_per_s } : g)));
  const allK = $derived([...groupsK.map((g) => g.kdeg_per_s), ...(kctx?.nmr ?? []).map((p) => p.k_per_s), k.value_per_s].filter((v) => v > 0));
  const y0 = $derived(Math.floor(Math.log10(Math.min(...allK)))), y1 = $derived(Math.ceil(Math.log10(Math.max(...allK))));
  const ys = $derived(scale(y0, y1, bot, top));
  const line = $derived.by(() => { if (!kctx?.nmr_fit) return ""; let d = ""; for (let T = 5; T <= 85; T += 2) d += (d ? "L" : "M") + xs(T).toFixed(1) + "," + ys(Math.log10(nmrAt(T))).toFixed(1); return d; });

  // plot 2: the free round's per-site k_deg, binned, with the global value
  const free = $derived(kctx?.free_round_kdeg ?? []);
  const bins = 14;
  const lo = $derived(Math.log10(k.value_per_s) - 1.2), hi = $derived(Math.log10(k.value_per_s) + 1.2);
  const cnt = $derived.by(() => { const c = Array(bins).fill(0); for (const v of free) { const i = Math.floor(((Math.log10(v) - lo) / (hi - lo)) * bins); if (i >= 0 && i < bins) c[i]++; } return c as number[]; });
  const W2 = 300, H2 = 210, L2 = 30, bot2 = H2 - 36;
  const xs2 = $derived(scale(lo, hi, L2, W2 - 10)), ys2 = $derived(scale(0, Math.max(1, ...cnt) * 1.15, bot2, 10)), bw = (W2 - 10 - L2) / bins;
</script>

<Plot id="kdeg" title="Global fit · k<sub>deg</sub>" sub="probe degradation, shared by every site · {nbad ? `<b style='color:var(--accent)'>${nbad} check${nbad > 1 ? 's' : ''} to look at</b>` : th && Object.values(th).flat().some(set) ? 'all checks pass' : 'no thresholds set (D4)'}" rows={groupsK.map((g) => ({ group: g.label, temperature_c: g.temperature_c, kdeg_per_s: g.kdeg_per_s, se: g.se }))}>
  <div class="mstrip">
    <div class="m7"><span class="faint">k<sub>deg</sub></span><b class="tabnum">{@html sciHtml(k.value_per_s)} <span style="font-size:12px;font-weight:400">s⁻¹</span></b><span class="faint">{#if Number.isFinite(k.se_per_s)}± {@html sciHtml(k.se_per_s)}{:else}no s.e.{/if} · t½ {halfLife(k.half_life_s)}</span></div>
    <div class="m7 {bad.ci ? 'bad' : ''}" use:tip={set(th?.ci_rel) ? `Warn above ± ${th!.ci_rel * 100} %` : "No threshold set"}><span class="faint">95 % CI</span>{#if Number.isFinite(rel)}<b class="tabnum">± {(rel * 100).toFixed(0)} %</b><span class="faint">{@html sciHtml(Math.max(k.ci95[0], 0))} – {@html sciHtml(k.ci95[1])}</span>{:else}<b class="tabnum">–</b><span class="faint">the global round gave no error for k<sub>deg</sub></span>{/if}</div>
    <div class="m7 {bad.cov ? 'bad' : ''}" use:tip={"Sites fitted with one k_deg: those of the chosen bases whose free fit reached the R² threshold. The strip below shows which."}><span class="faint">Sites in the global fit</span><b class="tabnum">{k.n_sites} / {k.n_sites_total}</b><span class="faint">{(cov * 100).toFixed(0)} % of sites</span></div>
    <div class="m7 {bad.chi ? 'bad' : ''}" use:tip={set(th?.chi2_red) ? `Warn above ${th!.chi2_red}` : "No threshold set"}><span class="faint">Reduced χ²</span><b class="tabnum">{Number.isFinite(k.chi2_red) ? k.chi2_red.toFixed(2) : "–"}</b><span class="faint">global round</span></div>
    <div class="m7 {bad.ref ? 'bad' : ''}" use:tip={`The same probe's degradation measured by NMR${kctx?.nmr_fit ? ` (${esc(kctx.nmr_fit.reference.label)})` : ""}, at this temperature.${set(th?.nmr_ratio[0]) ? ` Warn outside ${th!.nmr_ratio[0].toFixed(2)}–${th!.nmr_ratio[1].toFixed(2)}×.` : ""}`}><span class="faint">vs NMR</span><b class="tabnum">{Number.isFinite(k.nmr_ratio) ? `${k.nmr_ratio.toFixed(2)}×` : "–"}</b><span class="faint">{Number.isFinite(k.nmr_per_s) ? "" : "no NMR reference"}{#if Number.isFinite(k.nmr_per_s)}NMR at {temperature} °C: {@html sciHtml(k.nmr_per_s)}{/if}</span></div>
  </div>
  {#if k.flags.length}<div class="notice warn" style="margin:8px 0">{k.flags.join(" · ")}</div>{/if}
  {#if round1.length && used.size}<R2Strip sites={round1} {used} from={k.sites_used_from ?? null} bases={filt.bases} r2min={filt.r2} />{/if}
  <div class="kd2">
    <div>
      <h4>k<sub>deg</sub> across groups <span class="faint" style="font-weight:400">· this group <span style="color:var(--accent)">●</span> · other groups <span style="color:var(--s1)">●</span> · NMR □ and its fit - -</span></h4>
      {#if kctx}
        <svg viewBox="0 0 {W} {H}" width="100%" height={H} role="img" aria-label="k_deg against temperature">
          <YAxis {ys} ticks={decadeTicks(y0, y1)} x0={L - 4} x1={W - 12} log title="k_deg (s⁻¹)" />
          {#each [10, 20, 30, 40, 50, 60, 70, 80] as T (T)}<text x={xs(T)} y={bot + 16} text-anchor="middle" class="tabnum">{T}</text>{/each}
          <text x={(L + W) / 2} y={bot + 31} text-anchor="middle">temperature (°C)</text>
          <path d={line} fill="none" stroke="var(--ink-3)" stroke-width="1.5" stroke-dasharray="4 3" />
          {#each kctx.nmr as p, i (i)}
            <g use:tip={`<b>NMR</b> · ${p.temperature_c} °C<br>k ${sciHtml(p.k_per_s)} s⁻¹`}><rect x={xs(p.temperature_c) - 4} y={ys(Math.log10(p.k_per_s)) - 4} width="8" height="8" fill="var(--surface)" stroke="var(--ink-2)" stroke-width="1.5" /></g>
          {/each}
          {#each groupsK as g (g.group_id)}
            {@const me = g.group_id === groupId}
            <g use:tip={`<b>${esc(g.label)}</b> · ${g.temperature_c} °C<br>k<sub>deg</sub> ${sciHtml(g.kdeg_per_s)} s⁻¹ · ${(g.kdeg_per_s / nmrAt(g.temperature_c)).toFixed(2)}× NMR`}>
              <circle cx={xs(g.temperature_c)} cy={ys(Math.log10(g.kdeg_per_s))} r={me ? 6.5 : 4.5} fill={me ? "var(--accent)" : "var(--s1)"} stroke="var(--surface)" stroke-width="2" />
            </g>
          {/each}
        </svg>
        <div class="faint" style="font-size:11px">{#if kctx.nmr_fit}NMR reference: {kctx.nmr_fit.reference.label}{:else}No NMR Arrhenius fit for this probe and buffer yet: run a series fit on its NMR degradation reactions.{/if}</div>
      {:else}<div class="faint">Loading…</div>{/if}
    </div>
    <div>
      <h4>Is one k<sub>deg</sub> enough? <span class="faint" style="font-weight:400">· per-site values from the free round</span></h4>
      {#if free.length}
        <svg viewBox="0 0 {W2} {H2}" width="100%" height={H2} role="img" aria-label="Histogram of per-site k_deg">
          <line class="ax" x1={L2} x2={W2 - 10} y1={bot2} y2={bot2} />
          {#each cnt as c, i (i)}<rect x={L2 + i * bw + 1} y={ys2(c)} width={bw - 2} height={bot2 - ys2(c)} rx="2" fill="var(--seq-4)" opacity=".75" use:tip={`${c} sites`} />{/each}
          <line x1={xs2(Math.log10(k.value_per_s))} x2={xs2(Math.log10(k.value_per_s))} y1="6" y2={bot2} stroke="var(--accent)" stroke-width="2" />
          <text x={xs2(Math.log10(k.value_per_s)) + 4} y="16" font-size="10">global</text>
          {#each [-1, 0, 1] as dd (dd)}<text x={xs2(Math.log10(k.value_per_s) + dd)} y={bot2 + 16} text-anchor="middle" class="tabnum">{dd === 0 ? "global" : dd > 0 ? "×10" : "÷10"}</text>{/each}
          <text x={(L2 + W2) / 2} y={bot2 + 31} text-anchor="middle">free-round k_deg per site</text>
        </svg>
      {:else}<div class="faint">No free-round values for {groupLabel}.</div>{/if}
    </div>
  </div>
</Plot>
<div style="height:16px"></div>
