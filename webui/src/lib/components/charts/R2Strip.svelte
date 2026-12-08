<script lang="ts">
  /**
   * One row: each site's round-1 (free fit) R², coloured, with its site number and base under it; the sites the
   * global round fitted are outlined. As the residual grid below, but one row.
   */
  import type { TimecourseSite } from "../../api/types";
  import { esc, ntColor, ntName } from "../../format";
  import { tip } from "./tip";

  let { sites, used, from = null, bases = null, r2min = null }: {
    sites: TimecourseSite[]; used: Set<number>; from?: "fit" | "settings" | null; bases?: string[] | null; r2min?: number | null;
  } = $props();
  const CW = 16, CH = 22, TOP = 3, L = 4;
  const W = $derived(L * 2 + sites.length * CW);
  const H = TOP + CH + 14 + 30;
  // R² from 0 (light) to 1 (dark); a negative R² is 0, a missing one is hatched
  const fill = (r2: number) => `color-mix(in oklab, var(--seq-7) ${Math.round(Math.max(0, Math.min(1, r2)) * 100)}%, var(--seq-1))`;
  const ink = (r2: number) => (r2 > 0.55 ? "var(--surface)" : "var(--ink)");
  const why = (d: TimecourseSite) => {
    if (used.has(d.site)) return "in the global fit";
    if (bases?.length && !bases.includes(ntName(d.base).toUpperCase())) return `not in the global fit: base ${ntName(d.base)} not selected`;
    if (r2min != null && !(d.r2 >= r2min)) return `not in the global fit: R² below ${r2min}`;
    return Number.isFinite(d.r2) ? "not in the global fit" : "not in the global fit: no round-1 fit";
  };
  const nUsed = $derived(sites.filter((d) => used.has(d.site)).length);
</script>

<div class="r2strip">
  <div class="row between" style="margin-bottom:4px;gap:10px;flex-wrap:wrap">
    <div><b>Sites in the global fit</b> <span class="faint">each site's R² in the free round (round 1); outlined: fitted with one k<sub>deg</sub> ({nUsed} of {sites.length})</span></div>
    <div class="legend" style="font-size:11px"><span class="r2scale"><i style="background:{fill(0)}"></i>0<i class="grad"></i>1 R²</span><span><i class="r2used"></i>in the global fit</span></div>
  </div>
  <div style="overflow-x:auto">
    <svg width={W} height={H} role="img" aria-label="Round-1 R² per site; the sites in the global fit are outlined">
      {#each sites as d, i (d.site)}
        {@const x = L + i * CW}
        {@const on = used.has(d.site)}
        {@const ok = Number.isFinite(d.r2)}
        <g data-site={d.site} data-used={on} use:tip={`<b>${ntName(d.base)}${d.site}</b><br>round-1 R² ${ok ? d.r2.toFixed(3) : "–"}<br>${esc(why(d))}`}>
          <rect x={x + 1} y={TOP} width={CW - 2} height={CH} rx="2" fill={ok ? fill(d.r2) : "var(--surface-2)"} opacity={on ? 1 : 0.55} />
          {#if !ok}<line x1={x + 3} y1={TOP + CH - 2} x2={x + CW - 3} y2={TOP + 2} stroke="var(--ink-3)" stroke-width="1" />{/if}
          {#if on}<rect class="used" x={x + 0.5} y={TOP - 0.5} width={CW - 1} height={CH + 1} rx="3" fill="none" stroke="var(--accent)" stroke-width="2" />{/if}
          {#if ok && CW >= 16}<text x={x + CW / 2} y={TOP + CH / 2 + 3} text-anchor="middle" style="font:7.5px var(--mono);fill:{ink(d.r2)};opacity:{on ? 1 : 0.7}">{(Math.max(0, d.r2) * 100).toFixed(0)}</text>{/if}
          <text x={x + CW / 2} y={TOP + CH + 11} text-anchor="middle" style="font:600 9px var(--mono);fill:{ntColor(d.base)}">{ntName(d.base)}</text>
          <text x={x + CW / 2 + 3} y={TOP + CH + 16} text-anchor="end" transform="rotate(-90 {x + CW / 2 + 3} {TOP + CH + 16})" class="tabnum" style="font-size:8.5px;fill:{on ? 'var(--ink)' : 'var(--ink-3)'}">{d.site}</text>
        </g>
      {/each}
    </svg>
  </div>
  {#if from === "settings"}<div class="faint" style="font-size:11px;margin-top:2px">This fit is from before nerd recorded its global sites: they are worked out from its settings{bases?.length ? ` (bases ${bases.join(", ")}` : " ("}{r2min != null ? `${bases?.length ? ", " : ""}R² ≥ ${r2min})` : bases?.length ? ")" : "all bases)"}.</div>{/if}
</div>
