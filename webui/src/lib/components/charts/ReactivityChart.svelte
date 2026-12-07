<script lang="ts">
  /** Modification rate per nucleotide: bars coloured by base, untreated as a tick, or A/B side by side. */
  import type { Reactivity } from "../../api/types";
  import { nice, ntColor, ntName, scale } from "../../format";
  import { route, setQ } from "../../router.svelte";
  import Plot from "./Plot.svelte";
  import YAxis from "./YAxis.svelte";
  import { tip } from "./tip";

  let { r, untreated = null, cmp = null, label = "", cmpLabel = "", construct = "4U_wt" }: { r: Reactivity; untreated?: Reactivity | null; cmp?: Reactivity | null; label?: string; cmpLabel?: string; construct?: string } = $props();
  const hide = $derived(new Set((route.q.hide ?? "").split(",").filter(Boolean)));
  const zoom = $derived(+(route.q.zoom || 1));
  const diff = $derived(!!cmp && route.q.cmpmode === "diff");
  const n = $derived(r.site.length);
  const bw = $derived(9 * zoom), gap = $derived(Math.max(1, Math.round(bw * 0.18)));
  const W = $derived(60 + n * bw + 20), H = 260, top = 14, bot = H - 44;
  const vals = $derived(diff && cmp ? r.modrate.map((v, i) => v - cmp!.modrate[i]) : r.modrate);
  const max = $derived(Math.max(...[...vals.map(Math.abs), ...(untreated?.modrate ?? [0]), ...(cmp && !diff ? cmp.modrate : [0])].filter(Number.isFinite), 0) * 1.08 || 1);
  const ys = $derived(diff ? scale(-max, max, bot, top) : scale(0, max, bot, top));
  const base = $derived(ys(0));
  const ticks = $derived(diff ? nice(-max, max, 4) : nice(0, max, 4));
  const rw = $derived(cmp && !diff ? (bw - gap) / 2 : bw - gap);
  const regionX = $derived(60 + Math.max(0, r.site.indexOf(1)) * bw);
  function bar(x: number, v: number, w: number) {
    if (!Number.isFinite(v)) return ""; // a site with no value (masked or too shallow)
    const h = Math.abs(ys(v) - base), up = v >= 0, hh = Math.max(h - 2, 0);
    return `M${x},${base} v${up ? -hh : hh} q0,${up ? -2 : 2} 2,${up ? -2 : 2} h${Math.max(w - 4, 0)} q2,0 2,${up ? 2 : -2} v${up ? hh : -hh} z`;
  }
  const tipOf = (i: number) => `<b>${ntName(r.base[i])}${r.site[i]}</b><br>${diff ? "difference" : "reactivity"} ${vals[i].toFixed(4)}<br>depth ${r.depth[i].toLocaleString()}${untreated ? `<br>untreated ${untreated.modrate[i].toFixed(4)}` : ""}${cmp ? `<br>B: ${cmp.modrate[i].toFixed(4)}` : ""}`;
  function toggleBase(b: string) { const s = new Set(hide); if (s.has(b)) s.delete(b); else s.add(b); setQ({ hide: [...s].join(",") }); }
  const rows = $derived(r.site.map((s, i) => ({ site: s, base: r.base[i], modrate: r.modrate[i], depth: r.depth[i], ...(untreated ? { untreated: untreated.modrate[i] } : {}) })));
</script>

<Plot id="reactivity" title="Reactivity along the sequence" sub="{construct} · {n} nt · modification rate per nucleotide" {rows} sql="SELECT * FROM v_mut_count WHERE result_id = '…'">
  {#snippet extra()}
    <div class="seg" style="margin-left:8px">{#each [1, 2, 4] as z (z)}<button class={zoom === z ? "on" : ""} onclick={() => setQ({ zoom: z === 1 ? "" : z })}>{z}×</button>{/each}</div>
    {#if cmp}<div class="seg" style="margin-left:6px"><button class={!diff ? "on" : ""} onclick={() => setQ({ cmpmode: "" })}>overlay</button><button class={diff ? "on" : ""} onclick={() => setQ({ cmpmode: "diff" })}>difference</button></div>{/if}
  {/snippet}
  <div class="legend" style="margin-bottom:6px">
    {#if cmp}
      {#if diff}<span style="--c:var(--s1)">{label} higher</span><span style="--c:var(--fail)">{cmpLabel} higher</span>
      {:else}<span style="--c:var(--s1)">{label}</span><span style="--c:var(--s2)">{cmpLabel}</span>{/if}
    {:else}
      {#each ["A", "C", "G", "U"] as b (b)}<button class="caret-btn {hide.has(b) ? 'off' : ''}" style="--c:var(--nt-{b})" onclick={() => toggleBase(b)} title="Click to show or hide {b}"><span style="--c:var(--nt-{b})">{b}</span></button>{/each}
      {#if untreated}<span class="line" style="--c:var(--ink)">untreated (−)</span>{/if}
    {/if}
  </div>
  <div class="scroll">
    <svg width={W} height={H} role="img" aria-label="Reactivity per nucleotide">
      <YAxis {ys} {ticks} x0={56} x1={W - 10} fmt={(v) => v.toFixed(2)} />
      <line class="ax" x1="56" x2={W - 10} y1={base} y2={base} />
      <line x1={regionX - 2} x2={regionX - 2} y1={top} y2={bot + 30} stroke="var(--line-2)" stroke-dasharray="3 3" /><text x={regionX + 2} y={top + 8}>site 1 · {construct}</text>
      {#each r.site as site, i (i)}
        {@const b = r.base[i]}
        {@const x = 60 + i * bw}
        {@const dim = hide.has(ntName(b))}
        <g use:tip={tipOf(i)}>
          <rect {x} y={top} width={bw} height={bot - top} fill="transparent" />
          {#if !dim}
            <path d={bar(x, vals[i], rw)} fill={diff ? (vals[i] >= 0 ? "var(--s1)" : "var(--fail)") : cmp ? "var(--s1)" : ntColor(b)} />
            {#if cmp && !diff}<path d={bar(x + rw, cmp.modrate[i], rw)} fill="var(--s2)" />{/if}
            {#if untreated && !cmp && Number.isFinite(untreated.modrate[i])}<line x1={x - 1} x2={x + bw - gap + 1} y1={ys(untreated.modrate[i])} y2={ys(untreated.modrate[i])} stroke="var(--ink)" stroke-width="2" />{/if}
          {/if}
        </g>
        <text x={x + (bw - gap) / 2} y={bot + 13} text-anchor="middle" style="font:{zoom >= 2 ? 11 : 8}px var(--mono);fill:{ntColor(b)}">{ntName(b)}</text>
        {#if site % 10 === 0 || site === 1}<text x={x + (bw - gap) / 2} y={bot + 28} text-anchor="middle" class="tabnum">{site}</text>{/if}
      {/each}
    </svg>
  </div>
</Plot>
