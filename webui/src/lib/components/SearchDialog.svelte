<script lang="ts">
  /** `/`: search reactions, groups and experiments by name or condition; words combine. */
  import { fmtTime } from "../format";
  import { nodeUrl, tabUrl, type Index } from "../nodes";
  import { go } from "../router.svelte";
  import { defaultTab } from "../stores/ctx.svelte";
  import { lab, loadLab } from "../stores/lab.svelte";
  import { proj } from "../stores/experiment.svelte";
  import { person, session } from "../stores/session.svelte";
  import { ui } from "../stores/ui.svelte";

  let sq = $state(""), si = $state(0), input = $state<HTMLInputElement | null>(null);
  $effect(() => { if (ui.search) { sq = ""; si = 0; loadLab(); queueMicrotask(() => input?.focus()); } });

  interface Hit { kind: string; label: string; sub: string; href: string; text: string }
  const index = $derived.by(() => {
    void lab.loaded;
    const out: Hit[] = [];
    for (const x of session.experiments) {
      out.push({ kind: "Experiment", label: x.name, sub: x.title, href: `#/p/${x.id}/${defaultTab(x.id)}`, text: `${x.name} ${x.title} ${person(x.owner).netid}` });
      const ix: Index | undefined = x.id === proj.id && proj.ix ? proj.ix : lab.ix[x.id];
      if (!ix) continue;
      for (const g of ix.groups) out.push({ kind: "Reaction group", label: g.name, sub: `${x.name} · ${g.sub}`, href: tabUrl(x.id, "group", g), text: `${g.name} ${x.id} ${g.sub} DMS` });
      for (const n of ix.reactions) {
        const r = n.rx!;
        out.push({ kind: "Reaction", label: n.name, sub: `${x.name} › ${n.parent?.name} · ${r.temperature_c} °C · DMS · ${r.treated ? fmtTime(r.reaction_time_s) : "untreated"}`, href: nodeUrl(n), text: `${n.name} ${n.parent?.name} ${r.temperature_c} °C ${r.temperature_c}c DMS ${n.sub} ${r.treated ? "treated" : "untreated"} ${x.id}` });
      }
      for (const n of ix.nmrs) out.push({ kind: "NMR reaction", label: n.short, sub: `${x.name} · ${n.x!.substrate ?? ""}`, href: nodeUrl(n), text: `${n.short} ${n.x!.temperature_c} °C ${n.x!.reaction_type === "deg" ? "degradation" : "adduction"} ${n.x!.substrate ?? ""} ${x.id} nmr` });
    }
    return out;
  });
  const hits = $derived.by(() => {
    const words = sq.toLowerCase().split(/\s+/).filter(Boolean);
    return words.length ? index.filter((it) => words.every((w) => it.text.toLowerCase().includes(w))).slice(0, 40) : [];
  });
  function key(e: KeyboardEvent) {
    if (e.key === "Escape") { ui.search = false; e.stopPropagation(); }
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); si = Math.max(0, Math.min(hits.length - 1, si + (e.key === "ArrowDown" ? 1 : -1))); }
    else if (e.key === "Enter" && hits[si]) { go(hits[si].href); ui.search = false; }
  }
  const EX = ["25 °C", "DMS untreated", "049", "37_4", "degradation 45"];
</script>

{#if ui.search}
  <div id="search" class="open" role="presentation" onclick={(e) => { if (e.target === e.currentTarget) ui.search = false; }}>
    <div class="sbox" role="dialog" aria-label="Search">
      <div class="sin"><span class="faint">⌕</span><input bind:this={input} bind:value={sq} oninput={() => (si = 0)} onkeydown={key} placeholder="Search reactions, groups, experiments… try 25 °C, DMS, 049, untreated" autocomplete="off" aria-label="Search" /><kbd>esc</kbd></div>
      <div class="sres">
        {#if !sq.trim()}
          <div class="faint" style="padding:14px 16px;line-height:1.9">Search by name or by condition. Words combine:<br />
            {#each EX as s (s)}<button class="fchip" onclick={() => { sq = s; input?.focus(); }}>{s}</button> {/each}</div>
        {:else if !hits.length}
          <div class="faint" style="padding:18px">Nothing matches “{sq}”.</div>
        {:else}
          {#each hits as it, i (it.href + i)}
            {#if i === 0 || hits[i - 1].kind !== it.kind}<div class="sh2">{it.kind}s</div>{/if}
            <a href={it.href} class="sr {i === si ? 'on' : ''}" onclick={() => (ui.search = false)}><span class="mono ellip">{it.label}</span><span class="faint ellip">{it.sub}</span></a>
          {/each}
        {/if}
      </div>
    </div>
  </div>
{/if}
