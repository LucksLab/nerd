<script lang="ts">
  /** Mutation count run table: one row per sequencing sample, grouped by reaction group. */
  import { kilo, pct } from "../format";
  import { nodeUrl, tabUrl, type Node } from "../nodes";
  import { go, route } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { proj, runningOn, stageOn, summaryOf, versionsOf } from "../stores/experiment.svelte";
  import { stageShort, stageWord } from "../stages";
  import { vlabel } from "../stores/session.svelte";
  import { toggleIn, ui } from "../stores/ui.svelte";
  import Mark from "../components/Mark.svelte";
  import RunTable from "../components/RunTable.svelte";
  import ScopeNote from "../components/ScopeNote.svelte";
  import SelectAll from "../components/SelectAll.svelte";

  const sc = $derived(ctx.scope);
  const groups = $derived.by(() => {
    const ix = proj.ix!;
    if (!sc) return ix.groups;
    if (sc.level === "group") return [sc];
    if (sc.level === "reaction") return [sc.parent!];
    if (sc.level === "series") return sc.children;
    return ix.groups;
  });
  const f = $derived(route.q.f || "all");
  const rows = $derived.by(() => {
    const counts = { notrun: 0, attention: 0 };
    // keys: the rows shown (under the filter), which the group's checkbox selects
    const out: { g: Node; lines: { n: Node; key: string; seq: string }[]; keys: string[]; total: number }[] = [];
    for (const g of groups) {
      const lines: { n: Node; key: string; seq: string }[] = [], keys: string[] = [];
      let total = 0;
      for (const n of g.children) for (const s of n.rx!.samples) {
        const k = `reaction/${n.key}${s.key === "1" ? "" : "#" + s.key}`;
        total++;
        const r = summaryOf(s.latest_result), run = runningOn(s.id);
        if (!r && !run) counts.notrun++;
        if (r && r.qc.status !== "completed") counts.attention++;
        if (f === "notrun" && (r || run)) continue;
        if (f === "attention" && !(r && r.qc.status !== "completed")) continue;
        lines.push({ n, key: k, seq: s.key });
        keys.push(k);
      }
      if (lines.length) out.push({ g, lines, keys, total });
    }
    return { out, counts };
  });
  const sel = (k: string) => ui.selection.includes(k);
  function selMany(ks: string[]) { const all = ks.every(sel); ui.selection = all ? ui.selection.filter((k) => !ks.includes(k)) : [...new Set([...ui.selection, ...ks])]; }
  function rowClick(e: MouseEvent, href: string) { if (!(e.target as HTMLElement).closest("input,a,button,select")) go(href); }
</script>

<h1>Mutation count</h1>
<div class="muted" style="margin-bottom:12px;max-width:760px">Aligns each sequencing sample's reads to the construct and counts the mutations at every site, giving a modification rate per nucleotide<ScopeNote {sc} experiment={proj.id} tab="count" /></div>
<p class="howto7">Select sequencing samples, then <b>Run</b> to count them. Click a row to check its alignment, depth and profile, then accept or drop it.</p>
<RunTable counts={rows.counts} />
<div class="tablewrap">
  <table class="t ptab">
    <thead><tr><th class="ck"><SelectAll keys={rows.out.flatMap((o) => o.keys)} label="Select every sequencing sample shown" /></th><th>Reaction</th><th>Sequencing sample</th><th>Result</th><th>Median depth</th><th>Median mut. rate</th><th>QC</th></tr></thead>
    <tbody>
      {#each rows.out as { g, lines, keys, total } (g.id)}
        <tr class="grp">
          <td class="ck"><input type="checkbox" checked={keys.every(sel)} onchange={() => selMany(keys)} title="Select all in {g.name}" /></td>
          <td colspan="6"><a href={tabUrl(proj.id, "count", g)}><b class="mono">{g.name}</b></a> <span class="faint">{g.sub} · {g.children.length} reactions · {total} sequencing samples</span></td>
        </tr>
        {#each lines as { n, key, seq } (key)}
          {@const s = n.rx!.samples.find((x) => x.key === seq)!}
          {@const r = summaryOf(s.latest_result)}
          {@const vs = versionsOf(s.id, "mut_count")}
          {@const run = runningOn(s.id)}
          {@const st = stageOn(s.id)}
          {@const href = nodeUrl(n, seq === "1" ? {} : { seq })}
          <tr class="click" onclick={(e) => rowClick(e, href)}>
            <td class="ck"><input type="checkbox" checked={sel(key)} onchange={() => (ui.selection = toggleIn(ui.selection, key))} aria-label="Select {n.short} #{seq}" /></td>
            <td><a href={href} class="mono" style="color:inherit">{n.short}</a> <span class="faint">{n.sub}</span></td>
            <td>#{seq} <span class="faint">{s.run.date} · {s.run.sequencer}{s.topup ? " · top-up" : ""}</span></td>
            <td>{#if run && st}<span data-stage={st.stage} title={stageWord(st, run)}><Mark s={st.stage === "failed" ? "failed" : st.stage === "queued" ? "queued" : st.stage === "done" ? "completed" : "running"} /> <span class="faint">{stageShort(st)}</span></span>{:else if run}<Mark s={run.state} /> <span class="faint">{run.state === "queued" ? "queued" : run.state === "awaiting" ? "collecting" : "running"}</span>{:else if r}<Mark s={r.qc.status} /> {vlabel(r)}{#if vs.length > 1} <span class="faint">+{vs.length - 1}</span>{/if}{:else}<span class="faint">not run</span>{/if}</td>
            <td class="tabnum">{r?.metrics ? Math.round(r.metrics.median_depth).toLocaleString() : ""}</td>
            <td class="tabnum">{r?.metrics ? pct(r.metrics.median_mutation_rate * 100, 2) : ""}</td>
            <td>
              {#if r}{#if r.qc.status === "completed"}<span class="faint">passed</span>{:else}{#each r.qc.checks.filter((c) => c.level !== "ok") as c (c.name)}<Mark s="completed_with_warnings" /> {c.name} <b class="tabnum">{typeof c.value === "number" && c.value > 1000 ? kilo(c.value) : c.value}</b> {/each}{/if}{/if}
              {#if s.dropped} <span class="tag drop7" title="dropped from fits">✕ {s.dropped.reason}</span>{:else if r?.accepted && r.qc.status !== "completed"} <span class="tag ok7">kept</span>{/if}
            </td>
          </tr>
        {/each}
      {:else}
        <tr><td colspan="7"><div class="empty" style="margin:12px">Nothing here. <a href={tabUrl(proj.id, "count", sc)}>Show all</a></div></td></tr>
      {/each}
    </tbody>
  </table>
</div>
