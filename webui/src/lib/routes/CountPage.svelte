<script lang="ts">
  /** A sequencing sample's mut count: alignment first, then depth and profile. */
  import type { MutCountPayload, Result } from "../api/types";
  import { kilo, pct } from "../format";
  import { route, setQ } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { fullResult, proj, versionsOf } from "../stores/experiment.svelte";
  import { vlabel } from "../stores/session.svelte";
  import { ui } from "../stores/ui.svelte";
  import LogModal from "../components/LogModal.svelte";
  import Mark from "../components/Mark.svelte";
  import ResultShell from "../components/ResultShell.svelte";
  import VerdictBar from "../components/VerdictBar.svelte";
  import DepthChart from "../components/charts/DepthChart.svelte";
  import Plot from "../components/charts/Plot.svelte";
  import ReactivityChart from "../components/charts/ReactivityChart.svelte";
  import MutHistChart from "../components/charts/MutHistChart.svelte";

  const node = $derived(ctx.scope!);
  const seqs = $derived(node.rx!.samples);
  const seqKey = $derived(seqs.length > 1 && route.q.seq === "2" ? "2" : "1");
  const sample = $derived(seqs.find((s) => s.key === seqKey)!);
  const versions = $derived(versionsOf(sample.id, "mut_count"));
  const cur = $derived(versions.find((r) => route.q.r && r.id.endsWith(route.q.r)) ?? versions[0] ?? null);
  let full = $state<Result<MutCountPayload> | null>(null);
  let untreated = $state<Result<MutCountPayload> | null>(null);
  $effect(() => { const id = cur?.id; full = null; if (id) fullResult(id).then((r) => { if (cur?.id === id) full = r as Result<MutCountPayload>; }); });
  const un = $derived(node.parent?.children.find((c) => !c.rx!.treated && c !== node) ?? null);
  $effect(() => { const id = un?.rx!.samples[0].latest_result; untreated = null; if (id) fullResult(id).then((r) => (untreated = r as Result<MutCountPayload>)); });
  const m = $derived(cur?.metrics ?? full?.payload.metrics ?? null);
  const warnOf = (name: string) => cur?.qc.checks.find((c) => c.name === name)?.warn ?? null;
  const isBad = (name: string, v: number) => { const w = warnOf(name); return w !== null && v < w; };
</script>

<ResultShell {node} {versions} {cur} subject={sample.id} {seqKey}>
  <div class="seqs">
    <span class="faint">Sequencing sample{seqs.length > 1 ? "s" : ""}</span>
    {#each seqs as x (x.id)}
      {@const r0 = versionsOf(x.id, "mut_count")[0]}
      <button class="seqb {x.key === seqKey ? 'on' : ''}" disabled={seqs.length < 2} onclick={() => setQ({ seq: x.key === "1" ? "" : x.key, r: "" })}><b>#{x.key}</b> <span class="faint">{x.run.date} · {x.run.sequencer}</span> {#if r0}<Mark s={r0.qc.status} /> <span>{vlabel(r0)}</span>{:else}<span class="faint">no mut count</span>{/if}</button>
    {/each}
  </div>
  {#if !cur}
    <div class="empty">
      <div class="big">∅</div>
      {#if seqKey === "2"}No mut count on sequencing sample #2 yet ({sample.topup ? "top-up run " : ""}{sample.run.name.slice(0, 6)}).<br /><span class="faint">The {node.parent?.name} group fit uses sample #1.</span>
      {:else}No mut count for {node.name} yet.{/if}
      <br /><br /><button class="btn primary" onclick={() => setQ({ run: "mut_count", on: `reaction/${node.key}${seqKey === "1" ? "" : "#" + seqKey}` })}>Run mutation count{seqKey === "2" ? " on #2" : ""}…</button>
    </div>
  {:else}
    <VerdictBar {node} {cur} {seqKey} />
    {#if m}
      <div class="mstrip">
        <div class="m7"><span class="faint">Read pairs</span><b class="tabnum">{kilo(m.read_pairs)}</b><span class="faint">in the FASTQ pair</span></div>
        <div class="m7 {isBad('merged_pct', m.merged_pct) ? 'bad' : ''}"><span class="faint">Merged</span><b class="tabnum">{pct(m.merged_pct)}</b><span class="faint">{kilo(m.read_pairs - m.not_merged)} reads</span></div>
        <div class="m7 {isBad('aligned_pct', m.aligned_pct) ? 'bad' : ''}"><span class="faint">Aligned</span><b class="tabnum">{pct(m.aligned_pct)}</b><span class="faint">{kilo(((m.read_pairs - m.not_merged) * m.aligned_pct) / 100)} reads</span></div>
        <div class="m7 {isBad('median_depth', m.median_depth) ? 'bad' : ''}"><span class="faint">Median depth</span><b class="tabnum">{Math.round(m.median_depth).toLocaleString()}</b><span class="faint">reads per site</span></div>
        <div class="m7"><span class="faint">Median mut. rate</span><b class="tabnum">{pct(m.median_mutation_rate * 100, 2)}</b><span class="faint">{node.rx!.treated ? "treated sample" : "untreated sample"}</span></div>
      </div>
      {@const merged = m.read_pairs - m.not_merged}
      {@const aligned = (merged * m.aligned_pct) / 100}
      <div style="margin-bottom:16px">
        <Plot id="align" title="Alignment" sub="reads kept at each stage, from the run log" rows={[{ stage: "read pairs", reads: m.read_pairs }, { stage: "merged", reads: merged }, { stage: "aligned", reads: Math.round(aligned) }, { stage: "counted", reads: m.counted_reads }]}>
          {#snippet extra()}<button class="btn ghost sm" style="margin-left:8px" onclick={() => (ui.logFor = cur!.id)}>Open the log</button>{/snippet}
          <div class="al3">
            <div class="funnel">
              {#each [["Read pairs", m.read_pairs, "100 %", false], ["Merged", merged, pct(m.merged_pct), isBad("merged_pct", m.merged_pct)], ["Aligned", aligned, pct(m.aligned_pct) + " of merged", isBad("aligned_pct", m.aligned_pct)], ["Counted", m.counted_reads, pct((m.counted_reads / Math.max(1, aligned)) * 100) + " of aligned", false]].filter((x) => Number.isFinite(x[1])) as [l, v, note, bad] (l)}
                <div class="fn"><span>{l}</span><div class="fb"><i style="width:{((v as number) / m.read_pairs) * 100}%" class={bad ? "bad" : ""}></i></div><span class="tabnum"><b>{kilo(v as number)}</b> <span class="faint">{note}</span></span></div>
              {/each}
            </div>
            <div><h4>Read merging</h4><table class="t kv"><tbody>
              <tr><td class="muted">merged</td><td class="tabnum">{pct(m.merged_pct)}</td></tr><tr><td class="muted">mean merged length</td><td class="tabnum">{m.merged_mean_len} nt</td></tr>
              <tr><td class="muted">too short to merge</td><td class="tabnum">{m.too_short} %</td></tr><tr><td class="muted">not merged</td><td class="tabnum">{kilo(m.not_merged)} pairs</td></tr>
            </tbody></table></div>
            <div><h4>Alignment</h4><table class="t kv"><tbody>
              <tr><td class="muted">overall alignment rate</td><td class="tabnum">{pct(m.aligned_pct)}</td></tr><tr><td class="muted">aligned once</td><td class="tabnum">{pct(m.aligned_once_pct)}</td></tr>
              <tr><td class="muted">aligned more than once</td><td class="tabnum">{pct(m.aligned_multi_pct)}</td></tr><tr><td class="muted">not aligned</td><td class="tabnum">{pct(m.not_aligned_pct)}</td></tr>
            </tbody></table></div>
          </div>
        </Plot>
      </div>
    {/if}
    {#if full}
      <div style="margin-bottom:16px"><DepthChart r={full.payload.reactivity} warn={warnOf("median_depth")} /></div>
      <ReactivityChart r={full.payload.reactivity} untreated={untreated?.payload.reactivity ?? null} />
      {#if full.payload.histograms && Object.keys(full.payload.histograms).length}<div style="margin-top:16px"><MutHistChart h={full.payload.histograms} /></div>{/if}
    {:else}<div class="loading">Loading the profile…</div>{/if}
  {/if}
</ResultShell>
<LogModal />
