<script lang="ts">
  /**
   * A result page's frame: back link, title, version menu, the page's content,
   * the film strip of siblings, and the right panel's "This result" section.
   */
  import type { Snippet } from "svelte";
  import type { Result, ResultSummary } from "../api/types";
  import { ago, sid6, STEPNAME } from "../format";
  import { LEVEL_NAME, nodeUrl, siblingsOf, tabUrl, type Node } from "../nodes";
  import { go, setQ } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { keys } from "../stores/keys.svelte";
  import { panel } from "../stores/panel.svelte";
  import { acceptedOf, fullResult, proj, summaryOf } from "../stores/experiment.svelte";
  import { meId, netid, nowMs, person, vlabel } from "../stores/session.svelte";
  import Mark from "./Mark.svelte";
  import Spark from "./charts/Spark.svelte";
  import TicTac from "./TicTac.svelte";

  let { node, versions, cur, subject, seqKey = "1", children }: { node: Node; versions: ResultSummary[]; cur: ResultSummary | null; subject: string; seqKey?: string; children: Snippet } = $props();
  const sibs = $derived(proj.ix ? siblingsOf(proj.ix, node) : [node]);
  const up = $derived(ctx.module === "count" ? node.parent : null);
  const tabName = $derived(({ count: "Mutation count", group: "Group fit", series: "Series fit", reaction: "Reaction fit" } as Record<string, string>)[ctx.module] ?? "");
  let vmenu = $state(false);
  const byOwner = $derived.by(() => { const m = new Map<string, ResultSummary[]>(); for (const r of versions) (m.get(r.owner) ?? m.set(r.owner, []).get(r.owner)!).push(r); return [...m.entries()]; });
  const acc = $derived(acceptedOf(subject, cur?.step));
  const step = $derived(node.step);

  // film strip sparks: each sibling's latest result
  let sparks = $state<Record<string, number[]>>({});
  $effect(() => {
    for (const s of sibs) {
      const id = s.latest;
      if (!id || sparks[id]) continue;
      fullResult(id).then((r: Result) => {
        const p = r.payload as any;
        const v = p.reactivity ? p.reactivity.modrate.slice(19) : p.sites ? p.sites.map((d: any) => (d.log_kobs !== undefined ? d.log_kobs + 16 : d.tm_c ?? d.activation_energy_kcal_per_mol ?? 0)) : p.trace ? p.trace.fraction : [];
        sparks = { ...sparks, [id]: v };
      }).catch(() => {});
    }
  });
  const i = $derived(sibs.findIndex((s) => s.id === node.id));
  $effect(() => {
    keys.prev = i > 0 ? () => go(nodeUrl(sibs[i - 1])) : null;
    keys.next = i >= 0 && i < sibs.length - 1 ? () => go(nodeUrl(sibs[i + 1])) : null;
    return () => { keys.prev = null; keys.next = null; };
  });
  $effect(() => { panel.details = cur ? details : null; return () => { panel.details = null; }; });
  const kidLabel = (c: Node) => (c.level === "reaction" ? `${c.short} · ${c.sub}` : `${c.name} · ${c.sub}`);
  const flat = (s: Record<string, unknown>) => Object.entries(s).flatMap(([k, v]) => (v && typeof v === "object" && !Array.isArray(v) ? Object.entries(v as Record<string, unknown>) : [[k, v]]));
  const show = (v: unknown) => (Array.isArray(v) ? v.join(", ") : String(v ?? ""));
</script>

<div class="rv">
  <section class="rv-main">
    <div class="rv-head">
      <a class="back" href={up ? tabUrl(proj.id, ctx.module, up) : `#/p/${proj.id}/${ctx.module}`}>← {tabName} · {up ? up.name : "whole experiment"}</a>
      <div class="row between" style="margin-top:4px">
        <div class="row" style="gap:10px"><h1>{node.level === "nmr" ? node.short : node.name}</h1><span class="tag">{STEPNAME[step]}</span><span class="faint">{LEVEL_NAME[node.level]}{node.sub ? " · " + node.sub : ""}</span></div>
        {#if cur}
          <div class="row" style="gap:8px;position:relative">
            <button class="btn vbtn" onclick={() => (vmenu = !vmenu)}>{vlabel(cur)}{#if versions.length > 1} <span class="faint">of {versions.length}</span> ▾{/if}</button><Mark s={cur.qc.status} />
            {#if vmenu}
              <div class="vmenu">
                {#each byOwner as [o, list] (o)}
                  <div class="faint" style="font-size:11px;padding:6px 10px 2px">{person(o).name}</div>
                  {#each list as r (r.id)}
                    <div class="vrow {r.id === cur.id ? 'on' : ''}">
                      <a href="#top" onclick={(e) => { e.preventDefault(); vmenu = false; setQ({ r: r.id === versions[0].id ? "" : sid6(r.id) }); }}>v{r.version}{#if r.id === versions[0].id} <span class="faint">most recent</span>{/if}</a>
                      <Mark s={r.qc.status} />
                      {#if r.id === cur.id}<span class="faint" style="font-size:11px;width:66px;text-align:center">viewing</span>{:else}<span style="width:66px"></span>{/if}
                      {#if acc?.id === r.id}<span class="tag ok7">accepted</span>{/if}
                    </div>
                  {/each}
                {/each}
                <div class="vfoot faint" style="font-size:11px">To compare results, accept them and use Interpret.</div>
              </div>
            {/if}
          </div>
        {/if}
      </div>
    </div>
    <div class="pane" style="padding-top:12px;flex:1">{@render children()}</div>
    {#if sibs.length > 1}
      <div class="film">
        {#each sibs as s (s.id)}
          <a href={nodeUrl(s)} class={s === node ? "on" : ""}>
            <span class="lbl ellip">{s.level === "reaction" ? s.short : s.level === "series" ? s.name.replace(/^4U_wt · pH6.5_A · /, "") : s.level === "nmr" ? s.name : s.name}</span>
            <span class="fl"><TicTac segs={[s.level === "reaction" ? s.progress.mut_count : s.level === "group" ? s.progress.timecourse : s.level === "nmr" ? s.progress.nmr_kinetic_fit : s.progress.tempgrad]} names={[STEPNAME[s.step]]} /></span>
            <div class="faint" style="font-size:11px">{s.sub}</div>
            {#if s.latest && sparks[s.latest]}<Spark vals={sparks[s.latest]} />{:else}<div style="height:22px"></div>{/if}
          </a>
        {/each}
      </div>
    {/if}
  </section>
</div>

{#snippet details()}
  {#if cur}
    <section>
      <h4>Made from</h4>
      {#if node.level === "reaction"}
        {@const s = node.rx!.samples.find((x) => x.key === seqKey) ?? node.rx!.samples[0]}
        <div class="faint">FASTQ pair · {s.run.name.slice(0, 22)}… · <span class="mono">{s.r1.split("/").pop()}</span></div>
      {:else if node.level === "nmr"}
        <div class="faint">NMR reaction · {proj.inputs?.nmr_reactions.find((x) => x.id === node.id)?.nmr_machine ?? ""}</div>
      {:else}
        <div class="faint" style="font-size:12px;margin-bottom:4px">{node.children.length} {LEVEL_NAME[node.children[0]?.level ?? "reaction"]}s, the results this version uses</div>
        <div class="kids">
          {#each node.children as c (c.id)}
            {@const used = cur.uses.find((u) => c.level === "reaction" ? c.rx!.samples.some((s) => summaryOf(u.id)?.subject.id === s.id) : summaryOf(u.id)?.subject.id === c.id)}
            <a href={nodeUrl(c)} class="kid"><TicTac segs={[c.level === "reaction" ? c.progress.mut_count : c.level === "nmr" ? c.progress.nmr_kinetic_fit : c.progress.timecourse]} names={[STEPNAME[c.step]]} /><span class="{c.level === 'reaction' ? 'mono' : ''} ellip">{kidLabel(c)}</span><span class="faint">{used ? vlabel(summaryOf(used.id)!) : c.level === "reaction" && c.rx!.treated !== undefined && !used ? "left out" : ""}</span></a>
          {/each}
        </div>
      {/if}
    </section>
    <section>
      <h4>Used by</h4>
      {#if node.parent?.latest}{@const pr = summaryOf(node.parent.latest)}<a href={nodeUrl(node.parent)}>{STEPNAME[node.parent.step]} · {node.parent.name}{pr ? " · " + vlabel(pr) : ""}</a>
      {:else if node.parent}<span class="faint">no {STEPNAME[node.parent.step].toLowerCase()} on {node.parent.name} yet</span>
      {:else}<span class="faint">top level</span>{/if}
    </section>
    <section>
      <h4>QC</h4>
      {#if cur.qc.status === "completed"}<span class="muted"><Mark s="completed" /> passed{cur.qc.checks.length ? ` · ${cur.qc.checks.length} checks` : ""}</span>
      {:else}{#each cur.qc.checks as c (c.name)}<div><Mark s={c.level === "ok" ? "completed" : "completed_with_warnings"} /> {c.name} <b class="tabnum">{c.value}</b>{#if c.warn !== undefined} <span class="faint">warn at {c.warn}</span>{/if}</div>{/each}{/if}
    </section>
    <details>
      <summary>Settings and details</summary>
      <table class="t" style="margin-top:6px"><tbody>
        {#each flat(cur.settings) as [k, v] (k)}<tr><td class="muted">{k}</td><td class="mono ellip" style="max-width:140px" title={show(v)}>{show(v)}</td></tr>{/each}
        <tr><td class="muted">made</td><td>{ago(cur.created_at, nowMs())}</td></tr>
        <tr><td class="muted">id</td><td class="mono ellip" style="max-width:140px" title={cur.id}>{cur.id}</td></tr>
      </tbody></table>
    </details>
    <div class="col" style="margin-top:8px">
      <button class="btn" onclick={() => setQ({ run: step, on: node.level + "/" + node.key + (seqKey !== "1" ? "#" + seqKey : ""), where: "" })}>Re-run {STEPNAME[step].toLowerCase()}…</button>
      <div class="faint" style="font-size:11px">Re-running with other settings makes {netid(meId())} v{versions.filter((r) => r.owner === meId()).length + 1}. <kbd>A</kbd> accept · <kbd>N</kbd> next to review.</div>
    </div>
  {/if}
{/snippet}
