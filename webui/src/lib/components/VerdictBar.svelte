<script lang="ts">
  /** Check › Drop › Re-fit › Accept: the QC line, suggested outliers, and the actions. */
  import type { Residuals, ResultSummary, Staged, TimecoursePayload } from "../api/types";
  import { type Node } from "../nodes";
  import { nextUp } from "../queue";
  import { go } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { keys } from "../stores/keys.svelte";
  import { acceptedOf, fullResult, proj, runningOn, stagedGroups } from "../stores/experiment.svelte";
  import { api, meId, netid, vlabel } from "../stores/session.svelte";
  import { toast } from "../stores/ui.svelte";
  import Mark from "./Mark.svelte";

  let { node, cur, seqKey = "1", staged = [], res = null, payload = null }: { node: Node; cur: ResultSummary; seqKey?: string; staged?: Staged[]; res?: Residuals | null; payload?: unknown } = $props();
  const isCount = $derived(node.level === "reaction");
  const isGroup = $derived(node.level === "group");
  const sample = $derived(isCount ? node.rx!.samples.find((s) => s.key === seqKey) ?? node.rx!.samples[0] : null);
  const subject = $derived(isCount ? sample!.id : node.id);
  const acc = $derived(acceptedOf(subject, cur.step));
  // a re-fit's changes come with the full result (the list leaves them out)
  let fetched = $state<{ id: string; changes: ResultSummary["changes"] } | null>(null);
  $effect(() => {
    const id = cur.id;
    if (cur.changes || cur.step !== "timecourse" || fetched?.id === id) return;
    fullResult(id).then((r) => { if (cur.id === id) fetched = { id, changes: r.changes }; }).catch(() => {});
  });
  const changes = $derived(cur.changes ?? (fetched?.id === cur.id ? fetched.changes : undefined));
  const r3 = (v: number) => (Number.isFinite(v) ? v.toFixed(3) : "–");
  const dropped = $derived(isCount ? sample!.dropped : null);
  const running = $derived(isGroup ? runningOn(node.id) : null);
  const nStaged = $derived(staged.length);
  const mine = $derived(cur.owner === meId());
  const stage = $derived(dropped || running || nStaged ? 2 : acc?.id === cur.id ? 4 : changes ? 3 : 0);
  const warns = $derived(cur.qc.checks.filter((c) => c.level !== "ok"));
  const sugRows = $derived(res ? res.suggested.filter((s) => s.site === null && !staged.some((x) => x.kind === "sample" && x.sample_id === s.sample_id)) : []);
  const sugPts = $derived(res ? res.suggested.filter((s) => s.site !== null && !staged.some((x) => x.sample_id === s.sample_id && (x.kind === "sample" || x.site === s.site))) : []);
  const nameOf = (sid: string) => proj.ix?.bySample.get(sid)?.short ?? sid.slice(-3);
  const flags = $derived(isGroup && payload ? (payload as TimecoursePayload).kdeg?.flags ?? [] : null);
  const nx = $derived(proj.ix ? nextUp(proj.ix, ctx.module, stagedGroups(), { node, seq: seqKey }) : null);

  function stagedDesc() {
    const rows = staged.filter((s) => s.kind === "sample" && s.from_step !== "mut_count"), viaCount = staged.filter((s) => s.from_step === "mut_count"), pts = staged.filter((s) => s.kind === "point");
    return [
      rows.length ? `${rows.length} time point${rows.length > 1 ? "s" : ""} (${rows.map((s) => nameOf(s.sample_id)).join(", ")})` : "",
      viaCount.length ? `${viaCount.length} dropped in Mut. count (${viaCount.map((s) => nameOf(s.sample_id)).join(", ")})` : "",
      pts.length ? `${pts.length} single point${pts.length > 1 ? "s" : ""}` : "",
    ].filter(Boolean).join(" · ");
  }
  async function accept() {
    if (!mine) return toast({ icon: "🔒", title: `This is ${netid(cur.owner)}'s result`, body: "Only its owner can accept it. Re-run it to make your own version." });
    try {
      await api().accept(cur.id);
      toast({ icon: "✓", title: `Accepted ${node.short} · ${vlabel(cur)}`, body: nx ? `Now: ${nx.title}` : "Nothing else waiting on you." });
      if (nx) go(nx.href);
    } catch (e) { toast({ icon: "✕", title: "Not accepted", body: (e as Error).message }); }
  }
  async function unaccept() { if (acc) await api().unaccept(acc.id).catch((e) => toast({ icon: "✕", title: "Couldn't undo", body: e.message })); }
  let asking = $state(false);
  const WHY = ["Failed sequencing run", "Odd sample", "Low depth", "Other"];
  async function drop(reason: string) {
    asking = false;
    await api().stage(proj.id, { kind: "sample", sample_id: sample!.id, reason, from_step: "mut_count" });
    toast({ icon: "✕", title: `Dropped ${node.short} from fits`, body: node.parent ? `${node.parent.name} needs a re-fit without it.` : undefined });
  }
  async function undrop() {
    // The server does not record which page staged a drop: undo every whole-sample drop of this sample.
    for (const st of proj.staged.filter((s) => s.sample_id === sample!.id && s.kind === "sample")) await api().unstage(st.id);
  }
  async function clearStaged() { for (const s of staged.filter((x) => x.from_step !== "mut_count")) await api().unstage(s.id); }
  let refitDesc = $state("");
  async function refit() {
    refitDesc = stagedDesc();
    await api().refit(proj.id, node.id);
  }
  $effect(() => {
    keys.accept = acc?.id === cur.id || dropped ? null : accept;
    keys.nextUp = nx ? () => go(nx!.href) : null;
    return () => { keys.accept = null; keys.nextUp = null; };
  });
  const LOOP = ["Check", "Drop", "Re-fit", "Accept"];
</script>

<div class="vbar {dropped ? 'dropped' : acc?.id === cur.id ? 'accepted' : ''}">
  <div class="loop">
    {#each LOOP as l, i (l)}
      {#if i}<span class="faint">›</span>{/if}
      <span class="s {i < stage || stage === 4 ? 'done' : i === stage ? 'on' : ''} {i === 1 || i === 2 ? 'opt' : ''}">{i < stage || stage === 4 ? "✓ " : ""}{l}</span>
    {/each}
    <span class="grow"></span><span class="faint" style="font-size:11px">{isGroup ? "Drop and Re-fit only if something looks off" : isCount ? "Drop a sequencing sample that failed" : ""}</span>
  </div>
  <div class="vrow7">
    {#if cur.qc.status === "completed"}<Mark s="completed" /> QC passed{cur.qc.checks.length ? ` · ${cur.qc.checks.length} check${cur.qc.checks.length > 1 ? "s" : ""}` : ""}
    {:else}<Mark s={cur.qc.status} />
      {#each warns as c, i (c.name)}{i ? " · " : " "}{c.name} <b class="tabnum">{c.value}</b>{#if c.warn !== undefined} <span class="faint">(warn {typeof c.value === "number" && c.value > c.warn ? "above" : "below"} {c.warn})</span>{/if}{:else} QC {cur.qc.status}{/each}
    {/if}
    {#if flags}
      {#if flags.length} · <a href="#plot-kdeg" class="sugt" onclick={(e) => { e.preventDefault(); document.querySelector("#plot-kdeg")?.scrollIntoView({ behavior: "smooth", block: "start" }); }}>k<sub>deg</sub>: {flags.join(", ")}</a>
      {:else} · <span class="faint">k<sub>deg</sub> checks pass</span>{/if}
    {/if}
    {#if isGroup && res}
      {#if sugRows.length || sugPts.length}
        · <span class="sugt">suggested outliers: {[sugRows.length ? `${sugRows.length} time point${sugRows.length > 1 ? "s" : ""} (${sugRows.map((s) => nameOf(s.sample_id)).join(", ")})` : "", sugPts.length ? `${sugPts.length} single point${sugPts.length > 1 ? "s" : ""}` : ""].filter(Boolean).join(", ")}</span>
      {:else} · <span class="faint">no outliers suggested</span>{/if}
    {/if}
  </div>
  {#if changes && !running}
    <div class="chg"><b>What changed from {(() => { const f = proj.results.find((r) => r.id === changes!.from_result); return f ? vlabel(f) : "the last version"; })()}</b> · without {changes.dropped || "the dropped points"} · median R² {r3(changes.median_r2_before)} → <b>{r3(changes.median_r2_after)}</b> · {changes.n_sites_moved} sites moved k<sub>obs</sub> by more than 1.5×</div>
  {/if}
  <div class="vrow7">
    {#if dropped}
      <span class="tag drop7">✕ dropped from fits</span><span>{dropped.reason}.</span>
      {#if dropped.staged}
        {#if node.parent?.latest}<span class="muted">Re-fit happens in the group: {node.parent.name} needs a re-fit without it.</span> <a href="#/p/{proj.id}/group?g={node.parent.key}&d=1">Go to {node.parent.name} ›</a>
        {:else}<span class="muted">No group fit uses it yet, so nothing needs a re-fit.</span>{/if}
        <span class="grow"></span><button class="btn ghost sm" onclick={undrop}>Undo</button>
      {:else}<span class="muted">Left out of {node.parent?.name}'s latest fit.</span><span class="grow"></span>{/if}
      {#if nx}<a class="btn ghost" href={nx.href} title="{nx.title}  ·  N">{nx.label} ›</a>{/if}
    {:else if running}
      <span class="mk run"></span><b>Re-fitting {node.name}</b><span class="muted">without {refitDesc || stagedDesc() || "the staged drops"}…</span><div class="pbar" style="width:160px"><i style="width:{(running.progress ?? 0.5) * 100}%"></i></div>
    {:else if isGroup && nStaged}
      <b>{nStaged} staged</b><span class="muted">{stagedDesc()}</span><span class="grow"></span>
      <button class="btn ghost sm" onclick={clearStaged}>Clear</button>
      <button class="btn primary" onclick={refit}>↻ Re-fit without them</button>
      {#if mine}<button class="btn" onclick={accept} title="Accepting makes it final and shows it in Interpret  ·  A">✓ Accept as is: {vlabel(cur)}</button>{/if}
    {:else if acc?.id === cur.id}
      <span class="tag ok7">✓ accepted</span>
      <span class="muted">{isCount && cur.pick !== "picked" ? "Passed QC, so it's accepted without a click." : `${vlabel(cur)} is final and shows in Interpret.`}</span>
      <span class="grow"></span>
      {#if isCount}<button class="btn ghost sm" onclick={() => (asking = !asking)}>Drop from fits…</button>{/if}
      {#if (!isCount || cur.pick === "picked") && mine}<button class="btn ghost sm" onclick={unaccept}>Undo</button>{/if}
      {#if nx}<a class="btn ghost" href={nx.href} title="{nx.title}  ·  N">{nx.label} ›</a>{/if}
    {:else}
      {#if acc}<span class="muted">{vlabel(acc)} is accepted; this newer one is {vlabel(cur)} and needs a verdict.</span>{/if}
      {#if !mine}<span class="muted">This is {netid(cur.owner)}'s result: only they can accept it. Re-run to make your own.</span>{/if}
      <span class="grow"></span>
      {#if isCount}<button class="btn" onclick={() => (asking = !asking)}>✕ Drop from fits…</button>{/if}
      {#if mine}<button class="btn primary" onclick={accept} title="Accepting makes it final and shows it in Interpret  ·  A">✓ Accept {vlabel(cur)}</button>{/if}
      {#if nx}<a class="btn ghost" href={nx.href} title="{nx.title}  ·  N">{nx.label} ›</a>{/if}
    {/if}
  </div>
  {#if isCount && asking && !dropped}
    <div class="why"><span class="muted">Why drop this sequencing sample?</span>{#each WHY as w (w)}<button class="btn sm" onclick={() => drop(w)}>{w}</button>{/each}<button class="btn ghost sm" onclick={() => (asking = false)}>Cancel</button></div>
  {/if}
</div>
