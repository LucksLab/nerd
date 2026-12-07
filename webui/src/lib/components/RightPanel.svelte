<script lang="ts">
  /** This reaction (its inputs), this result (from the page), and tasks. */
  import type { SampleStage, Task, TaskStage } from "../api/types";
  import { ago, fmtConc, fmtTime, STEPNAME } from "../format";
  import { nodeUrl } from "../nodes";
  import { ctx } from "../stores/ctx.svelte";
  import { panel } from "../stores/panel.svelte";
  import { activeTasks, isOwner, proj, summaryOf } from "../stores/experiment.svelte";
  import { api, netid, nowMs, vlabel } from "../stores/session.svelte";
  import { setCollapsed, ui } from "../stores/ui.svelte";
  import Mark from "./Mark.svelte";
  import TicTac from "./TicTac.svelte";

  const active = $derived(activeTasks().slice().reverse());
  const recent = $derived(proj.tasks.filter((t) => !active.includes(t)).sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, 5));
  const sc = $derived(ctx.scope);
  const isRx = $derived(sc && (sc.level === "reaction" || sc.level === "nmr"));
  const sample = $derived(sc?.level === "reaction" ? proj.inputs?.samples.find((s) => s.id === sc.id) ?? null : null);
  const nmrx = $derived(sc?.level === "nmr" ? proj.inputs?.nmr_reactions.find((x) => x.id === sc.id) ?? null : null);
  const reg = $derived(proj.inputs?.registry);
  const probeName = (id: string) => reg?.probes.find((p) => p.id === id)?.disp_name ?? id;
  const bufName = (id: string) => reg?.buffers.find((b) => b.id === id)?.disp_name ?? id;
  const conName = (id: string) => reg?.constructs.find((c) => c.id === id)?.disp_name ?? id;

  let logs = $state<Record<string, string>>({});
  function toggleTask(t: Task) {
    ui.trayTask = ui.trayTask === t.id ? "" : t.id;
    if (ui.trayTask && !logs[t.id]) api().taskLogs(t.id).then((l) => (logs = { ...logs, [t.id]: l }));
  }
  function reviewHref(t: Task) {
    const id = t.results?.[0], r = summaryOf(id);
    const n = r ? proj.ix?.byId.get(r.subject.id) ?? proj.ix?.bySample.get(r.subject.id) : t.subjects[0] ? proj.ix?.byId.get(t.subjects[0]) ?? proj.ix?.bySample.get(t.subjects[0]) : null;
    return n ? nodeUrl(n) : `#/p/${t.experiment}/${t.step === "mut_count" ? "count" : t.step === "timecourse" ? "group" : t.step === "tempgrad" ? "series" : "reaction"}`;
  }
  const isActive = (t: Task) => ["running", "queued", "awaiting"].includes(t.state);

  /** A sample's way through a submitted mut_count job, as the steps the panel draws. */
  const STEPS = ["started", "aligning", "counting", "fetching", "done"] as const;
  const STEPWORD = ["job started", "ShapeMapper aligning", "ShapeMapper counting", "fetching results", "done"];
  /** [the step a stage is at (−1 before the first), whether that step is finished] */
  const AT: Record<SampleStage, [number, boolean]> = { queued: [-1, false], waiting: [-1, false], started: [0, false], aligning: [1, false], counting: [2, false], counted: [2, true], fetching: [3, false], done: [4, true], failed: [-1, false] };
  function stageWord(s: TaskStage, t: Task): string {
    const where = t.executor === "quest" ? "Quest" : t.executor;
    switch (s.stage) {
      case "queued": return `queued on ${where}`;
      case "waiting": return "waiting for the samples before it";
      case "started": return `ShapeMapper starting on ${where}`;
      case "counted": return "counted; waiting for the job to end";
      case "failed": return "failed";
      default: return STEPWORD[AT[s.stage][0]];
    }
  }
  function stepClass(s: TaskStage, i: number): string {
    if (s.stage === "failed") return "bad";
    const [at, finished] = AT[s.stage];
    return i < at || (i === at && finished) ? "done" : i === at ? "now" : "";
  }
  /** Overall progress from each sample's stage, when the job reports them. */
  function stagedProgress(t: Task): number | undefined {
    if (!t.stages?.length) return t.progress;
    const of = (s: TaskStage) => { const [at, finished] = AT[s.stage]; return s.stage === "failed" ? 1 : (at + (finished ? 1 : 0.5)) / STEPS.length; };
    return Math.max(0.03, t.stages.reduce((a, s) => a + Math.max(0, of(s)), 0) / t.stages.length);
  }
</script>

{#if ui.rightCollapsed}
  <div class="rail">
    <button class="ricon" onclick={() => setCollapsed("right", false)} title="Open panel  ]">⇤</button>
    {#if active.length}<button class="ricon" onclick={() => setCollapsed("right", false)} title="{active.length} running"><span class="mk run"></span></button>{/if}
  </div>
{:else}
  <div class="rb-top"><span></span><button class="btn ghost sm" onclick={() => setCollapsed("right", true)} title="Close panel  ]">⇥</button></div>
  <div class="rb-scroll">
    {#if isRx && sc}
      {@render section("reaction", sc.level === "nmr" ? "This NMR reaction" : "This reaction", reactionBody)}
    {/if}
    {#if panel.details}
      {@render section("details", "This result", panel.details)}
    {/if}
    {#if ctx.loaded}
      {@render section("tasks", "Tasks", tasksBody, active.length ? `${active.length} running` : "")}
    {/if}
  </div>
{/if}

{#snippet section(id: string, title: string, body: import("svelte").Snippet, extra = "")}
  <section class="rs">
    <button class="rs-h" onclick={() => (ui.rsec = { ...ui.rsec, [id]: !ui.rsec[id] })}><span>{ui.rsec[id] ? "▾" : "▸"} {title}</span>{#if extra}<span class="tag accent">{extra}</span>{/if}</button>
    {#if ui.rsec[id]}<div class="rs-b">{@render body()}</div>{/if}
  </section>
{/snippet}

{#snippet kv(rows: [string, string | number][])}
  <table class="t kv"><tbody>{#each rows as [k, v] (k)}<tr><td class="muted">{k}</td><td>{v}</td></tr>{/each}</tbody></table>
{/snippet}

{#snippet reactionBody()}
  {#if nmrx}
    {@render kv([["type", nmrx.reaction_type === "deg" ? "degradation" : "adduction"], ["temperature", nmrx.temperature_c + " °C"], ["replicate", nmrx.replicate], ["substrate", nmrx.substrate ?? "–"], ["probe", probeName(nmrx.probe) + " · " + fmtConc(nmrx.probe_concentration_m)], ["buffer", bufName(nmrx.buffer)], ["instrument", nmrx.nmr_machine]])}
  {:else if sample && sc?.rx}
    {@render kv([["group", sc.parent?.name ?? "–"], ["construct", conName(sample.construct)], ["buffer", bufName(sample.buffer)], ["probe", probeName(sample.probe) + " · " + fmtConc(sample.probe_concentration_m)], ["temperature", sample.temperature_c + " °C"], ["time", sample.treated ? fmtTime(sample.reaction_time_s) : "untreated (−)"], ["replicate", sample.replicate], ["done by", sample.done_by]])}
    <div>
      <h4>Sequencing samples</h4>
      {#each sc.rx.samples as x (x.id)}
        {@const r = summaryOf(x.latest_result)}
        <a class="kid" href={nodeUrl(sc, x.key === "1" ? {} : { seq: x.key })}><TicTac segs={[x.progress.mut_count]} names={["Mut. count"]} /><span>#{x.key} · {x.run.date} {x.run.sequencer}{x.topup ? " top-up" : ""}</span><span class="faint">{r ? vlabel(r) : "not counted"}</span></a>
      {/each}
    </div>
    <div class="row" style="gap:6px">
      {#if isOwner()}<a class="btn sm" href="#/p/{ctx.experiment}/import">Add a sequencing sample…</a>{:else}<span class="faint" style="font-size:12px">Only {netid(proj.inputs?.owner ?? "")} can edit inputs.</span>{/if}
    </div>
  {:else}
    <div class="faint">Loading…</div>
  {/if}
{/snippet}

{#snippet tasksBody()}
  {#each active as t (t.id)}{@render taskRow(t)}{:else}<div class="faint" style="padding:4px 0 8px">Nothing running.</div>{/each}
  {#if recent.length}<div class="lh2">Recent</div>{#each recent as t (t.id)}{@render taskRow(t)}{/each}{/if}
{/snippet}

{#snippet taskRow(t: Task)}
  {@const open = ui.trayTask === t.id}
  <div class="trow {open ? 'open' : ''}" role="button" tabindex="0" onclick={(e) => { if (!(e.target as HTMLElement).closest("a")) toggleTask(t); }} onkeydown={(e) => e.key === "Enter" && toggleTask(t)}>
    <div class="row" style="gap:6px"><Mark s={t.state} /><b>{STEPNAME[t.step] ?? t.step}</b><span class="grow ellip faint">{t.scope}</span></div>
    {#if isActive(t)}
      <div class="pbar"><i style="width:{(stagedProgress(t) ?? (t.state === 'queued' ? 0.05 : 0.4)) * 100}%"></i></div>
      <div class="faint" style="font-size:11px">{t.state === "queued" ? "queued" : t.state === "awaiting" ? "collecting results…" : t.executor === "quest" ? "on Quest" : "running here"} · {netid(t.owner)}</div>
      {#if t.stages?.length}{@render stageList(t)}{/if}
    {/if}
    {#if t.state === "failed"}<div class="muted" style="font-size:12px">{t.message}</div>{#if t.stages?.length}{@render stageList(t)}{/if}{/if}
    {#if (t.state === "completed" || t.state === "completed_with_warnings") && t.result_count}
      <div style="font-size:12px"><a href={reviewHref(t)}>Review {t.result_count} result{t.result_count > 1 ? "s" : ""}</a> <span class="faint">· {ago(t.created_at, nowMs())}</span></div>
    {/if}
    {#if open}<pre class="log">{logs[t.id] ?? "…"}</pre>{/if}
  </div>
{/snippet}

{#snippet stageList(t: Task)}
  <ul class="stages" aria-label="Samples">
    {#each t.stages ?? [] as s (s.label)}
      <li data-stage={s.stage}>
        <span class="ellip" title={s.label}>{s.label}</span>
        <span class="steps" aria-hidden="true">{#each STEPS as step, i (step)}<i class={stepClass(s, i)} title={STEPWORD[i]}></i>{/each}</span>
        <span class="faint sw" title={s.since ? `since ${s.since}` : ""}>{stageWord(s, t)}</span>
      </li>
    {/each}
  </ul>
{/snippet}
