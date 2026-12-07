<script lang="ts">
  /** History: runs, drops, re-fits, accepts and imports in this experiment, newest first, from the server's event log. */
  import { untrack } from "svelte";
  import type { HistoryEvent } from "../api/types";
  import { ago, dayLabel, STEPNAME } from "../format";
  import { nodeUrl } from "../nodes";
  import { ctx } from "../stores/ctx.svelte";
  import { onServerEvent, proj, summaryOf } from "../stores/experiment.svelte";
  import { api, expName, nowMs, vlabel } from "../stores/session.svelte";
  import Mark from "../components/Mark.svelte";
  import Person from "../components/Person.svelte";

  const PAGE = 200;
  const p = $derived(ctx.experiment);
  let events = $state<HistoryEvent[]>([]);
  let more = $state(false);
  let err = $state("");

  async function load(id: string, before?: string) {
    try {
      const got = await api().history(id, { before, limit: PAGE });
      events = before ? [...events, ...got] : got;
      more = got.length === PAGE;
    } catch (e) { err = (e as Error).message; }
  }
  $effect(() => { const id = p; if (id) untrack(() => load(id)); });
  $effect(() => onServerEvent((e) => { if (e.type === "event" && e.event.experiment === p) events = [e.event, ...events.filter((x) => x.id !== e.event.id)]; }));

  /** the node an event is about, when the tree has it */
  const nodeOf = (e: HistoryEvent) => proj.ix?.byId.get(e.subject_id) ?? (e.subject_kind === "sample" ? proj.ix?.bySample.get(e.subject_id) : undefined) ?? null;
  const taskState = (e: HistoryEvent) => proj.tasks.find((t) => t.id === e.subject_id)?.state ?? String(e.detail.state ?? "completed");
  const stepName = (s: unknown) => STEPNAME[String(s)] ?? String(s ?? "");
  const resultLabel = (e: HistoryEvent) => {
    const r = summaryOf(e.result_id);
    return r ? vlabel(r) : e.detail.version != null ? `v${e.detail.version}` : "";
  };

  const days = $derived.by(() => {
    const out: { day: string; items: HistoryEvent[] }[] = [];
    for (const e of events) {
      const d = dayLabel(e.at);
      if (out.at(-1)?.day !== d) out.push({ day: d, items: [] });
      out.at(-1)!.items.push(e);
    }
    return out;
  });
</script>

<h1>History</h1>
<div class="muted" style="margin-bottom:14px">Runs, drops, re-fits, accepts and imports in {expName(p)}, newest first.</div>
{#if err}<div class="notice warn">{err}</div>{/if}
<div class="hist">
  {#each days as d (d.day)}
    <div class="hday">{d.day}</div>
    {#each d.items as e (e.id)}
      {@const n = nodeOf(e)}
      <div class="hrow">
        <Person id={e.owner} />
        <span class="grow">
          {#if e.kind === "run"}
            {@const st = taskState(e)}
            <Mark s={st} />
            {st === "running" ? "is running" : st === "failed" ? "failed:" : st === "queued" ? "queued" : "ran"} <b>{stepName(e.detail.step)}</b> on {String(e.detail.scope ?? "")}
            {#if st === "failed" && e.detail.message}<span class="faint">{String(e.detail.message)}</span>{/if}
          {:else if e.kind === "accept" || e.kind === "unaccept"}
            {e.kind === "accept" ? "✓ accepted" : "took back"} <b>{stepName(e.detail.step)}</b> {n?.name ?? e.subject_id} {resultLabel(e)}
          {:else if e.kind === "stage_drop"}
            staged a drop: <b>{n?.name ?? e.subject_id}</b>{#if e.detail.reason} <span class="faint">· {String(e.detail.reason)}</span>{/if}
          {:else if e.kind === "unstage_drop"}
            un-staged the drop of <b>{n?.name ?? e.subject_id}</b>
          {:else if e.kind === "refit"}
            re-fit <b>{n?.name ?? e.subject_id}</b> {resultLabel(e)}{#if e.detail.dropped} <span class="faint">· {String(e.detail.dropped)}</span>{/if}
          {:else if e.kind === "create"}
            imported {String(e.detail.samples ?? "")} samples in {String(e.detail.reaction_groups ?? "")} reaction groups
          {:else}
            {e.kind} {n?.name ?? e.subject_id}
          {/if}
          {#if n && e.kind !== "run"} <a href={nodeUrl(n)}>open</a>{/if}
        </span>
        <span class="faint">{ago(e.at, nowMs())}</span>
      </div>
    {/each}
  {:else}
    <div class="empty">Nothing yet.</div>
  {/each}
  {#if more}<button class="btn ghost sm" style="margin-top:10px" onclick={() => load(p, events.at(-1)?.at)}>Older</button>{/if}
</div>
