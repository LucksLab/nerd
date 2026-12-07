<script lang="ts">
  /** Reaction fit run table: one row per NMR reaction, grouped by series. */
  import { nodeUrl } from "../nodes";
  import { go, route } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { proj, runningOn, summaryOf } from "../stores/experiment.svelte";
  import { vlabel } from "../stores/session.svelte";
  import { toggleIn, ui } from "../stores/ui.svelte";
  import Mark from "../components/Mark.svelte";
  import RunTable from "../components/RunTable.svelte";
  import ScopeNote from "../components/ScopeNote.svelte";
  import SelectAll from "../components/SelectAll.svelte";

  const sc = $derived(ctx.scope);
  const list = $derived(!sc ? proj.ix!.nmrs : sc.level === "series" ? sc.children : [sc]);
  const f = $derived(route.q.f || "all");
  const st = (id: string, latest: string | null) => (runningOn(id) ? "running" : summaryOf(latest)?.qc.status ?? "notrun");
  const counts = $derived({ notrun: list.filter((n) => st(n.id, n.latest) === "notrun").length, attention: list.filter((n) => ["failed", "completed_with_warnings"].includes(st(n.id, n.latest))).length });
  const keep = (s: string) => (f === "notrun" ? s === "notrun" : f === "attention" ? s === "failed" || s === "completed_with_warnings" : true);
  function rowClick(e: MouseEvent, href: string) { if (!(e.target as HTMLElement).closest("input,a,button,select")) go(href); }
  const shownKeys = $derived(list.filter((n) => keep(st(n.id, n.latest))).map((n) => "nmr/" + n.key));
  const allIn = (keys: string[]) => keys.every((k) => ui.selection.includes(k));
  function selMany(keys: string[]) { ui.selection = allIn(keys) ? ui.selection.filter((k) => !keys.includes(k)) : [...new Set([...ui.selection, ...keys])]; }
</script>

<h1>Reaction fit</h1>
<div class="muted" style="margin-bottom:12px">One kinetic fit per NMR reaction<ScopeNote {sc} experiment={proj.id} tab="reaction" /></div>
<RunTable {counts} hint="Select reactions to fit them." />
<div class="tablewrap">
  <table class="t ptab">
    <thead><tr><th class="ck"><SelectAll keys={shownKeys} label="Select every reaction shown" /></th><th>Reaction</th><th>Substrate</th><th>Result</th><th>QC</th></tr></thead>
    <tbody>
      {#each proj.ix!.series as s (s.id)}
        {@const mine = list.filter((n) => n.parent?.id === s.id && keep(st(n.id, n.latest)))}
        {#if mine.length}
          {@const keys = mine.map((n) => "nmr/" + n.key)}
          <tr class="grp"><td class="ck"><input type="checkbox" checked={allIn(keys)} onchange={() => selMany(keys)} aria-label="Select all in {s.name}" /></td><td colspan="4"><b>{s.name}</b></td></tr>
          {#each mine as n (n.id)}
            {@const r = summaryOf(n.latest)}
            {@const href = nodeUrl(n)}
            <tr class="click" onclick={(e) => rowClick(e, href)}>
              <td class="ck"><input type="checkbox" checked={ui.selection.includes("nmr/" + n.key)} onchange={() => (ui.selection = toggleIn(ui.selection, "nmr/" + n.key))} aria-label="Select {n.name}" /></td>
              <td><a href={href} style="color:inherit">{n.name}</a></td>
              <td>{n.x!.substrate ?? "–"}</td>
              <td>{#if runningOn(n.id)}<Mark s="running" /> <span class="faint">running</span>{:else if r}<Mark s={r.qc.status} /> {vlabel(r)}{:else}<span class="faint">not run</span>{/if}</td>
              <td>{#if r}{#if r.qc.status === "completed"}<span class="faint">passed</span>{:else}{#each r.qc.checks.filter((c) => c.level !== "ok") as c (c.name)}<Mark s="completed_with_warnings" /> {c.name} <b class="tabnum">{c.value}</b> {/each}{/if}{/if}</td>
            </tr>
          {/each}
        {/if}
      {/each}
    </tbody>
  </table>
</div>
