<script lang="ts">
  /** Group fit run table: one row per reaction group. */
  import { nodeUrl, type Node } from "../nodes";
  import { go, route } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { acceptedOf, proj, runningOn, stagedFor, summaryOf, versionsOf } from "../stores/experiment.svelte";
  import { vlabel } from "../stores/session.svelte";
  import { toggleIn, ui } from "../stores/ui.svelte";
  import Mark from "../components/Mark.svelte";
  import RunTable from "../components/RunTable.svelte";
  import ScopeNote from "../components/ScopeNote.svelte";
  import SelectAll from "../components/SelectAll.svelte";

  const sc = $derived(ctx.scope);
  const groups = $derived(!sc ? proj.ix!.groups : sc.level === "group" ? [sc] : sc.level === "reaction" ? [sc.parent!] : sc.level === "series" ? sc.children : proj.ix!.groups);
  const f = $derived(route.q.f || "all");
  const statusOf = (g: Node) => { const r = summaryOf(g.latest); return runningOn(g.id) ? "running" : r ? r.qc.status : g.g!.last_failure ? "failed" : "notrun"; };
  const isEp = (g: Node) => g.g!.varies !== "time";
  const counts = $derived.by(() => {
    const c = { notrun: 0, attention: 0 };
    for (const g of groups) { const s = statusOf(g); if (s === "notrun" && !isEp(g)) c.notrun++; if (s === "failed" || s === "completed_with_warnings") c.attention++; }
    return c;
  });
  const shown = $derived(groups.filter((g) => { const s = statusOf(g); return f === "notrun" ? s === "notrun" && !isEp(g) : f === "attention" ? s === "failed" || s === "completed_with_warnings" : true; }));
  const counted = (g: Node) => g.children.filter((c) => c.rx!.samples[0].latest_result).length;
  const selectable = $derived(shown.filter((g) => counted(g) === g.children.length && !isEp(g)).map((g) => "group/" + g.key));
  function rowClick(e: MouseEvent, href: string) { if (!(e.target as HTMLElement).closest("input,a,button,select")) go(href); }
</script>

<h1>Group fit</h1>
<div class="muted" style="margin-bottom:12px">One fit per group of reactions that differ in one condition<ScopeNote {sc} experiment={proj.id} tab="group" /></div>
<RunTable {counts} hint="A group can be fitted once all its reactions are counted." />
<div class="tablewrap">
  <table class="t ptab">
    <thead><tr><th class="ck"><SelectAll keys={selectable} label="Select every group shown that can be fitted" /></th><th>Group</th><th>Varies</th><th>Fit</th><th>Inputs</th><th>Result</th><th>QC</th><th>Outliers</th></tr></thead>
    <tbody>
      {#each shown as g (g.id)}
        {@const n = g.children.length}
        {@const c = counted(g)}
        {@const ready = c === n && !isEp(g)}
        {@const r = summaryOf(g.latest)}
        {@const vs = versionsOf(g.id, "timecourse")}
        {@const st = stagedFor(g.id).length}
        {@const s = statusOf(g)}
        {@const multi = g.children.filter((x) => x.rx!.samples.length > 1).length}
        {@const key = "group/" + g.key}
        {@const href = nodeUrl(g)}
        <tr class="click {ready ? '' : 'dim'}" onclick={(e) => rowClick(e, href)}>
          <td class="ck"><input type="checkbox" checked={ui.selection.includes(key)} disabled={!ready} title={isEp(g) ? "No fit engine for endpoint groups yet" : !ready ? `${n - c} reactions not counted yet` : undefined} onchange={() => (ui.selection = toggleIn(ui.selection, key))} aria-label="Select {g.name}" /></td>
          <td><a href={href} style="color:inherit"><b class="mono">{g.name}</b></a> <span class="faint">{g.sub}</span></td>
          <td>{isEp(g) ? "temperature" : "time"}</td>
          <td>{#if isEp(g)}<span class="faint">endpoint melt · no engine yet</span>{:else}kinetic time course{/if}</td>
          <td class="tabnum">{c}/{n} counted{#if multi}<div class="faint" style="font-size:11px">{multi} with 2 sequencing samples</div>{/if}</td>
          <td>
            {#if s === "running"}<Mark s="running" /> <span class="faint">running</span>
            {:else if r}<Mark s={r.qc.status} /> {vlabel(r)}{#if vs.length > 1} <span class="faint">+{vs.length - 1}</span>{/if}
            {:else if s === "failed"}<Mark s="failed" /> <span class="fail-t">failed</span>
            {:else}<span class="faint">not run</span>{/if}
            {#if g.g!.last_failure && r} <span class="fail-t" title={g.g!.last_failure.message}>newer attempt failed</span>{/if}
          </td>
          <td>{#if r}{#if r.qc.status === "completed"}<span class="faint">passed</span>{:else}{#each r.qc.checks.filter((x) => x.level !== "ok") as ck (ck.name)}<Mark s="completed_with_warnings" /> {ck.name} <b class="tabnum">{ck.value}</b> {/each}{/if}{/if}</td>
          <td>
            {#if r && Array.isArray(r.settings.exclude) && (r.settings.exclude as string[]).length}<span class="tag" title="left out as outliers">{(r.settings.exclude as string[]).length} left out</span>{/if}
            {#if st} <span class="tag drop7">{st} staged · re-fit</span>{:else if r && acceptedOf(g.id, "timecourse")?.id === r.id} <span class="tag ok7">accepted</span>{:else if r} <span class="tag accent">to review</span>{/if}
          </td>
        </tr>
      {:else}
        <tr><td colspan="8"><div class="empty" style="margin:12px">Nothing here. <a href="#/p/{proj.id}/group">Show all</a></div></td></tr>
      {/each}
    </tbody>
  </table>
</div>
