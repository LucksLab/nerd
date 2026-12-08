<script lang="ts">
  /** Series fit run table: one row per series. */
  import { nodeUrl, type Node } from "../nodes";
  import { go } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { proj, runningOn, summaryOf, versionsOf } from "../stores/experiment.svelte";
  import { vlabel } from "../stores/session.svelte";
  import { toast, toggleIn, ui } from "../stores/ui.svelte";
  import Mark from "../components/Mark.svelte";
  import RunTable from "../components/RunTable.svelte";
  import SelectAll from "../components/SelectAll.svelte";

  const sc = $derived(ctx.scope);
  const nmr = $derived(proj.ix!.kind === "nmr");
  const list = $derived(sc?.level === "series" ? [sc] : sc && (sc.level === "nmr" || sc.level === "group") && sc.parent ? [sc.parent] : proj.ix!.series);
  function rowClick(e: MouseEvent, href: string) { if (!(e.target as HTMLElement).closest("input,a,button,select")) go(href); }
  const fitted = (s: Node) => s.children.filter((c) => c.latest).length;
  const selectable = $derived(list.filter((s) => fitted(s) >= 2 && s.s!.kind !== "endpoint").map((s) => "series/" + s.key));
</script>

<div class="row between">
  <div><h1>Series fit</h1><div class="muted" style="margin-bottom:12px">One fit per series: {nmr ? "NMR reactions" : "groups"} that differ in one condition, here temperature</div></div>
  {#if !nmr}<button class="btn" onclick={() => toast({ icon: "＋", title: "Make a series", body: "Pick groups that differ in one condition (temperature, additive…). nerd checks that everything else matches. Not in this wave." })}>Make a series…</button>{/if}
</div>
<RunTable scope={sc?.level === "series" ? sc : null} experiment={proj.id} tab="series" />
<div class="tablewrap">
  <table class="t ptab">
    <thead><tr><th class="ck"><SelectAll keys={selectable} label="Select every series that can be fitted" /></th><th>Series</th><th>Varies</th><th>Inputs</th><th>Result</th><th>Mode</th></tr></thead>
    <tbody>
      {#each list as s (s.id)}
        {@const vs = versionsOf(s.id, "tempgrad")}
        {@const r = summaryOf(s.latest)}
        {@const ok = fitted(s) >= 2 && s.s!.kind !== "endpoint"}
        {@const key = "series/" + s.key}
        {@const href = nodeUrl(s)}
        <tr class="click {ok ? '' : 'dim'}" onclick={(e) => rowClick(e, href)}>
          <td class="ck"><input type="checkbox" checked={ui.selection.includes(key)} disabled={!ok} title={ok ? undefined : s.s!.kind === "endpoint" ? "No fit engine for endpoint groups yet" : "Needs at least two fitted members"} onchange={() => (ui.selection = toggleIn(ui.selection, key))} aria-label="Select {s.name}" /></td>
          <td><a href={href} style="color:inherit"><b>{s.name}</b></a></td>
          <td>temperature</td>
          <td class="tabnum">{fitted(s)}/{s.children.length} {nmr ? "reactions" : "groups"} fitted</td>
          <td>{#if runningOn(s.id)}<Mark s="running" /> <span class="faint">running</span>{:else if r}<Mark s={r.qc.status} /> {vlabel(r)}{#if vs.length > 1} <span class="faint">+{vs.length - 1}</span>{/if}{:else}<span class="faint">{s.s!.kind === "endpoint" ? "no engine yet" : "not run"}</span>{/if}</td>
          <td>{#each [...new Set(vs.map((v) => String(v.settings.mode ?? "")))].filter(Boolean) as m (m)}<span class="tag">{m}</span> {/each}</td>
        </tr>
      {/each}
    </tbody>
  </table>
</div>
<div class="faint" style="margin-top:8px">A series uses one group fit per member. Pick which in the Run dialog.</div>
