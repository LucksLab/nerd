<script lang="ts">
  /** Residuals (observed − fit, in SDs) for every site at every time point. Click to stage drops. */
  import type { Residuals, Staged } from "../api/types";
  import { esc, fmtTime } from "../format";
  import { proj } from "../stores/experiment.svelte";
  import { api } from "../stores/session.svelte";
  import { toast } from "../stores/ui.svelte";
  import { tip } from "./charts/tip";

  let { res, groupId, version, staged, readonly = false }: { res: Residuals; groupId: string; version: string; staged: Staged[]; readonly?: boolean } = $props();
  const nameOf = (sid: string) => proj.ix?.bySample.get(sid)?.short ?? sid.slice(-3);
  const timeOf = (i: number) => fmtTime(res.times[i]);
  const rowStaged = (sid: string) => staged.find((s) => s.kind === "sample" && s.sample_id === sid);
  const ptStaged = (sid: string, site: number) => staged.find((s) => s.kind === "point" && s.sample_id === sid && s.site === site);
  const isSugRow = (sid: string) => res.suggested.some((x) => x.sample_id === sid && x.site === null);
  const isSugPt = (sid: string, site: number) => res.suggested.some((x) => x.sample_id === sid && x.site === site);
  const exPt = (sid: string, site: number) => res.excluded_points.includes(`${site}|${sid}`);
  const pending = $derived(res.suggested.filter((x) => (x.site === null ? !rowStaged(x.sample_id) : !ptStaged(x.sample_id, x.site!) && !rowStaged(x.sample_id))));
  const col = (v: number) => `color-mix(in oklab, ${v < 0 ? "var(--s1)" : "var(--s2)"} ${Math.min(100, Math.round((Math.abs(v) / 3.3) * 100))}%, var(--surface-2))`;

  async function toggleRow(sid: string) {
    if (readonly) return;
    const st = rowStaged(sid);
    if (st) { if (st.from_step === "mut_count") return toast({ icon: "✕", title: "Dropped on the Mutation count page", body: "Undo it there." }); await api().unstage(st.id); }
    else await api().stage(proj.id, { group_id: groupId, kind: "sample", sample_id: sid, reason: "Residuals", from_step: "timecourse" });
  }
  async function togglePt(sid: string, site: number) {
    if (readonly) return;
    const st = ptStaged(sid, site);
    if (st) await api().unstage(st.id);
    else await api().stage(proj.id, { group_id: groupId, kind: "point", sample_id: sid, site, valtype: "modrate", reason: "Residuals", from_step: "timecourse" });
  }
  async function stageAll() {
    for (const s of pending) await api().stage(proj.id, { group_id: groupId, kind: s.site === null ? "sample" : "point", sample_id: s.sample_id, site: s.site, valtype: s.valtype, reason: "Suggested outlier", from_step: "timecourse" });
  }
</script>

<div class="rgrid card7">
  <div class="row between" style="margin-bottom:6px">
    <div><b>Residuals</b> <span class="faint">observed − fit, in SDs, for every site at every time point</span></div>
    <div class="row" style="gap:6px">{#if pending.length && !readonly}<button class="btn sm" onclick={stageAll}>Stage {pending.length} suggestion{pending.length > 1 ? "s" : ""}</button>{/if}</div>
  </div>
  <div class="legend" style="margin-bottom:4px;font-size:11px">
    <span style="--c:var(--s1)">below fit</span><span style="--c:var(--s2)">above fit</span><span><i class="sw sug"></i>suggested outlier (beyond {res.threshold_sd} SD)</span><span><i class="sw st"></i>dropped</span>
    {#if !readonly}<span class="faint">Click a time point to drop it at every site; click a cell to drop one point.</span>{/if}
  </div>
  <div style="overflow-x:auto">
    <table>
      <thead><tr><th></th>{#each res.sites as s, j (s)}<th class="sx">{j % 5 === 0 ? s : ""}</th>{/each}<th></th></tr></thead>
      <tbody>
        {#each res.samples as sid, i (sid)}
          {@const out = res.left_out.includes(sid)}
          {@const st = rowStaged(sid)}
          {@const viaCount = st?.from_step === "mut_count"}
          {@const sugR = isSugRow(sid)}
          <tr class="{out ? 'out' : ''} {st ? 'strow' : ''} {sugR && !st ? 'sugrow' : ''}">
            <th class="rl" onclick={() => !out && toggleRow(sid)} title={out ? "Already left out" : st ? "Put this time point back" : `Drop this time point at every site (drops reaction ${nameOf(sid)} from this fit)`}><span class="mono">{nameOf(sid)}</span> {timeOf(i)}</th>
            {#each res.sites as site, j (site)}
              {@const v = res.cells[i][j]}
              {@const ex = exPt(sid, site)}
              {@const sp = !!ptStaged(sid, site)}
              {@const sg = isSugPt(sid, site)}
              {#if v === null}
                <td class="c ex"></td>
              {:else}
                <td class="c {ex ? 'ex' : ''} {sp ? 'st' : ''} {sg && !sp ? 'sug' : ''}" style="background:{col(v)}" onclick={() => !(out || st || ex) && togglePt(sid, site)}
                  use:tip={`<b>${site}</b> · ${esc(nameOf(sid))} ${timeOf(i)}<br>residual ${v >= 0 ? "+" : ""}${v.toFixed(1)} SD${ex ? "<br>left out in " + esc(version) : sp ? "<br>staged: click to put back" : readonly ? "" : "<br>click to drop this one point"}`}></td>
              {/if}
            {/each}
            <td class="rn">
              {#if out}<span class="faint">left out in {version}</span>{:else if viaCount}<span class="tag drop7">dropped in Mut. count</span>{:else if st}<span class="tag drop7">✕ staged</span>{:else if sugR}<span class="sugt">suggested</span>{/if}
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
</div>
