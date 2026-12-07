<script lang="ts">
  /** Interpret's sidebar: accepted results, grouped by experiment, construct, probe or person. */
  import { hrefOf } from "../router.svelte";
  import { PARAM, type Node } from "../nodes";
  import { ctx } from "../stores/ctx.svelte";
  import { lab, loadLab, savedItems, type SavedItem } from "../stores/lab.svelte";
  import { proj } from "../stores/experiment.svelte";
  import { expName, netid } from "../stores/session.svelte";
  import { toggleIn, ui } from "../stores/ui.svelte";

  const IGB = [["exp", "Experiment"], ["construct", "Construct"], ["probe", "Probe"], ["person", "Person"]] as const;
  $effect(() => { void proj.rev; loadLab(true); });

  const iUrl = (exp: string, n: Node | null) => (n ? hrefOf(`/p/${exp}/interpret`, { [PARAM[n.level]]: n.key }) : `#/p/${exp}/interpret`);
  const keyOf = (it: SavedItem): string[] =>
    ui.igb === "exp" ? [it.exp] : ui.igb === "construct" ? [it.construct] : ui.igb === "probe" ? [it.probe] : it.people.map(netid);
  const ORDER = { series: 0, group: 1, nmr: 2 };
  const grouped = $derived.by(() => {
    void lab.loaded;
    const m = new Map<string, SavedItem[]>();
    for (const it of savedItems()) for (const k of keyOf(it)) (m.get(k) ?? m.set(k, []).get(k)!).push(it);
    return [...m.entries()].map(([k, list]) => [k, list.sort((a, b) => ORDER[a.level] - ORDER[b.level])] as const);
  });
  const TAG = { series: "series", group: "group", nmr: "reaction" };
</script>

<div class="lh row between" style="position:relative">Saved results
  <button class="btn ghost sm" onclick={() => (ui.igbOpen = !ui.igbOpen)} style="text-transform:none;letter-spacing:0;font-weight:400">⇅ by {IGB.find((x) => x[0] === ui.igb)![1].toLowerCase()}</button>
  {#if ui.igbOpen}
    <div class="gsmenu" style="top:26px;left:auto;right:0;width:180px">
      <div class="h">Group by</div>
      {#each IGB as [k, l] (k)}<button class={ui.igb === k ? "on" : ""} onclick={() => { ui.igb = k; ui.igbOpen = false; }}>{l}</button>{/each}
    </div>
  {/if}
</div>
<div class="lb-scroll" id="ltree">
  {#if !lab.loaded}
    <div class="faint" style="padding:12px">Loading…</div>
  {:else if !grouped.length}
    <div class="faint" style="padding:12px">Nothing accepted yet.</div>
  {/if}
  {#each grouped as [k, list] (k)}
    {@const id = "I:" + k}
    {@const open = !ui.popen.includes("closed:" + id)}
    {@const cur = ui.igb === "exp" && ctx.experiment === k}
    <div class="pj">
      <div class="ti pjh {cur && !ctx.scope ? 'on' : ''}">
        <button class="tc" onclick={() => (ui.popen = toggleIn(ui.popen, "closed:" + id))}>{open ? "▾" : "▸"}</button>
        {#if ui.igb === "exp"}<a href="#/p/{k}/interpret" class="ellip">{expName(k)}</a>{:else}<span class="ellip grow">{k}</span>{/if}
        <span class="cntx faint">{list.length}</span>
      </div>
      {#if open}
        {#each list as it (it.exp + (it.node?.id ?? it.ext?.id ?? it.label))}
          {@const gk = "I:" + it.exp + it.label}
          {@const kopen = ui.lopen.includes(gk)}
          <div class="ti {it.node && ctx.scope?.id === it.node.id ? 'on' : ''}" style="padding-left:10px">
            {#if it.kids.length}<button class="tc" onclick={() => (ui.lopen = toggleIn(ui.lopen, gk))}>{kopen ? "▾" : "▸"}</button>{:else}<span class="tc"></span>{/if}
            <a href={iUrl(it.exp, it.node)} class="ellip">{#if ui.igb !== "exp"}<span class="faint">{expName(it.exp)} · </span>{/if}<b class={it.level === "group" ? "gl" : ""}>{it.label}</b> <span class="faint">{it.sub}</span></a>
            <span class="ltag">{TAG[it.level]}</span><span class="lab">◆</span>
          </div>
          {#if kopen}
            {#each it.kids as c (c.key)}
              <div class="ti {ctx.scope?.id === c.id ? 'on' : ''}" style="padding-left:24px"><span class="tc"></span><a href={iUrl(it.exp, c)} class="ellip">{c.short} · {c.sub}</a><span class="lab">◆</span></div>
            {/each}
          {/if}
        {/each}
      {/if}
    </div>
  {/each}
</div>
