<script lang="ts">
  /** Mode switch, New and Search, the experiment tree (Process) or saved results (Interpret), and you. */
  import { untrack } from "svelte";
  import type { Tree } from "../api/types";
  import { buildIndex, nodeUrl, tabUrl, type Index, type Node } from "../nodes";
  import { hrefOf } from "../router.svelte";
  import { ctx, defaultTab } from "../stores/ctx.svelte";
  import { proj } from "../stores/experiment.svelte";
  import { api, meId, person, session } from "../stores/session.svelte";
  import { setCollapsed, toggleIn, ui } from "../stores/ui.svelte";
  import Avatar from "./Avatar.svelte";
  import Icon from "./Icon.svelte";
  import InterpTree from "./InterpTree.svelte";
  import Mark from "./Mark.svelte";
  import TicTac from "./TicTac.svelte";

  const PROBE_SEGS = ["Mut. count", "Group fit", "Series fit"], NMR_SEGS = ["Reaction fit", "Series fit"];
  const GROUP_BY = [["rg", "Reaction group"], ["temp", "Temperature"], ["probe", "Probe"], ["none", "None"]] as const;
  const SORT_BY = [["name", "Name"], ["temp", "Temperature"], ["time", "Reaction time"]] as const;

  // trees of experiments other than the open one, fetched when expanded
  let others = $state<Record<string, Index>>({});
  function ixOf(id: string): Index | null { return id === proj.id ? proj.ix : others[id] ?? null; }
  $effect(() => {
    for (const k of ui.popen) {
      const p = session.experiments.find((x) => x.id === k);
      if (p?.loaded && k !== proj.id && !others[k]) api().tree(k).then((t: Tree) => (others = { ...others, [k]: buildIndex(t) }));
    }
  });
  // Open the experiment you go to, and the scope's group, so the current row is visible. Only when
  // they change: reading ui.popen and ui.lopen untracked lets you collapse them again.
  $effect(() => {
    const exp = ctx.experiment;
    if (exp) untrack(() => { if (!ui.popen.includes(exp)) ui.popen = [...ui.popen, exp]; });
  });
  $effect(() => {
    const sc = ctx.scope, exp = ctx.experiment;
    const g = sc?.level === "reaction" ? sc.parent : sc?.level === "group" ? sc : sc?.level === "nmr" ? sc.parent : null;
    if (g) untrack(() => { const k = `${exp}:${gsOf(exp).group}:${g.key}`; if (!ui.lopen.includes(k)) ui.lopen = [...ui.lopen, k]; });
  });

  const gsOf = (id: string) => ui.gs[id] ?? { group: "rg" as const, sort: "name" as const };
  const curTab = (id: string) => (ctx.experiment === id && ctx.isStepTab ? ctx.module : defaultTab(id));

  /** the row link: the step you're on, scoped to the row */
  function href(id: string, n: Node): string {
    const tab = curTab(id);
    if (n.level === "nmr") return tab === "series" ? tabUrl(id, "series", n) : nodeUrl(n);
    if (n.level === "group") return tabUrl(id, tab === "count" || tab === "series" ? tab : "group", n);
    return tabUrl(id, tab === "series" || tab === "group" ? tab : "count", n);
  }
  interface Bucket { key: string; label: string; sub: string; group: Node | null; items: Node[] }
  function buckets(ix: Index, id: string): Bucket[] {
    const gs = gsOf(id);
    const nmrB = ix.series.filter((s) => s.children.some((c) => c.level === "nmr")).map((s) => ({ key: s.key, label: s.name, sub: "NMR", group: s, items: s.children }));
    if (ix.kind === "nmr") return nmrB;
    return [...probeBuckets(ix, gs), ...(ix.kind === "both" ? nmrB : [])];
  }
  function probeBuckets(ix: Index, gs: ReturnType<typeof gsOf>): Bucket[] {
    const sorter = (a: Node, b: Node) =>
      gs.sort === "temp" ? a.rx!.temperature_c - b.rx!.temperature_c || a.name.localeCompare(b.name)
      : gs.sort === "time" ? a.rx!.reaction_time_s - b.rx!.reaction_time_s || a.name.localeCompare(b.name)
      : a.name.localeCompare(b.name, undefined, { numeric: true });
    if (gs.group === "rg") return ix.groups.map((g) => ({ key: g.key, label: g.name, sub: g.sub, group: g, items: [...g.children].sort(sorter) }))
      .sort((a, b) => a.label.localeCompare(b.label, undefined, { numeric: true }));
    const keyOf = gs.group === "temp" ? (n: Node) => `${n.rx!.temperature_c} °C` : gs.group === "probe" ? () => "DMS" : () => "";
    const m = new Map<string, Node[]>();
    for (const n of ix.reactions) { const k = keyOf(n); (m.get(k) ?? m.set(k, []).get(k)!).push(n); }
    return [...m.entries()].map(([k, items]) => ({ key: k, label: k, sub: "", group: null, items: items.sort(sorter) }))
      .sort((a, b) => parseFloat(a.label) - parseFloat(b.label) || a.label.localeCompare(b.label));
  }
  const rxLabel = (n: Node, inGroup: boolean, gs: string) =>
    n.level === "nmr" ? n.name : inGroup && gs === "rg" ? `${n.short} · ${n.sub}` : `${n.short} · ${n.parent?.name ?? ""} · ${n.sub}`;
  const rxSegs = (n: Node) => (n.level === "nmr" ? [n.progress.nmr_kinetic_fit, n.progress.tempgrad] : [n.progress.mut_count, n.progress.timecourse, n.progress.tempgrad]);
  const grpSegs = (n: Node) => (n.level === "series" ? [undefined, n.progress.tempgrad] : [n.progress.mut_count, n.progress.timecourse, n.progress.tempgrad]);

  const changed = (id: string) => gsOf(id).group !== "rg" || gsOf(id).sort !== "name";
  function setGs(id: string, k: "group" | "sort", v: string) { ui.gs = { ...ui.gs, [id]: { ...gsOf(id), [k]: v } as never }; ui.gsOpen = ""; }
  const modeHref = (m: "process" | "interpret") => {
    const exp = ctx.experiment || session.experiments.find((p) => p.loaded)?.id || "";
    const sc = ctx.scope, q = sc ? { [({ reaction: "rx", group: "g", series: "s", nmr: "nx" } as const)[sc.level]]: sc.key } : {};
    return hrefOf(`/p/${exp}/${m === "interpret" ? "interpret" : defaultTab(exp)}`, q);
  };
  const mode = $derived(ctx.mode ?? ui.mode);
  const me = $derived(session.me ? person(meId()) : null);
  const runningHere = (id: string) => (session.experiments.find((p) => p.id === id)?.running_tasks ?? 0) > 0;
  let asSel = $state(typeof localStorage !== "undefined" ? localStorage.getItem("nerd.mock.as") ?? "" : "");
  function viewAs(v: string) { localStorage.setItem("nerd.mock.as", v); location.reload(); }
</script>

{#if ui.leftCollapsed}
  <div class="rail">
    <button class="ricon" onclick={() => setCollapsed("left", false)} title="Open sidebar  [">☰</button>
    <a class="ricon mr {mode === 'process' ? 'on p' : ''}" href={modeHref("process")} title="Process  M"><Icon name="wrench" size={16} /></a>
    <a class="ricon mr {mode === 'interpret' ? 'on i' : ''}" href={modeHref("interpret")} title="Interpret  M"><Icon name="brain" size={16} /></a>
    <span style="height:6px"></span>
    <button class="ricon" onclick={() => (ui.newexp = true)} title="New experiment">＋</button>
    <button class="ricon" onclick={() => (ui.search = true)} title="Search  /">⌕</button>
    <span style="height:8px"></span>
    {#each session.experiments as x (x.id)}
      <a class="ricon {ctx.experiment === x.id ? 'on' : ''}" href="#/p/{x.id}/{mode === 'interpret' ? 'interpret' : defaultTab(x.id)}" title="{x.id} · {x.title}">{x.id.slice(0, 1)}{x.id.slice(-1)}</a>
    {/each}
    <span class="grow"></span>
    {#if me}<button class="ricon" onclick={() => (ui.umenu = !ui.umenu)} title={me.name}><Avatar id={me.id} /></button>{/if}
  </div>
{:else}
  <div class="lb-top"><a class="logo" href="#/">nerd{#if session.me?.version}<span class="ver" title="nerd {session.me.version}">v{session.me.version}</span>{/if}</a><button class="btn ghost sm" onclick={() => setCollapsed("left", true)} title="Close sidebar  [">⇤</button></div>
  <div class="mswitch {mode === 'interpret' ? 'i' : 'p'}" role="tablist" aria-label="Mode">
    <span class="thumb"></span>
    <a href={modeHref("process")} role="tab" aria-selected={mode === "process"} title="Check, fix and accept results  M"><Icon name="wrench" /> Process</a>
    <a href={modeHref("interpret")} role="tab" aria-selected={mode === "interpret"} title="Look at saved results  M"><Icon name="brain" /> Interpret</a>
  </div>
  <div class="lnavs">
    <button class="lnav" onclick={() => (ui.newexp = true)}><span class="ic">＋</span>New experiment</button>
    <button class="lnav" onclick={() => (ui.search = true)}><span class="ic">⌕</span>Search<kbd>/</kbd></button>
  </div>
  {#if mode === "interpret"}
    <InterpTree />
  {:else}
    <div class="lh">Experiments</div>
    <div class="lb-scroll" id="ltree">
      {#each session.experiments as x (x.id)}
        {@const open = ui.popen.includes(x.id)}
        {@const cur = ctx.experiment === x.id}
        {@const ix = ixOf(x.id)}
        {@const gs = gsOf(x.id)}
        <div class="pj {cur ? 'cur' : ''}">
          <div class="ti pjh {cur && !ctx.scope ? 'on' : ''} {ui.gsOpen === x.id ? 'menu' : ''}">
            <button class="tc" onclick={() => (ui.popen = toggleIn(ui.popen, x.id))} aria-label={open ? "Collapse" : "Expand"}>{open ? "▾" : "▸"}</button>
            <a href="#/p/{x.id}/{curTab(x.id)}" class="ellip" title={x.title || x.path}>{x.name}</a>
            {#if runningHere(x.id)}<Mark s="running" />{/if}
            <span class="cntx faint">{changed(x.id) ? "⇅ " : ""}{ix ? ix.nmrs.length + ix.reactions.length : (x.kind === "nmr" ? x.counts.nmr_reactions : x.kind === "both" ? (x.counts.samples ?? 0) + (x.counts.nmr_reactions ?? 0) : x.counts.samples) ?? ""}</span>
            <span class="hov">
              <button onclick={() => (ui.gsOpen = ui.gsOpen === x.id ? "" : x.id)} title="Group and sort">⇅</button>
              <a href="#/p/{x.id}/import" title={x.kind === "nmr" ? "Add NMR reactions" : "Add samples"}>＋</a>
            </span>
          </div>
          {#if ui.gsOpen === x.id}
            <div class="gsmenu">
              <div class="h">Group by</div>
              {#each GROUP_BY as [k, l] (k)}<button class={gs.group === k ? "on" : ""} onclick={() => setGs(x.id, "group", k)}>{l}{#if k === "rg"} <span class="faint">default</span>{/if}</button>{/each}
              <div class="h">Sort by</div>
              {#each SORT_BY as [k, l] (k)}<button class={gs.sort === k ? "on" : ""} onclick={() => setGs(x.id, "sort", k)}>{l}</button>{/each}
            </div>
          {/if}
          {#if open}
            <div class="pjt faint ellip">{x.title} · {person(x.owner).netid}{x.kind === "nmr" ? " · NMR" : ""}{changed(x.id) ? ` · by ${GROUP_BY.find((g) => g[0] === gs.group)![1].toLowerCase()}` : ""}</div>
            {#if !x.loaded}
              <div class="faint" style="padding:4px 10px 8px 28px;font-size:12px">Not readable here. <a href="#/p/{x.id}/count">Why?</a></div>
            {:else if !ix}
              <div class="faint" style="padding:4px 28px;font-size:12px">Loading…</div>
            {:else}
              {#each buckets(ix, x.id) as b (b.key)}
                {#if gs.group === "none" && ix.kind !== "nmr"}
                  {#each b.items as n (n.key)}{@render rxRow(x.id, n, 0, false)}{/each}
                {:else}
                  {@const gk = `${x.id}:${gs.group}:${b.key}`}
                  {@const gopen = ui.lopen.includes(gk)}
                  <div class="ti {b.group && ctx.scope === b.group ? 'on' : ''}" style="padding-left:10px">
                    <button class="tc" onclick={() => (ui.lopen = toggleIn(ui.lopen, gk))} aria-label={gopen ? "Collapse" : "Expand"}>{gopen ? "▾" : "▸"}</button>
                    {#if b.group}
                      <a href={href(x.id, b.group)} class="ellip"><b class={b.group.level === "group" ? "gl" : ""}>{b.label}</b> <span class="faint">{b.sub}</span></a>
                    {:else}
                      <button class="caret-btn ellip" style="flex:1;text-align:left" onclick={() => (ui.lopen = toggleIn(ui.lopen, gk))}><b>{b.label}</b></button>
                    {/if}
                    <span class="faint n">{b.items.length}</span>
                    {#if b.group}<TicTac segs={grpSegs(b.group)} names={b.items[0]?.level === "nmr" ? NMR_SEGS : PROBE_SEGS} />{/if}
                  </div>
                  {#if gopen}{#each b.items as n (n.key)}{@render rxRow(x.id, n, 1, true)}{/each}{/if}
                {/if}
              {/each}
            {/if}
          {/if}
        </div>
      {/each}
    </div>
  {/if}
  <div class="lb-foot">
    {#if me}
      <button class="ubtn {ui.umenu ? 'on' : ''}" onclick={() => (ui.umenu = !ui.umenu)}>
        <Avatar id={me.id} /><span class="grow ellip" style="text-align:left"><b>{me.name}</b><span class="faint" style="display:block;font-size:11px">{session.me?.lab?.name ?? "No lab"}</span></span><span class="faint">⚙</span>
      </button>
    {/if}
  </div>
{/if}
{#if ui.umenu}
  <div class="umenu">
    <a href="#/settings" onclick={() => (ui.umenu = false)}>Settings</a>
    <a href="#/lab" onclick={() => (ui.umenu = false)}>Lab · saved results</a>
    <a href="#/lab?tab=registry" onclick={() => (ui.umenu = false)}>Lab · registry</a>
    <a href="#/" onclick={() => (ui.umenu = false)}>All experiments</a>
    <a href="#/setup" onclick={() => (ui.umenu = false)}>First-run setup</a>
    {#if session.api?.kind === "mock"}
      <hr />
      <div class="faint" style="font-size:11px;padding:4px 10px">Mock data · view as
        <select bind:value={asSel} onchange={() => viewAs(asSel)} aria-label="View as">
          {#each session.me?.people ?? [] as p (p.id)}<option value={p.id} selected={p.id === meId()}>{p.netid}</option>{/each}
        </select>
      </div>
    {/if}
  </div>
{/if}

{#snippet rxRow(id: string, n: Node, depth: number, inGroup: boolean)}
  {@const seqs = n.rx?.samples ?? []}
  {@const multi = seqs.length > 1}
  {@const sk = "seq:" + n.key}
  {@const sopen = ui.lopen.includes(sk)}
  <div class="ti {ctx.scope === n ? 'on' : ''}" style="padding-left:{10 + depth * 14}px">
    {#if multi}<button class="tc" onclick={() => (ui.lopen = toggleIn(ui.lopen, sk))} aria-label="Sequencing samples">{sopen ? "▾" : "▸"}</button>{:else}<span class="tc"></span>{/if}
    <a href={href(id, n)} class="ellip" title={n.name}>{rxLabel(n, inGroup, gsOf(id).group)}</a>
    {#if multi}<span class="cnt" title="{seqs.length} sequencing samples">{seqs.length}×</span>{/if}
    <TicTac segs={rxSegs(n)} names={n.level === "nmr" ? NMR_SEGS : PROBE_SEGS} />
  </div>
  {#if multi && sopen}
    {#each seqs as s (s.id)}
      <div class="ti sq" style="padding-left:{24 + depth * 14}px">
        <span class="tc"></span>
        <a href={nodeUrl(n, s.key === "1" ? {} : { seq: s.key })} class="ellip faint">#{s.key} · {s.run.date} {s.run.sequencer}{s.topup ? " top-up" : ""}</a>
        <TicTac segs={[s.progress.mut_count]} names={["Mut. count"]} />
      </div>
    {/each}
  {/if}
{/snippet}
