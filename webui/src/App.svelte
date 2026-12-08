<script lang="ts">
  import { onMount } from "svelte";
  import { makeApi } from "./lib/api";
  import { nodeUrl, PARAM } from "./lib/nodes";
  import { nextUp, STEPS_OF } from "./lib/queue";
  import { go, hrefOf, route } from "./lib/router.svelte";
  import { ctx, defaultTab } from "./lib/stores/ctx.svelte";
  import { keys } from "./lib/stores/keys.svelte";
  import { openExperiment, proj, stagedGroups } from "./lib/stores/experiment.svelte";
  import { boot, session } from "./lib/stores/session.svelte";
  import { setCollapsed, ui } from "./lib/stores/ui.svelte";
  import ActionBar from "./lib/components/ActionBar.svelte";
  import HelpDialog from "./lib/components/HelpDialog.svelte";
  import EmptyExperiment from "./lib/components/EmptyExperiment.svelte";
  import NewExperimentDialog from "./lib/components/NewExperimentDialog.svelte";
  import NewSamplesWindow from "./lib/components/NewSamplesWindow.svelte";
  import Resizer from "./lib/components/Resizer.svelte";
  import RightPanel from "./lib/components/RightPanel.svelte";
  import RunDialog from "./lib/components/RunDialog.svelte";
  import SearchDialog from "./lib/components/SearchDialog.svelte";
  import Sidebar from "./lib/components/Sidebar.svelte";
  import Tip from "./lib/components/Tip.svelte";
  import Toasts from "./lib/components/Toasts.svelte";
  import TopBar from "./lib/components/TopBar.svelte";
  import CountList from "./lib/routes/CountList.svelte";
  import CountPage from "./lib/routes/CountPage.svelte";
  import GroupList from "./lib/routes/GroupList.svelte";
  import GroupPage from "./lib/routes/GroupPage.svelte";
  import History from "./lib/routes/History.svelte";
  import Home from "./lib/routes/Home.svelte";
  import Interpret from "./lib/routes/Interpret.svelte";
  import Lab from "./lib/routes/Lab.svelte";
  import NotLoaded from "./lib/routes/NotLoaded.svelte";
  import ReactionList from "./lib/routes/ReactionList.svelte";
  import ReactionPage from "./lib/routes/ReactionPage.svelte";
  import SeriesList from "./lib/routes/SeriesList.svelte";
  import SeriesPage from "./lib/routes/SeriesPage.svelte";
  import Settings from "./lib/routes/Settings.svelte";
  import Setup from "./lib/routes/Setup.svelte";

  let ready = $state(false);
  onMount(async () => {
    try { await boot(await makeApi()); } catch (e) { session.error = (e as Error).message; }
    if (import.meta.env.DEV) (window as unknown as Record<string, unknown>).__nerd = { session, proj, ui };
    ready = true;
  });

  // first run (no NetID yet): the setup screens, as `nerd setup` would ask
  $effect(() => { if (ready && session.me?.setup_needed && (route.parts[0] ?? "") === "") go("#/setup"); });
  // the experiment in the URL is the open one
  $effect(() => { if (ready && ctx.experiment) openExperiment(ctx.experiment); });
  // body classes drive the prototype's CSS
  $effect(() => {
    const b = document.body.classList;
    b.toggle("lc", ui.leftCollapsed); b.toggle("rc", ui.rightCollapsed); b.toggle("setup", ctx.module === "setup");
    b.toggle("m-proc", ctx.mode === "process"); b.toggle("m-interp", ctx.mode === "interpret");
  });
  // the sidebars' widths (dragged with their edges), for #app's grid and what sits beside them
  $effect(() => {
    const r = document.documentElement.style;
    r.setProperty("--lw", ui.leftW + "px"); r.setProperty("--rw", ui.rightW + "px");
  });
  $effect(() => { if (ctx.mode && ctx.module !== "history") ui.mode = ctx.mode; });
  $effect(() => { if (ctx.experiment && ctx.isStepTab) ui.lastTab[ctx.experiment] = ctx.module; });
  // a different table clears the selection
  $effect(() => { const k = ctx.experiment + "/" + ctx.module; if (ui.selTab !== k) { ui.selection = []; ui.selTab = k; } });
  // scroll to the top when the page changes
  let view = $state<HTMLElement | null>(null);
  $effect(() => { void route.parts.join("/"); void route.q.g; void route.q.rx; void route.q.s; void route.q.nx; void route.q.d; view?.scrollTo(0, 0); });

  const OWN = { count: "reaction", group: "group", series: "series", reaction: "nmr" } as const;
  const page = $derived.by(() => {
    if (!ready) return "loading";
    if (route.parts[0] !== "p") return route.parts[0] || "home";
    if (proj.id !== ctx.experiment || proj.loading) return "loading";
    if (!proj.header?.loaded) return "notloaded";
    if (!proj.ix) return "loading";
    const m = ctx.module, sc = ctx.scope;
    if (m === "interpret" || m === "history" || m === "import") return m;
    // nothing imported yet: say so on every step tab
    if (m in OWN && !proj.ix.reactions.length && !proj.ix.nmrs.length) return "empty";
    if (m in OWN) {
      const own = sc && sc.level === OWN[m as keyof typeof OWN];
      return own && (route.q.d || m === "count" || m === "reaction") ? m + "-page" : m + "-list";
    }
    return "missing";
  });
  $effect(() => { if (page === "missing") location.replace(`#/p/${ctx.experiment}/${defaultTab(ctx.experiment)}`); });

  function toggleMode() {
    const exp = ctx.experiment || session.experiments.find((p) => p.loaded)?.id;
    if (!exp) return;
    const sc = ctx.scope, q = sc ? { [PARAM[sc.level]]: sc.key } : {};
    go(hrefOf(`/p/${exp}/${ctx.mode === "interpret" ? defaultTab(exp) : "interpret"}`, q));
  }
  function onKey(e: KeyboardEvent) {
    if (ui.search) return;
    const t = e.target as HTMLElement;
    if (t.matches?.("input, textarea, select, [contenteditable=true]")) { if (e.key === "Escape") t.blur(); return; }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "Escape") {
      if (ctx.module === "import" && !ui.umenu && !route.q.run && !document.querySelector(".modal-bg")) { go(`#/p/${ctx.experiment}/${defaultTab(ctx.experiment)}`); return; }
      if (route.q.run) go(hrefOf("/" + route.parts.join("/"), { ...route.q, run: "", on: "", uses: "", all: "", set: "", ex: "", where: "" }));
      ui.newexp = false; ui.umenu = false; ui.gsOpen = ""; ui.help = false; ui.igbOpen = false; ui.logFor = "";
      return;
    }
    if (route.q.run || ui.newexp || ctx.module === "import") return;
    if (e.key === "/") { e.preventDefault(); ui.search = true; return; }
    if (e.key === "?") { ui.help = !ui.help; return; }
    if (e.key === "[") { setCollapsed("left", !ui.leftCollapsed); return; }
    if (e.key === "]") { setCollapsed("right", !ui.rightCollapsed); return; }
    if (e.key === "m" || e.key === "M") { toggleMode(); return; }
    if (!ctx.loaded || !proj.ix) return;
    if ((e.key === "n" || e.key === "N") && ctx.mode === "process") {
      if (keys.nextUp) { keys.nextUp(); return; }
      const nx = nextUp(proj.ix, ctx.module, stagedGroups());
      if (nx) go(nx.href);
      return;
    }
    if ((e.key === "a" || e.key === "A") && keys.accept) { e.preventDefault(); keys.accept(); return; }
    if (e.key === "ArrowLeft" && keys.prev) { e.preventDefault(); keys.prev(); return; }
    if (e.key === "ArrowRight" && keys.next) { e.preventDefault(); keys.next(); return; }
    if (["1", "2", "3"].includes(e.key) && ctx.mode === "process") {
      const k = STEPS_OF(proj.ix.kind)[+e.key - 1];
      if (k) { const sc = ctx.scope; go(hrefOf(`/p/${ctx.experiment}/${k}`, sc ? { [PARAM[sc.level]]: sc.key } : {})); }
    }
  }
  function onClick(e: MouseEvent) {
    const t = e.target as HTMLElement;
    if (ui.gsOpen && !t.closest(".gsmenu") && !t.closest(".hov")) ui.gsOpen = "";
    if (ui.umenu && !t.closest(".umenu") && !t.closest(".ubtn") && !t.closest(".ricon")) ui.umenu = false;
    if (ui.igbOpen && !t.closest(".gsmenu") && !t.closest(".lh")) ui.igbOpen = false;
  }
  void nodeUrl;
</script>

<svelte:window onkeydown={onKey} onclick={onClick} />

<div id="app" class:lc={ui.leftCollapsed} class:rc={ui.rightCollapsed} class:setup={ctx.module === "setup"}>
  <header id="top"><TopBar /></header>
  <aside id="left"><Sidebar /><Resizer side="left" /></aside>
  <div id="center">
    <main id="view" bind:this={view} class:full={page.endsWith("-page")}>
      {#if session.error}
        <div class="notice warn">Can't reach nerd: {session.error}</div>
      {:else if page === "loading"}
        <div class="loading">Loading…</div>
      {:else if page === "home"}<Home />
      {:else if page === "setup"}<Setup />
      {:else if page === "settings"}<Settings />
      {:else if page === "lab"}<Lab />
      {:else if page === "notloaded"}<NotLoaded />
      {:else if page === "interpret"}<Interpret />
      {:else if page === "history"}<History />
      {:else if page === "import"}
        <!-- New samples opens as a window over the experiment -->
        {#if !proj.ix?.reactions.length && !proj.ix?.nmrs.length}<EmptyExperiment />{:else if ctx.kind === "nmr"}<ReactionList />{:else}<CountList />{/if}
      {:else if page === "empty"}<EmptyExperiment />
      {:else if page === "count-list"}<CountList />
      {:else if page === "count-page"}<CountPage />
      {:else if page === "group-list"}<GroupList />
      {:else if page === "group-page"}<GroupPage />
      {:else if page === "series-list"}<SeriesList />
      {:else if page === "series-page"}<SeriesPage />
      {:else if page === "reaction-list"}<ReactionList />
      {:else if page === "reaction-page"}<ReactionPage />
      {:else}<div class="empty">Nothing here. <a href="#/">All experiments</a></div>{/if}
    </main>
  </div>
  <aside id="right"><Resizer side="right" /><RightPanel /></aside>
</div>
{#if page === "import"}<NewSamplesWindow />{/if}
<RunDialog />
<ActionBar />
<Toasts />
<Tip />
<SearchDialog />
<NewExperimentDialog />
<HelpDialog />
