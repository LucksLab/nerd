<script lang="ts">
  /**
   * Settings, laid out as VS Code's or the Claude app's: a section list on the left, the sections in the order you meet
   * them (you and the lab, Quest, then each step: mutation count, group fit, series fit, reaction fit), a search, and
   * for each setting a label, what it does, a control, and the level its value comes from (you › experiment › lab ›
   * default). Every value is still the key `nerd config` and `nerd defaults` use.
   */
  import { untrack } from "svelte";
  import type { ApiError } from "../api/http";
  import type { ExecutorCheck, SettingRow, Settings, SetupChecks, StepSpec } from "../api/types";
  import { route } from "../router.svelte";
  import { proj } from "../stores/experiment.svelte";
  import { api, expName, session } from "../stores/session.svelte";
  import { toast } from "../stores/ui.svelte";
  import Mark from "../components/Mark.svelte";
  import { CATALOG, EXECUTOR_HELP, labelOf, type Group } from "../settingsCatalog";

  let s = $state<Settings | null>(null);
  let specs = $state<Record<string, StepSpec>>({});
  let err = $state("");
  // where changes go, as VS Code's User / Workspace: the open experiment's defaults, or the lab's
  const openExp = $derived(proj.id && proj.header?.loaded ? proj.id : "");
  let scope = $state<"experiment" | "lab">(untrack(() => (proj.id && proj.header?.loaded ? "experiment" : "lab")));
  const target = $derived(scope === "experiment" && openExp ? openExp : null);
  const reload = () => api().settings(target).then((x) => (s = x)).catch((e) => (err = (e as Error).message));
  $effect(() => { void target; untrack(() => reload()); });
  $effect(() => {
    untrack(() => {
      for (const step of ["mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit"] as const)
        api().spec(step).then((sp) => (specs = { ...specs, [step]: sp })).catch(() => {});
    });
  });

  // ---------------------------------------------------------------- Quest checks
  let quest = $state<{ state: "idle" | "checking" | "done"; check?: ExecutorCheck }>({ state: "idle" });
  async function test() {
    quest = { state: "checking" };
    try { quest = { state: "done", check: await api().checkExecutor("quest") }; }
    catch (e) { quest = { state: "done", check: { ok: false, host: "quest", user: "", message: (e as Error).message, checked_at: "" } }; }
  }
  let full = $state<SetupChecks | null>(null), fullBusy = $state(false);
  async function fullCheck() { fullBusy = true; try { full = await api().setupChecks("quest"); } catch (e) { full = { summary: [(e as Error).message], checks: [], executor: null }; } finally { fullBusy = false; } }
  const bad = (line: string) => /not set up|fail|could not|cannot|not readable|missing/i.test(line);

  // ---------------------------------------------------------------- you and the lab
  let name = $state(untrack(() => session.me?.person.name ?? "")), netid = $state(untrack(() => session.me?.person.netid ?? ""));
  async function saveYou() {
    try { await api().saveIdentity(name.trim(), netid.trim()); session.me = await api().me(); toast({ icon: "✓", title: "Saved who you are" }); }
    catch (e) { toast({ icon: "!", title: "Couldn't save", body: (e as Error).message }, 8000); }
  }
  async function chooseLab() {
    try {
      const f = await api().chooseFolder();
      if (!f) return;
      await api().joinLab(f.path); session.me = await api().me(); s = await api().settings(target);
      toast({ icon: "✓", title: "Joined the lab", body: f.path });
    } catch (e) { toast({ icon: "!", title: "Couldn't join the lab", body: (e as Error).message }, 8000); }
  }

  // ---------------------------------------------------------------- the rows, by section
  const rowsOf = (section: string) => s?.sections.find((x) => x.section === section)?.rows ?? [];
  const executors = $derived((s?.sections ?? []).filter((x) => x.section.startsWith("executor ")).map((x) => x.section.slice(9)));
  type Item = { section: string; row: SettingRow; label: string; help: string; kind: string; choices: string[] | null; unit: string };
  function item(section: string, row: SettingRow): Item {
    const step = section.endsWith(" defaults") ? section.slice(0, -9) : null;
    const f: any = step ? specs[step]?.properties[row.key] : null;
    const kind = f?.["x-kind"] ?? (row.value === "true" || row.value === "false" ? "bool" : "str");
    return { section, row, label: labelOf(row.key), help: f?.description ?? EXECUTOR_HELP[row.key] ?? "", kind,
      choices: Array.isArray(f?.enum) ? f.enum.map(String) : null, unit: f?.["x-unit"] ?? "" };
  }
  /** each group of the catalog: its rows, in the catalog's order, then the rest of its section's rows (advanced) */
  function groupItems(g: Group): { main: Item[]; more: Item[] } {
    const rows = rowsOf(g.section);
    const taken = new Set<string>();
    const pick = (keys: string[]) => keys.flatMap((k) => { const r = rows.find((x) => x.key === k); if (!r) return []; taken.add(k); return [item(g.section, r)]; });
    const main = pick(g.keys);
    const more = g.rest ? rows.filter((r) => !taken.has(r.key) && !(g.skip ?? []).includes(r.key) && !CATALOG.some((o) => o !== g && o.section === g.section && o.keys.includes(r.key))).map((r) => item(g.section, r)) : pick(g.more ?? []);
    return g.keys.length ? { main, more } : { main: more, more: [] };
  }

  // ---------------------------------------------------------------- search and the section list
  let search = $state(untrack(() => route.q.q ?? ""));
  const q = $derived(search.trim().toLowerCase());
  const hit = (i: Item) => !q || [i.label, i.row.key, i.help, i.row.value].some((t) => t.toLowerCase().includes(q));
  const NAV = [
    { id: "you", title: "You and the lab", sub: "name, NetID, lab folder" },
    { id: "quest", title: "Quest", sub: "connection, jobs, folders" },
    { id: "mut_count", title: "Mutation count", sub: "ShapeMapper" },
    { id: "timecourse", title: "Group fit", sub: "time courses, k_deg" },
    { id: "tempgrad", title: "Series fit", sub: "Arrhenius, melts" },
    { id: "nmr_kinetic_fit", title: "Reaction fit", sub: "NMR kinetics" },
  ];
  // the section list: a click scrolls to it (not in the URL: a URL change scrolls the page back to the top)
  let cur = $state("you");
  function jump(id: string) {
    cur = id;
    document.getElementById("set-" + id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  }
  const where = $derived(target ? `this experiment's defaults (${expName(target)})` : session.me?.lab ? `the lab's lab.toml (${session.me.lab.name}), for everyone, after you confirm` : "your settings");

  // ---------------------------------------------------------------- saving
  /** Save a changed value: step defaults go to the experiment (else the lab); an executor's personal fields to your
   *  user config. A change to the shared lab file asks first. An empty value removes it, so the level below applies. */
  async function save(section: string, key: string, value: string, el?: HTMLInputElement | HTMLSelectElement) {
    if (el) el.disabled = true;
    try {
      try { await api().saveSetting(section, key, value, false, target); }
      catch (e) {
        if ((e as ApiError).type !== "LabWriteNotConfirmed") throw e;
        if (!confirm(`${(e as Error).message}\n\nEveryone in the lab gets this value. Save it?`)) { s = await api().settings(target); return; }
        await api().saveSetting(section, key, value, true, target);
      }
      s = await api().settings(target);
      toast({ icon: "✓", title: `Saved ${labelOf(key)}`, body: value === "" ? "Reset: the level below applies." : `${key} = ${value}` });
    } catch (e) {
      s = await api().settings(target).catch(() => s);
      toast({ icon: "!", title: `Couldn't save ${labelOf(key)}`, body: (e as Error).message }, 8000);
    } finally { if (el) el.disabled = false; }
  }
  const SRC: Record<string, [string, string]> = {
    you: ["You", "your user config (~/.config/nerd/config.toml)"], experiment: ["Experiment", "this experiment's .nerd/experiment.toml"],
    lab: ["Lab", "the lab's lab.toml"], "built-in": ["Default", "nerd's default"],
  };
</script>

{#snippet setting(i: Item)}
  {@const r = i.row}
  {@const set = r.source !== "built-in"}
  <!-- the bar marks a value set where changes now go (this tab), as VS Code marks a modified setting -->
  {@const here = r.source === (target ? "experiment" : "lab")}
  <div class="st-row" class:set={here || r.source === "you"} data-key={r.key}>
    <div class="st-text">
      <div class="st-label">{i.label}{#if set}<span class="st-src {r.source}" title="Set in {SRC[r.source]?.[1] ?? r.source}{r.overrides ? ` (replaces ${r.overrides})` : ''}">{SRC[r.source]?.[0] ?? r.source}</span>{/if}</div>
      {#if i.help}<div class="st-help">{i.help}</div>{/if}
      <div class="st-key mono">{r.key}{#if r.overrides}<span class="faint"> · replaces {r.overrides}</span>{/if}</div>
    </div>
    <div class="st-ctl">
      {#if i.kind === "bool"}
        <label class="switch" title={r.value === "true" ? "On" : "Off"}><input type="checkbox" checked={r.value === "true"} onchange={(e) => save(i.section, r.key, e.currentTarget.checked ? "true" : "false", e.currentTarget)} aria-label={i.label} /><span></span></label>
      {:else if i.choices}
        <select class="input sm" value={r.value} onchange={(e) => save(i.section, r.key, e.currentTarget.value, e.currentTarget)} aria-label={i.label}>
          <option value="">(not set)</option>{#each i.choices as c (c)}<option value={c}>{c}</option>{/each}
        </select>
      {:else}
        <span class="row" style="gap:4px"><input class="input sm mono" value={r.value} placeholder="not set" onchange={(e) => save(i.section, r.key, e.currentTarget.value, e.currentTarget)} aria-label={i.label} title="Change it and press Enter (or leave the field) to save" />{#if i.unit}<span class="faint">{i.unit}</span>{/if}</span>
      {/if}
      {#if here && i.section.endsWith(" defaults")}<button class="btn linkish st-reset" onclick={() => save(i.section, r.key, "")} title="Remove it here, so the level below applies">reset</button>{/if}
    </div>
  </div>
{/snippet}

{#snippet group(g: Group)}
  {@const it = groupItems(g)}
  {@const main = it.main.filter(hit)}
  {@const more = it.more.filter(hit)}
  {#if main.length || more.length}
    <div class="st-group">
      {#if g.title}<h3 class="st-gh">{g.title}</h3>{/if}
      {#if g.note && !q}<div class="st-note">{g.note}</div>{/if}
      {#each main as i (i.row.key)}{@render setting(i)}{/each}
      {#if more.length}
        <details class="st-more" open={!!q}><summary>{g.moreTitle ?? "Advanced"} <span class="faint">· {more.length}</span></summary>{#each more as i (i.row.key)}{@render setting(i)}{/each}</details>
      {/if}
    </div>
  {/if}
{/snippet}

<div class="st-wrap">
  <nav class="st-nav" aria-label="Settings sections">
    <h1 style="margin:0 0 10px">Settings</h1>
    {#each NAV as n (n.id)}
      <button class="st-nl" class:on={cur === n.id} onclick={() => jump(n.id)}><b>{n.title}</b><span>{n.sub}</span></button>
    {/each}
    {#each executors.filter((x) => x !== "quest") as x (x)}<button class="st-nl" class:on={cur === "ex-" + x} onclick={() => jump("ex-" + x)}><b>Executor {x}</b><span>jobs elsewhere</span></button>{/each}
  </nav>
  <div class="st-main">
    <div class="st-top">
      <input class="input st-search" type="search" placeholder="Search settings (a name, a key, a value)" bind:value={search} aria-label="Search settings" />
      <div class="st-scopebar">
        <div class="st-tabs" role="tablist" aria-label="Where changes go">
          <button role="tab" aria-selected={scope === "lab"} class:on={scope === "lab"} onclick={() => (scope = "lab")}>Lab</button>
          <button role="tab" aria-selected={scope === "experiment"} class:on={scope === "experiment"} disabled={!openExp} onclick={() => (scope = "experiment")} title={openExp ? "" : "Open an experiment to change its defaults"}>Experiment{openExp ? `: ${expName(openExp)}` : ""}</button>
        </div>
        <div class="faint st-scope">Changes go to <b>{where}</b>; your own Quest login always goes to your settings. A value set at a higher level wins: you › experiment › lab › default.</div>
      </div>
    </div>
    {#if err}<div class="notice warn">{err}</div>{/if}

    <section class="st-sec" id="set-you">
      <h2>You and the lab</h2>
      {#if !q || "name netid lab folder you".includes(q)}
        <div class="st-group">
          <div class="st-row">
            <div class="st-text"><div class="st-label">Name and NetID</div><div class="st-help">They mark every result you make; the NetID fills {"{user}"} in Quest paths.</div><div class="st-key mono">user.name · user.netid</div></div>
            <div class="st-ctl"><input class="input sm" bind:value={name} aria-label="Name" style="width:150px" /><input class="input sm mono" bind:value={netid} aria-label="NetID" style="width:90px" /><button class="btn sm" onclick={saveYou} disabled={name === (session.me?.person.name ?? "") && netid === (session.me?.person.netid ?? "")}>Save</button></div>
          </div>
          <div class="st-row">
            <div class="st-text"><div class="st-label">Lab folder</div><div class="st-help">The lab's shared Dropbox folder, with lab.toml: it brings the Quest allocation, ShapeMapper image, step defaults, QC thresholds and the registry.</div><div class="st-key mono">{session.me?.lab?.path ?? "no lab joined"}</div></div>
            <div class="st-ctl"><span class="faint">{session.me?.lab?.name ?? "none"}</span><button class="btn sm" onclick={chooseLab}>Choose…</button></div>
          </div>
          <div class="st-row">
            <div class="st-text"><div class="st-label">First-run setup</div><div class="st-help">Go through who you are, the lab and Quest again, as on the first run.</div></div>
            <div class="st-ctl"><a class="btn sm" href="#/setup">Open</a></div>
          </div>
        </div>
      {/if}
    </section>

    <section class="st-sec" id="set-quest">
      <h2>Quest</h2>
      {#if !executors.includes("quest")}
        <div class="notice">Nothing defines Quest yet. <a href="#/setup?s=3">Set up the Quest connection</a>.</div>
      {:else}
        {#if !q}
          <div class="st-check">
            <button class="btn sm" onclick={test} disabled={quest.state === "checking"}>Test connection</button>
            <button class="btn ghost sm" onclick={fullCheck} disabled={fullBusy} title="nerd executor test quest: SSH, Slurm, folders, Singularity, the ShapeMapper image (~30 s)">{fullBusy ? "Checking…" : "Full check"}</button>
            <span class="muted row" style="gap:4px">{#if quest.state === "checking"}<span class="mk run"></span> checking…{:else if quest.check}<Mark s={quest.check.ok ? "completed" : "failed"} /> {quest.check.ok ? `Connected to ${quest.check.host} as ${quest.check.user}` : quest.check.message}{/if}</span>
          </div>
          {#if full}<ul class="setup-checks">{#each full.summary as line (line)}<li><Mark s={bad(line) ? "failed" : /not checked|none joined/i.test(line) ? "notrun" : "completed"} /> {line}</li>{/each}</ul>{/if}
        {/if}
        {#each CATALOG.filter((g) => g.nav === "quest") as g (g.title)}{@render group(g)}{/each}
      {/if}
    </section>

    {#each ["mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit"] as step (step)}
      {@const n = NAV.find((x) => x.id === step)!}
      <section class="st-sec" id="set-{step}">
        <h2>{n.title} <span class="faint st-h2sub">{step}</span></h2>
        {#if !q}<div class="st-note">Defaults for every <span class="mono">{step}</span> run; a run can still change them (Run dialog, or <span class="mono">--set KEY=VALUE</span>).</div>{/if}
        {#each CATALOG.filter((g) => g.nav === step) as g (g.section + g.title)}{@render group(g)}{/each}
      </section>
    {/each}

    {#each executors.filter((x) => x !== "quest") as x (x)}
      <section class="st-sec" id="set-ex-{x}">
        <h2>Executor {x}</h2>
        {@render group({ nav: "", section: "executor " + x, title: "", keys: [], rest: true, moreTitle: "Fields" })}
      </section>
    {/each}
    {#if !s && !err}<div class="loading">Loading…</div>{/if}
  </div>
</div>
