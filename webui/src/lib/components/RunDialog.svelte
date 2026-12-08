<script lang="ts">
  /** Run: On, Uses, Settings (from the step's spec), Where (Quest checked when chosen). State lives in the URL. */
  import type { ExecutorCheck, Step, StepSpec } from "../api/types";
  import { STEPNAME } from "../format";
  import { LEVEL_NAME, type Node } from "../nodes";
  import { route, setQ } from "../router.svelte";
  import { proj, versionsOf } from "../stores/experiment.svelte";
  import { api, meId, netid, session, vlabel } from "../stores/session.svelte";
  import { toast, ui } from "../stores/ui.svelte";
  import GlobalSites from "./GlobalSites.svelte";
  import Mark from "./Mark.svelte";

  const q = $derived(route.q);
  const step = $derived(q.run as Step | undefined);
  const keys = $derived((q.on ?? "").split(",").filter(Boolean));
  const on = $derived([...new Set(keys.map((k) => proj.ix?.nodes.get(k.split("#")[0])).filter(Boolean) as Node[])]);
  /** what the run makes results for: sequencing samples for mut_count, else the nodes */
  const subjects = $derived.by(() => {
    if (step !== "mut_count") return on.map((n) => ({ id: n.id, label: n.name }));
    return keys.flatMap((k) => {
      const [nk, seq] = k.split("#"), n = proj.ix?.nodes.get(nk);
      if (!n) return [];
      if (n.level === "reaction") { const s = n.rx!.samples.find((x) => x.key === (seq ?? "1")) ?? n.rx!.samples[0]; return [{ id: s.id, label: `${n.short} #${s.key}` }]; }
      return n.children.flatMap((c) => c.rx!.samples.map((s) => ({ id: s.id, label: `${c.short} #${s.key}` })));
    });
  });
  const set = $derived(q.set ? Object.fromEntries(q.set.split(";").map((kv) => kv.split(":"))) as Record<string, string> : {});
  const ex = $derived(new Set((q.ex ?? "").split(",").filter(Boolean)));
  const where = $derived((q.where || (step === "mut_count" ? "quest" : "local")) as "local" | "quest");
  const reactionsUsed = $derived(step === "timecourse" ? on.flatMap((g) => g.children) : []);

  let spec = $state<StepSpec | null>(null);
  // A run opened from its URL can come before the session's API is ready.
  $effect(() => { if (step && session.api) api().spec(step).then((s) => (spec = s)); });
  const fields = $derived(spec ? Object.entries(spec.properties) : []);
  const changed = $derived(Object.entries(set).filter(([k, v]) => spec?.properties[k] && spec.properties[k].default !== v));

  let check = $state<ExecutorCheck | null>(null), checking = $state(false);
  function recheck() { checking = true; check = null; api().checkExecutor("quest").then((c) => { check = c; checking = false; }); }
  $effect(() => { if (step && where === "quest" && !check && !checking) recheck(); });
  $effect(() => { if (!step) { check = null; } });

  /**
   * Group fit: the global round's bases and minimum round-1 R² (GlobalSites). Unless changed, A and C only, and
   * R² ≥ 0.5. ?gb= holds the bases (ACGU for all four); ?r2=any for no threshold.
   */
  const DEFAULT_BASES = "AC", DEFAULT_R2 = "0.5";
  const globalBases = $derived(((q.gb || DEFAULT_BASES) as string).toUpperCase().replace(/[^ACGU]/g, "") || DEFAULT_BASES);
  const globalR2 = $derived(q.r2 === "any" ? "" : (q.r2 ?? "") === "" ? DEFAULT_R2 : String(q.r2));
  const globalSet = $derived.by(() => {
    if (step !== "timecourse") return {};
    const out: Record<string, unknown> = {};
    const gb = globalBases;
    if (gb) out["engine_options.global_filters.bases"] = [...gb];
    const r2 = Number(globalR2);
    if (globalR2 !== "" && Number.isFinite(r2) && r2 >= 0 && r2 <= 1) out["engine_options.global_filters.r2_threshold"] = r2;
    return out;
  });
  const body = $derived(step ? { step, subjects: subjects.map((s) => s.id), set: { ...Object.fromEntries(changed), ...globalSet }, uses: {}, exclude: reactionsUsed.filter((r) => ex.has(r.key)).map((r) => r.id), outliers: [], executor: where, force: false, dry_run: true } : null);
  let cli = $state("");
  /** why the server refuses this run (from the dry run), shown before Run is pressed */
  let refused = $state("");
  $effect(() => {
    if (!body || !proj.id) return;
    refused = "";
    api().dryRun(proj.id, body).then((d) => (cli = d.commands[0] ?? "")).catch((e) => { cli = ""; refused = (e as Error).message; });
  });
  const nextV = (id: string) => `${netid(meId())} v${versionsOf(id).filter((r) => r.owner === meId()).length + 1}`;
  const versions = $derived([...new Set(subjects.map((s) => nextV(s.id)))]);

  function setField(k: string, v: string) {
    const s = { ...set, [k]: v };
    setQ({ set: Object.entries(s).map(([a, b]) => `${a}:${b}`).join(";") });
  }
  function toggleEx(k: string) { const s = new Set(ex); if (s.has(k)) s.delete(k); else s.add(k); setQ({ ex: [...s].join(",") }); }
  function close() { setQ({ run: "", on: "", uses: "", all: "", set: "", ex: "", where: "", gb: "", r2: "" }); }
  let busy = $state(false);
  async function submit() {
    if (!body) return;
    busy = true;
    try {
      await api().run(proj.id, { ...body, dry_run: false });
      ui.selection = [];
      close();
      toast({ icon: "▶", title: `${STEPNAME[step!]} started`, body: `${subjects.length} result${subjects.length > 1 ? "s" : ""} ${where === "quest" ? "as Quest jobs" : "on this computer"}. Follow it in Tasks.` });
    } catch (e) {
      toast({ icon: "✕", title: "Couldn't start the run", body: (e as Error).message });
    }
    busy = false;
  }
  const disabled = $derived(!on.length || busy || !!refused || (where === "quest" && !check?.ok));
</script>

<div id="scrim" class={step ? "open" : ""} onclick={close} role="presentation"></div>
<div id="sheet" class={step ? "open" : ""} role="dialog" aria-label="Run" aria-hidden={!step}>
  {#if step}
    <div class="sh-head">
      <div><div class="faint" style="font-size:12px">Run</div><h2 style="margin:0">{STEPNAME[step]} <span class="faint mono" style="font-size:12px;font-weight:400">{step}</span></h2></div>
      <button class="btn ghost" onclick={close} aria-label="Close">✕</button>
    </div>
    <div class="sh-body">
      <section>
        <h4>On</h4>
        <div class="row wrap" style="gap:6px">{#each on as n (n.id)}<span class="tag">{n.level === "reaction" ? n.name.slice(0, 22) : n.name}</span>{/each}</div>
        <div class="faint" style="margin-top:4px">{on.length} {LEVEL_NAME[on[0]?.level ?? "group"]}{on.length > 1 && on[0]?.level !== "series" ? "s" : ""}{step === "mut_count" ? ` · ${subjects.length} sequencing samples, each counted on its own` : step === "timecourse" ? ` · ${reactionsUsed.length - [...ex].length} reactions` : ""}</div>
      </section>
      {#if step === "timecourse" || step === "tempgrad"}
        <section>
          <h4>Uses</h4>
          <div>{step === "timecourse" ? `One mut count per reaction, the most recent version${ex.size ? `, leaving out ${ex.size}` : ""}.` : "The most recent group fit of each reaction group in the series."}
            <button class="btn linkish" onclick={() => setQ({ uses: q.uses ? "" : 1 })}>{q.uses ? "Done" : "Change…"}</button></div>
          {#if q.uses && step === "timecourse"}
            <table class="t" style="margin-top:8px"><tbody>
              {#each reactionsUsed as r (r.id)}
                {@const vs = versionsOf(r.id, "mut_count")}
                <tr class={ex.has(r.key) ? "off" : ""}>
                  <td><input type="checkbox" checked={!ex.has(r.key)} onchange={() => toggleEx(r.key)} title="Include this reaction" /></td>
                  <td class="mono" style="font-size:11px">{r.name.slice(0, 24)}</td>
                  <td>{#if vs.length}<select class="input sm" aria-label="Version">{#each vs as v, i (v.id)}<option>{vlabel(v)}{i === 0 ? " · most recent" : ""}</option>{/each}</select>{:else}<span class="fail-t">no mut count</span>{/if}</td>
                  <td>{#if vs[0]}<Mark s={vs[0].qc.status} />{/if}</td>
                </tr>
              {/each}
            </tbody></table>
          {/if}
          {#if q.uses && step === "tempgrad"}
            <table class="t" style="margin-top:8px"><tbody>
              {#each on.flatMap((s) => s.children) as g (g.id)}
                {@const vs = versionsOf(g.id)}
                <tr><td><input type="checkbox" checked={vs.length > 0} disabled={!vs.length} /></td><td>{g.name}</td>
                  <td>{#if vs.length}<select class="input sm" aria-label="Version">{#each vs as v, i (v.id)}<option>{vlabel(v)}{i === 0 ? " · most recent" : ""}</option>{/each}</select>{:else}<span class="faint">no fit</span>{/if}</td></tr>
              {/each}
            </tbody></table>
          {/if}
        </section>
      {/if}
      {#if step === "timecourse"}<GlobalSites groups={on} gb={globalBases} r2={globalR2} defaults={!q.gb && !q.r2} />{/if}
      <section>
        <h4>Settings</h4>
        <div>
          {#if changed.length}{#each changed as [k, v] (k)}<b>{k}</b> {v} <span class="faint">(default {spec?.properties[k].default || "blank"})</span><br />{/each}{:else}Lab and experiment defaults.{/if}
          <button class="btn linkish" onclick={() => setQ({ all: q.all ? "" : 1 })}>{q.all ? "Hide" : `Show all ${fields.length}`}</button>
        </div>
        {#if q.all}
          <div class="col" style="gap:8px;margin-top:10px">
            {#each fields as [k, f] (k)}
              <label class="srow">
                <span class="k">{k}{#if set[k] !== undefined && set[k] !== f.default} <span class="diffmark">●</span>{/if}</span>
                <span class="row" style="gap:6px"><input class="input tabnum" value={set[k] ?? f.default} onchange={(e) => setField(k, (e.target as HTMLInputElement).value)} style="width:170px" />{#if f["x-unit"]}<span class="faint">{f["x-unit"]}</span>{/if}</span>
                <span class="faint h">{f.description} <span class="faint">· from {f["x-source"]}</span></span>
              </label>
            {/each}
          </div>
        {/if}
      </section>
      <section>
        <h4>Where</h4>
        <div class="seg"><button class={where === "local" ? "on" : ""} onclick={() => setQ({ where: "local" })}>This computer</button><button class={where === "quest" ? "on" : ""} onclick={() => setQ({ where: "quest" })}>Quest</button></div>
        {#if where === "local"}
          <div class="qstat faint">Runs here, {subjects.length > 1 ? "one after another" : "now"}</div>
        {:else if checking || !check}
          <div class="qstat"><span class="mk run"></span> Checking the connection to Quest…</div>
        {:else if check.ok}
          <div class="qstat"><Mark s="completed" /> Quest connected as {check.user} · {subjects.length} job{subjects.length > 1 ? "s" : ""} will queue · {check.message} <button class="btn linkish" onclick={recheck}>check again</button></div>
        {:else}
          <div class="qstat notice warn">Can't reach Quest: {check.message} <button class="btn linkish" onclick={recheck}>check again</button></div>
        {/if}
      </section>
    </div>
    <div class="sh-foot">
      {#if refused}<div class="notice warn" style="margin-bottom:8px">Can't run this yet: {refused}</div>{/if}
      <div>Makes <b>{subjects.length} {STEPNAME[step].toLowerCase()} result{subjects.length > 1 ? "s" : ""}</b> ({versions.slice(0, 2).join(", ")}{versions.length > 2 ? "…" : ""}) {where === "quest" ? `as ${subjects.length} Quest jobs` : "on this computer"}.</div>
      <div class="row" style="margin-top:10px">
        <span class="faint mono ellip grow" title={cli}>›_ {cli}</span>
        <button class="btn primary" onclick={submit} {disabled}>{where === "quest" ? "Run on Quest" : "Run"}</button>
      </div>
    </div>
  {/if}
</div>
