<script lang="ts">
  /** First run: who you are, join the lab, Quest, done. Continue saves each step (nerd setup, nerd lab join, nerd executor add quest). */
  import { untrack } from "svelte";
  import type { ExecutorCheck, Registry } from "../api/types";
  import { go, hrefOf, route } from "../router.svelte";
  import { api, session } from "../stores/session.svelte";
  import Mark from "../components/Mark.svelte";

  const STEPS = ["Who you are", "Join the lab", "Quest connection", "Done"];
  const s = $derived(Math.min(4, Math.max(1, +(route.q.s || 1))));
  let reg = $state<Registry | null>(null);
  let quest = $state<{ state: "idle" | "checking" | "done"; check?: ExecutorCheck }>({ state: "idle" });
  $effect(() => { untrack(() => api().registry().then((r) => (reg = r)).catch(() => {})); });
  async function test() {
    quest = { state: "checking" };
    try { quest = { state: "done", check: await api().checkExecutor("quest") }; }
    catch (e) { quest = { state: "done", check: { ok: false, host: "quest", user: "", message: (e as Error).message, checked_at: "" } }; }
  }
  const me = $derived(session.me?.person);
  let name = $state(untrack(() => session.me?.person.name ?? "")), nid = $state(untrack(() => session.me?.person.netid ?? ""));
  let labPath = $state(untrack(() => session.me?.lab?.path ?? "~/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"));
  let aliases = $state<string[]>([]), alias = $state("quest");
  let busy = $state(false), error = $state("");
  $effect(() => { untrack(() => api().sshAliases().then((a) => { aliases = a; if (a.length && !a.includes(alias)) alias = a[0]; }).catch(() => {})); });
  async function chooseLab() {
    error = "";
    try { const f = await api().chooseFolder(); if (f) labPath = f.path; } catch (e) { error = (e as Error).message; }
  }
  /** Save this step, then go to the next. */
  async function next() {
    busy = true; error = "";
    try {
      if (s === 1) await api().saveIdentity(name.trim(), nid.trim());
      else if (s === 2) { await api().joinLab(labPath.trim()); reg = await api().registry().catch(() => reg); }
      else if (s === 3) await api().saveExecutorLogin("quest", alias.trim(), nid.trim() || me?.netid);
      session.me = await api().me();
      go(hrefOf("/setup", { s: s + 1 }));
    } catch (e) { error = (e as Error).message; }
    finally { busy = false; }
  }
</script>

<div style="max-width:620px;margin:40px auto">
  <div class="row" style="gap:6px;margin-bottom:20px">
    {#each STEPS as t, i (t)}<a class="tag" class:accent={i + 1 === s} href={hrefOf("/setup", { s: i + 1 })}>{i + 1 < s ? "✓" : i + 1} {t}</a>{/each}
  </div>
  <div class="card" style="padding:28px">
    {#if s === 1}
      <h2>Who you are</h2>
      <p class="muted">Your name and NetID mark every result you make.</p>
      <div class="col">
        <label class="f"><span>Name</span><input class="input" bind:value={name} /></label>
        <label class="f"><span>NetID</span><input class="input mono" bind:value={nid} /></label>
      </div>
    {:else if s === 2}
      <h2>Join the lab</h2>
      <p class="muted">Pick the lab folder in Dropbox. Joining brings the lab's settings and registry.</p>
      <div class="row"><input class="input grow mono" bind:value={labPath} /><button class="btn" onclick={chooseLab}>Choose…</button></div>
      <div class="card" style="margin-top:12px;background:var(--surface-2)">
        <h3>{session.me?.lab?.name ?? "The lab"} brings</h3>
        <table class="t">
          <tbody>
            <tr><td class="muted">Settings</td><td>Quest account and partition, ShapeMapper defaults, QC thresholds</td></tr>
            {#if reg}<tr><td class="muted">Registry</td><td>{reg.constructs.length} construct{reg.constructs.length === 1 ? "" : "s"} · {reg.buffers.length} buffers · {reg.additives.length} additives · {reg.probes.length} probes · {reg.people.length} people</td></tr>{/if}
          </tbody>
        </table>
      </div>
    {:else if s === 3}
      <h2>Quest connection</h2>
      <p class="muted">Heavy steps (ShapeMapper) run on Quest over SSH. You can skip this and do it later in Settings.</p>
      <label class="f"><span>SSH alias <span class="faint">found in ~/.ssh/config</span></span>{#if aliases.length}<select class="input mono" bind:value={alias}>{#each aliases as a (a)}<option>{a}</option>{/each}</select>{:else}<input class="input mono" bind:value={alias} />{/if}</label>
      <div class="row" style="margin-top:10px">
        <button class="btn" onclick={test} disabled={quest.state === "checking"}>Test connection</button>
        <span class="muted row" style="gap:4px">
          {#if quest.state === "idle"}not tested{:else if quest.state === "checking"}<span class="mk run"></span> checking…
          {:else if quest.check}<Mark s={quest.check.ok ? "completed" : "failed"} /> {quest.check.ok ? `Connected to ${quest.check.host} as ${quest.check.user} · ${quest.check.message}` : quest.check.message}{/if}
        </span>
      </div>
    {:else}
      <h2>You're set</h2>
      <p class="muted">nerd is ready. Everything here can be changed later in Settings, and each value shows where it comes from.</p>
    {/if}
    {#if error}<div class="notice warn" style="margin-top:14px">{error}</div>{/if}
    <div class="row between" style="margin-top:24px">
      {#if s > 1}<a class="btn ghost" href={hrefOf("/setup", { s: s - 1 })}>Back</a>{:else}<span></span>{/if}
      <span class="row">
        {#if s === 3}<a class="btn ghost" href={hrefOf("/setup", { s: 4 })}>Skip for now</a>{/if}
        {#if s < 4}<button class="btn primary" onclick={next} disabled={busy}>{busy ? "Saving…" : "Continue"}</button>{:else}<a class="btn primary" href="#/">Open nerd</a>{/if}
      </span>
    </div>
  </div>
</div>
