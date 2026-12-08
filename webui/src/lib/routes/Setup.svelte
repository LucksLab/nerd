<script lang="ts">
  /**
   * First run, as `nerd setup` asks it: who you are, join the lab, Quest (an SSH Host for it, one login,
   * a connection test, its folders), then the checks nerd setup ends with. Continue saves each step.
   */
  import { untrack } from "svelte";
  import type { ApiError } from "../api/http";
  import type { ExecutorCheck, ExecutorSetupStatus, QuestSsh, Registry, SetupChecks } from "../api/types";
  import { go, hrefOf, route } from "../router.svelte";
  import { api, session } from "../stores/session.svelte";
  import Mark from "../components/Mark.svelte";

  const STEPS = ["Who you are", "Join the lab", "Quest connection", "Done"];
  const s = $derived(Math.min(4, Math.max(1, +(route.q.s || 1))));
  let reg = $state<Registry | null>(null);
  let quest = $state<{ state: "idle" | "checking" | "done"; check?: ExecutorCheck }>({ state: "idle" });
  $effect(() => { untrack(() => api().registry().then((r) => (reg = r)).catch(() => {})); });
  /** Save your alias (and Quest for the lab, when it has none), then check nerd can reach Quest without a prompt. */
  async function test() {
    quest = { state: "checking" }; error = ""; folders = null;
    try { await saveQuest(); quest = { state: "done", check: await api().checkExecutor("quest") }; }
    catch (e) { quest = { state: "done", check: { ok: false, host: alias, user: "", message: (e as Error).message, checked_at: "" } }; }
  }
  /** Connected, but its folders are missing: mkdir -p them (as nerd setup offers), then check again. */
  let folders = $state<{ ok: boolean; message: string; hint?: string } | null>(null);
  async function makeFolders() {
    busy = true;
    try { folders = await api().makeExecutorFolders("quest"); if (folders.ok) quest = { state: "done", check: await api().checkExecutor("quest") }; }
    catch (e) { folders = { ok: false, message: (e as Error).message }; }
    finally { busy = false; }
  }
  const needsFolders = $derived(!!quest.check && !quest.check.ok && /^nerd connected to .*cannot list/.test(quest.check.message));
  // ~/.ssh/config: an alias that reaches Quest, or the Host block nerd adds for you
  let ssh = $state<QuestSsh | null>(null);
  async function loadSsh() { try { ssh = await api().questSsh(nid.trim() || me?.netid || ""); if (ssh.reaching.length && !ssh.reaching.includes(alias)) alias = ssh.reaching[0]; } catch { ssh = null; } }
  $effect(() => { if (s === 3) untrack(() => loadSsh()); });
  async function addHost() {
    busy = true; error = "";
    try { const r = await api().addQuestSsh(nid.trim() || me?.netid || "", ssh?.suggested?.alias); alias = r.alias; await loadSsh(); }
    catch (e) { error = (e as Error).message; }
    finally { busy = false; }
  }
  function copy(text: string) { navigator.clipboard?.writeText(text).catch(() => {}); }
  // the last step: the checks nerd setup ends with
  let checks = $state<SetupChecks | null>(null), checking = $state(false);
  async function runChecks() { checking = true; try { checks = await api().setupChecks("quest"); } catch (e) { checks = { summary: [(e as Error).message], checks: [], executor: null }; } finally { checking = false; } }
  $effect(() => { if (s === 4) untrack(() => runChecks()); });
  const me = $derived(session.me?.person);
  let name = $state(untrack(() => session.me?.person.name ?? "")), nid = $state(untrack(() => session.me?.person.netid ?? ""));
  let labPath = $state(untrack(() => session.me?.lab?.path ?? ""));
  // as nerd setup does: offer the lab folder found in your Dropbox
  let foundLab = $state(false);
  $effect(() => { if (s === 2 && !labPath) untrack(() => api().labFolder().then((f) => { if (f && !labPath) { labPath = f; foundLab = true; } }).catch(() => {})); });
  let aliases = $state<string[]>([]), alias = $state("quest");
  let busy = $state(false), error = $state("");
  /** Whether the lab defines quest yet; when it does not, Continue also adds it to lab.toml. */
  let qs = $state<ExecutorSetupStatus | null>(null);
  let account = $state("b1044"), partition = $state("buyin"), sif = $state("");
  $effect(() => { if (s === 3) untrack(() => api().executorSetupStatus("quest").then((x) => {
    qs = x; if (x.host && !aliases.length) alias = x.host;
    sif = x.container_sif ?? x.suggested_container_sif ?? "";
  }).catch(() => {})); });
  const addsQuest = $derived(qs !== null && !qs.defined && qs.lab !== null);
  /** Your alias, and (when the lab does not define quest yet) quest itself in lab.toml, after a yes. */
  async function saveQuest() {
    const login = (confirmLab: boolean) => api().saveExecutorLogin("quest", alias.trim(), nid.trim() || me?.netid,
      addsQuest ? { account: account.trim(), partition: partition.trim(), containerSif: sif.trim(), confirmLab } : {});
    try { await login(false); }
    catch (e) {
      if ((e as ApiError).type !== "LabWriteNotConfirmed") throw e;
      if (!confirm(`${(e as Error).message}\n\nEveryone in the lab gets this executor. Add it?`)) throw new Error("Not saved: Quest was not added to the lab, so nerd cannot use it yet.");
      await login(true);
    }
  }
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
      else if (s === 3 && quest.state !== "done") await saveQuest();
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
      <p class="muted">Pick the lab folder in Dropbox (<span class="mono">LucksLab/DataDrop/nerd_main</span>). Joining brings the lab's settings and registry.{foundLab ? " nerd found it in your Dropbox." : ""}</p>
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
      {#if qs && !qs.defined && !qs.lab}
        <div class="notice warn" style="margin-bottom:12px">No lab is joined, so nothing defines Quest yet: your alias is saved but not used. Go back and join the lab first.</div>
      {:else if addsQuest}
        <div class="notice" style="margin-bottom:12px">The lab doesn't define Quest yet. Continue adds it to <span class="mono">{qs?.lab}</span> for everyone in the lab, with this allocation and ShapeMapper image:</div>
        <div class="row" style="margin-bottom:12px">
          <label class="f grow"><span>Slurm account</span><input class="input mono" bind:value={account} /></label>
          <label class="f grow"><span>Partition</span><input class="input mono" bind:value={partition} /></label>
        </div>
        <label class="f" style="margin-bottom:12px"><span>ShapeMapper image <span class="faint">a .sif on Quest everyone can read; empty to pull one</span></span><input class="input mono" bind:value={sif} /></label>
      {/if}
      <h3 class="qs-h"><span class="n7">1</span> An SSH alias for Quest</h3>
      {#if ssh && !ssh.reaching.length && ssh.suggested}
        <p class="muted" style="margin:4px 0 6px">No Host in <span class="mono">{ssh.config}</span> reaches {ssh.login}. nerd can add this one; it holds no password.</p>
        <pre class="log" style="max-height:none">{ssh.suggested.block}</pre>
        <button class="btn" onclick={addHost} disabled={busy}>Add it to ~/.ssh/config</button>
      {:else}
        <label class="f"><span>SSH alias <span class="faint">{ssh?.reaching.length ? `reaches ${ssh.login}` : "a Host in ~/.ssh/config"}</span></span>{#if ssh?.reaching.length || aliases.length}<select class="input mono" bind:value={alias}>{#each ssh?.reaching.length ? ssh.reaching : aliases as a (a)}<option>{a}</option>{/each}</select>{:else}<input class="input mono" bind:value={alias} />{/if}</label>
      {/if}
      <h3 class="qs-h"><span class="n7">2</span> Log in once, in Terminal</h3>
      <p class="muted" style="margin:4px 0 6px">Quest asks for your password and Duo, which nerd never sees. Log in once; the alias keeps that login open for 15 minutes, and nerd connects through it.</p>
      <div class="row" style="gap:6px"><code class="mono qs-cmd">ssh {alias}</code><button class="btn ghost sm" onclick={() => copy(`ssh ${alias}`)}>Copy</button></div>
      <h3 class="qs-h"><span class="n7">3</span> Check the connection</h3>
      <div class="row" style="margin-top:6px">
        <button class="btn" onclick={test} disabled={quest.state === "checking"}>Test connection</button>
        <span class="muted row" style="gap:4px">
          {#if quest.state === "idle"}not tested{:else if quest.state === "checking"}<span class="mk run"></span> checking…
          {:else if quest.check}<Mark s={quest.check.ok ? "completed" : "failed"} /> {quest.check.ok ? `Connected to ${quest.check.host} as ${quest.check.user} · ${quest.check.message}` : quest.check.message}{/if}
        </span>
      </div>
      {#if quest.check && !quest.check.ok && !needsFolders}<div class="faint" style="font-size:12px;margin-top:6px">Run <span class="mono">ssh {alias}</span> in Terminal (step 2), then test again.</div>{/if}
      {#if needsFolders}
        <div class="notice" style="margin-top:10px">Connected, but your folders on Quest aren't there yet. <button class="btn sm" onclick={makeFolders} disabled={busy}>Create them (mkdir -p)</button></div>
      {/if}
      {#if folders}<div class="faint" style="font-size:12px;margin-top:6px"><Mark s={folders.ok ? "completed" : "failed"} /> {folders.message}{folders.hint ? ` ${folders.hint}` : ""}</div>{/if}
    {:else}
      <h2>You're set</h2>
      <p class="muted">The checks <span class="mono">nerd setup</span> ends with. Everything here can be changed later in Settings, and each value shows where it comes from.</p>
      {#if checking && !checks}<div class="muted row" style="gap:6px"><span class="mk run"></span> Checking you, the lab and Quest (SSH, Slurm, folders, ShapeMapper image)…</div>
      {:else if checks}
        <ul class="setup-checks">{#each checks.summary as line (line)}<li><Mark s={/not set up|fail|could not|cannot|not readable|missing/i.test(line) ? "failed" : /not checked|none joined/i.test(line) ? "notrun" : "completed"} /> {line}</li>{/each}</ul>
        <button class="btn ghost sm" onclick={runChecks} disabled={checking}>{checking ? "Checking…" : "Check again"}</button>
      {/if}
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
