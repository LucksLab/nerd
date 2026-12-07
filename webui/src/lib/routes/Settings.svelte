<script lang="ts">
  /** Settings: every key, its value, and the level it comes from (you › experiment › lab › built-in). */
  import { untrack } from "svelte";
  import type { ExecutorCheck, Settings } from "../api/types";
  import { api } from "../stores/session.svelte";
  import { toast } from "../stores/ui.svelte";
  import Mark from "../components/Mark.svelte";

  let s = $state<Settings | null>(null);
  let err = $state("");
  let quest = $state<{ state: "idle" | "checking" | "done"; check?: ExecutorCheck }>({ state: "idle" });
  $effect(() => { untrack(() => api().settings().then((x) => (s = x)).catch((e) => (err = (e as Error).message))); });
  async function test() {
    quest = { state: "checking" };
    try { quest = { state: "done", check: await api().checkExecutor("quest") }; }
    catch (e) { quest = { state: "done", check: { ok: false, host: "quest", user: "", message: (e as Error).message, checked_at: "" } }; }
  }
  /** The command that makes the change: step defaults go in the experiment; an executor's fields through executor add. */
  function copySet(section: string, key: string, value: string) {
    const named = section.endsWith(" defaults") ? section.slice(0, -" defaults".length) : "";
    const step = ["mut_count", "timecourse", "tempgrad", "nmr_kinetic_fit"].includes(named) ? named : "";
    const exe = section.startsWith("executor ") ? section.slice("executor ".length) : "";
    if (!step && !exe) return;
    const v = /^(true|false|-?[\d.eE+-]+|\[.*\])$/.test(value) ? value : JSON.stringify(value);
    const cmd = step ? `nerd defaults set ${step} '${key}=${v}'` : `nerd executor add ${exe || "NAME"}`;
    navigator.clipboard?.writeText(cmd).catch(() => {});
    toast({ icon: "›_", title: "Copied", body: cmd });
  }
  const SRC: Record<string, string> = { you: "your settings", experiment: "experiment", lab: "lab", "built-in": "built-in" };
</script>

<div class="row between" style="margin-bottom:16px">
  <div>
    <h1>Settings</h1>
    <div class="muted">The same key can be set at several levels. Each value shows where it comes from; the higher level wins: you › experiment › lab › built-in.</div>
  </div>
  <div class="row">
    <button class="btn" onclick={test} disabled={quest.state === "checking"}>Test Quest</button>
    <span class="muted row" style="gap:4px">
      {#if quest.state === "checking"}<span class="mk run"></span> checking…
      {:else if quest.check}<Mark s={quest.check.ok ? "completed" : "failed"} /> {quest.check.ok ? `${quest.check.host} as ${quest.check.user}` : quest.check.message}{/if}
    </span>
  </div>
</div>
{#if err}<div class="notice warn">{err}</div>{/if}
{#if s}
  <div class="col">
    {#each s.sections as sec (sec.section)}
      <div class="card" style="padding:0">
        <div style="padding:10px 16px"><h3 style="margin:0">{sec.section}</h3></div>
        <table class="t">
          <thead><tr><th style="width:34%">Key</th><th>Value</th><th>From</th><th>Overrides</th></tr></thead>
          <tbody>
            {#each sec.rows as r (r.key)}
              <tr>
                <td class="mono">{r.key}</td>
                <td><input class="input mono" value={r.value} style="width:280px" onchange={(e) => copySet(sec.section, r.key, e.currentTarget.value)} title="Changing a value copies the command that sets it" /></td>
                <td><span class="src {r.source}">{SRC[r.source] ?? r.source}</span></td>
                <td class="faint">{r.overrides}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/each}
  </div>
{:else if !err}<div class="loading">Loading…</div>{/if}
