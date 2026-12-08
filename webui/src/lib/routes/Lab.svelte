<script lang="ts">
  /** The lab: results accepted in every experiment, and the shared registry. */
  import { untrack } from "svelte";
  import { STEPNAME } from "../format";
  import { PARAM } from "../nodes";
  import { hrefOf, route, setQ } from "../router.svelte";
  import { lab, loadLab } from "../stores/lab.svelte";
  import { session } from "../stores/session.svelte";
  import Person from "../components/Person.svelte";
  import RegistryView from "../components/RegistryView.svelte";

  const tab = $derived(route.q.tab === "registry" ? "registry" : "accepted");
  const KINDS = ["constructs", "buffers", "seqruns", "additives", "probes", "people"] as const;
  const kind = $derived(KINDS.find((k) => k === route.q.kind) ?? "constructs");
  $effect(() => { untrack(() => loadLab()); });

  interface Row { id: string; step: string; subject: string; version: number; owner: string; experiment: string; construct: string; buffer: string; additive: string; probe: string; temps: string; at: string; href: string | null }
  const rows = $derived.by((): Row[] => {
    void lab.loaded;
    const out: Row[] = [];
    for (const [exp, rs] of Object.entries(lab.accepted)) {
      const ix = lab.ix[exp];
      for (const r of rs) {
        if (r.step === "mut_count") continue;
        const n = ix?.byId.get(r.subject.id);
        out.push({
          id: r.id, step: r.step, subject: n ? (n.level === "nmr" ? n.short : n.name) : r.subject.id, version: r.version, owner: r.owner, experiment: exp,
          construct: "4U_wt", buffer: "pH6.5_A", additive: "–", probe: "DMS", temps: n?.level === "group" ? n.sub : n?.level === "nmr" ? n.name : "10–80",
          at: r.created_at.slice(0, 10), href: n ? hrefOf(`/p/${exp}/interpret`, { [PARAM[n.level]]: n.key }) : null,
        });
      }
    }
    for (const x of lab.external) out.push({ id: x.id, step: x.step, subject: x.subject_label, version: x.version, owner: x.owner, experiment: x.experiment, construct: x.construct, buffer: x.buffer, additive: x.additive, probe: x.probe, temps: x.temperatures, at: x.accepted_at.slice(0, 10), href: null });
    return out.filter((r) => !route.q.fstep || r.step === route.q.fstep);
  });
  const STEPS = ["timecourse", "tempgrad", "nmr_kinetic_fit"];

</script>

<div class="row between" style="margin-bottom:16px">
  <div><h1>Lab</h1><div class="muted">{session.me?.lab?.name ?? "No lab"}{session.me?.lab ? ` · ${session.me.lab.path}` : ""} · accepted results across experiments</div></div>
  <div class="seg">
    <button class:on={tab === "accepted"} onclick={() => setQ({ tab: "accepted" })}>Saved results</button>
    <button class:on={tab === "registry"} onclick={() => setQ({ tab: "registry" })}>Registry</button>
  </div>
</div>

{#if tab === "accepted"}
  <div class="row wrap" style="margin-bottom:12px">
    <select class="input" value={route.q.fstep ?? ""} onchange={(e) => setQ({ fstep: e.currentTarget.value || null })}>
      <option value="">step: any</option>
      {#each STEPS as s (s)}<option value={s}>{STEPNAME[s]}</option>{/each}
    </select>
  </div>
  {#if !lab.loaded}<div class="loading">Loading…</div>{:else}
    <div class="tablewrap">
      <table class="t">
        <thead><tr><th>Step</th><th>Subject</th><th>Experiment</th><th>Construct</th><th>Buffer</th><th>Additive</th><th>Probe</th><th>T (°C)</th><th>By</th><th>Accepted</th></tr></thead>
        <tbody>
          {#each rows as r (r.id)}
            <tr>
              <td><b>{STEPNAME[r.step] ?? r.step}</b></td>
              <td>{#if r.href}<a href={r.href}>{r.subject}</a>{:else}{r.subject}{/if} <span class="faint">v{r.version}</span></td>
              <td class="mono" style="font-size:11px">{r.experiment}</td>
              <td>{r.construct}</td><td>{r.buffer}</td><td>{r.additive}</td><td>{r.probe}</td>
              <td class="tabnum">{r.temps}</td><td><Person id={r.owner} /></td><td class="faint">{r.at}</td>
            </tr>
          {:else}
            <tr><td colspan="10" class="faint">Nothing accepted yet.</td></tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}
{:else}
  <RegistryView {kind} onkind={(k) => setQ({ kind: k })} />
{/if}
