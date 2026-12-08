<script lang="ts">
  /**
   * Group fit: which sites the global (shared kdeg) round uses — the bases, and a minimum round-1 R².
   * Sets engine_options.global_filters.bases and .r2_threshold. State lives in the URL (gb, r2).
   * The preview counts, from each group's most recent fit, the round-1 sites that would pass.
   */
  import { untrack } from "svelte";
  import type { Node } from "../nodes";
  import { setQ } from "../router.svelte";
  import { fullResult, summaryOf } from "../stores/experiment.svelte";
  import { vlabel } from "../stores/session.svelte";

  /** gb and r2 are the values in effect (A/C and 0.5 unless changed); defaults says nothing was changed */
  let { groups, gb, r2, defaults = false }: { groups: Node[]; gb: string; r2: string; defaults?: boolean } = $props();

  const ALL = ["A", "C", "G", "U"];
  const PRESETS: [string, string][] = [["AC", "A/C only"], ["ACG", "A/C/G"], ["ACGU", "all four"]];
  const bases = $derived(gb ? ALL.filter((b) => gb.includes(b)) : []);
  const r2n = $derived(r2 === "" ? null : Number(r2));
  const r2bad = $derived(r2 !== "" && (!Number.isFinite(r2n) || r2n! < 0 || r2n! > 1));

  function toggle(b: string) {
    const s = new Set(bases.length ? bases : []);
    if (s.has(b)) s.delete(b); else s.add(b);
    setQ({ gb: ALL.filter((x) => s.has(x)).join("") || "AC" });
  }

  type Site = { base: string; r2: number | null };
  /** group id -> [the result's label, its round-1 sites] (null: no earlier fit) */
  let round1 = $state<Record<string, [string, Site[]] | null>>({});
  $effect(() => {
    for (const g of groups) {
      if (untrack(() => g.id in round1)) continue;
      round1 = { ...untrack(() => round1), [g.id]: undefined as any };
      const id = g.latest;
      if (!id) { round1 = { ...untrack(() => round1), [g.id]: null }; continue; }
      fullResult(id).then((r) => {
        const p = r.payload as any;
        const free = (p.rounds ?? []).find((x: any) => x.round_id === "round1_free" || x.round === "free");
        const raw: any[] = free?.sites ?? p.sites ?? [];
        // One value type per site (the global round fits each value type on its own; modrate is the default).
        const vt = raw.some((x) => x.valtype === "modrate") ? "modrate" : raw[0]?.valtype;
        const sites: Site[] = raw.filter((x) => !x.valtype || x.valtype === vt).map((s: any) => ({ base: String(s.base ?? "").toUpperCase(), r2: s.r2 ?? null }));
        const s = summaryOf(id);
        round1 = { ...round1, [g.id]: [s ? vlabel(s) : "the last fit", sites] };
      }).catch(() => (round1 = { ...round1, [g.id]: null }));
    }
  });
  function passing(sites: Site[]) {
    return sites.filter((s) => (!bases.length || bases.includes(s.base)) && (r2n == null || r2bad || (s.r2 != null && s.r2 >= r2n))).length;
  }
</script>

<section aria-label="Global fit sites">
  <h4>Global fit sites</h4>
  <div class="faint" style="margin-bottom:6px">Which sites share one kdeg in the global round. Round 1 still fits every site.</div>
  <div class="gsrow">
    <span class="k">Bases</span>
    <span class="seg" role="group" aria-label="Bases">{#each ALL as b (b)}<button class={bases.includes(b) ? "on" : ""} aria-pressed={bases.includes(b)} onclick={() => toggle(b)}>{b}</button>{/each}</span>
    <span class="row" style="gap:4px">{#each PRESETS as [v, l] (v)}<button class="btn ghost sm {gb === v ? 'on' : ''}" onclick={() => setQ({ gb: v })}>{l}</button>{/each}{#if !defaults}<button class="btn linkish" onclick={() => setQ({ gb: "", r2: "" })}>back to the defaults</button>{/if}</span>
  </div>
  <label class="gsrow">
    <span class="k">Round-1 R² ≥</span>
    <input class="input tabnum sm" style="width:80px" placeholder="any" aria-label="Minimum round-1 R²" value={r2} oninput={(e) => { const v = (e.target as HTMLInputElement).value.trim(); setQ({ r2: v === "" ? "any" : v }); }} />
    <span class="faint">{r2bad ? "a number from 0 to 1" : r2 === "" ? "every site that fit in round 1" : "only sites whose own timecourse fit this well"}</span>
  </label>
  <div class="faint" style="margin-top:6px">Bases {bases.join(", ")}{r2n != null && !r2bad ? `, R² ≥ ${r2n}` : ", any R²"}{defaults ? " (the defaults)" : ""}.</div>
  {#if groups.length}
    <table class="t gsprev"><tbody>
      {#each groups as g (g.id)}
        {@const r1 = round1[g.id]}
        <tr><td>{g.name}</td>
          {#if r1 === undefined}<td class="faint" colspan="2">…</td>
          {:else if r1 === null || !r1[1].length}<td class="faint" colspan="2">no earlier fit to count from</td>
          {:else}{@const n = passing(r1[1])}<td class="tabnum"><b class={n < 3 ? "fail-t" : ""}>{n}</b> of {r1[1].length} sites</td><td class="faint">{n < 3 ? "too few for a global fit · " : ""}by round 1 of {r1[0]}</td>{/if}
        </tr>
      {/each}
    </tbody></table>
  {/if}
</section>
