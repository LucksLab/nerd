<script lang="ts">
  /** Selection → Run (Process run tables) or Compare (Interpret). */
  import { hrefOf, route, setQ } from "../router.svelte";
  import { sid6 } from "../format";
  import { ctx } from "../stores/ctx.svelte";
  import { ui } from "../stores/ui.svelte";

  const INFO: Record<string, [string, string, string]> = {
    count: ["sequencing sample", "Mutation count", "mut_count"], group: ["group", "Group fit", "timecourse"],
    series: ["series", "Series fit", "tempgrad"], reaction: ["NMR reaction", "Reaction fit", "nmr_kinetic_fit"],
  };
  const interp = $derived(ctx.module === "interpret");
  const info = $derived(INFO[ctx.module]);
  const open = $derived(interp ? ui.icmp.length > 0 && !route.q.cmp : !!info && ui.selection.length > 0 && !route.q.run && !route.q.d);
  const n = $derived(ui.selection.length);
  function openRun() { setQ({ run: info[2], on: ui.selection.join(","), uses: "", all: "", set: "", ex: "", where: "" }); }
</script>

<div id="actionbar" class={open ? "open" : ""}>
  {#if interp}
    <b>{ui.icmp.length} selected</b>
    <span class="faint">{ui.icmp.length < 2 ? "Select one more to compare." : ""}</span>
    {#if ui.icmp.length >= 2}<a class="btn primary" href={hrefOf(`/p/${ctx.experiment}/interpret`, { cmp: ui.icmp.map(sid6).join(",") })}>Compare</a>{/if}
    <button class="btn ghost" onclick={() => (ui.icmp = [])}>Clear</button>
  {:else if info}
    <b>{n} {info[0]}{n > 1 && info[0] !== "series" ? "s" : ""}</b>
    <button class="btn primary" onclick={openRun}>Run {info[1].toLowerCase()}…</button>
    <button class="btn ghost" onclick={() => (ui.selection = [])}>Clear</button>
  {/if}
</div>
