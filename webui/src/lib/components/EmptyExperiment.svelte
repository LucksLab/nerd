<script lang="ts">
  /** An experiment with nothing imported yet: say so, and offer New samples (to its owner). */
  import { ctx } from "../stores/ctx.svelte";
  import { isOwner, proj } from "../stores/experiment.svelte";
  import { expName, netid } from "../stores/session.svelte";
  import Icon from "./Icon.svelte";

  const nmr = $derived(ctx.kind === "nmr");
</script>

<div class="empty empty-exp">
  <div class="big">∅</div>
  <h2 style="margin:0 0 6px">{nmr ? "No NMR reactions imported yet" : "No samples imported yet"}</h2>
  <div class="muted" style="margin-bottom:16px">{expName(ctx.experiment)} is empty. {nmr ? "Import its NMR reactions and traces" : "Import its samples from the FASTQ folder or a sample sheet"} to start.</div>
  {#if isOwner()}
    <a class="btn primary" href="#/p/{ctx.experiment}/import"><Icon name="plus" size={14} /> {nmr ? "New NMR reactions…" : "New samples…"}</a>
  {:else}
    <div class="faint">Only {netid(proj.inputs?.owner ?? proj.header?.owner ?? "")} can import into it.</div>
  {/if}
</div>
