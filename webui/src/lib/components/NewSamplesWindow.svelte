<script lang="ts">
  /**
   * New samples as a window over the experiment (an import wizard), so it has your attention; ✕ or Esc
   * closes it (the draft is kept on the server). The lab registry opens beside it, where it is most useful.
   */
  import { go } from "../router.svelte";
  import { ctx, defaultTab } from "../stores/ctx.svelte";
  import Import from "../routes/Import.svelte";
  import Icon from "./Icon.svelte";
  import RegistryView from "./RegistryView.svelte";

  let reg = $state(false), regKind = $state("constructs");
  export function closeWindow() { go(`#/p/${ctx.experiment}/${defaultTab(ctx.experiment)}`); }
</script>

<div class="wz-scrim" onclick={(e) => { if (e.target === e.currentTarget) closeWindow(); }} role="presentation">
  <div class="wz" class:wreg={reg} role="dialog" aria-modal="true" aria-label="New samples">
    <div class="wz-tools">
      <button class="btn ghost sm {reg ? 'on' : ''}" onclick={() => (reg = !reg)} title="Constructs, buffers and sequencing runs the lab already has" aria-pressed={reg}><Icon name="registry" size={14} /> Lab registry</button>
      <button class="btn ghost sm" onclick={closeWindow} aria-label="Close New samples" title="Close (the draft is kept)  Esc"><Icon name="x" size={16} /></button>
    </div>
    <div class="wz-body"><Import /></div>
    {#if reg}
      <aside class="wz-reg" aria-label="Lab registry">
        <div class="row between" style="margin-bottom:8px"><h3 style="margin:0">Lab registry</h3><button class="btn ghost sm" onclick={() => (reg = false)} aria-label="Close the lab registry"><Icon name="x" size={14} /></button></div>
        <RegistryView kind={regKind} onkind={(k) => (regKind = k)} />
      </aside>
    {/if}
  </div>
</div>
