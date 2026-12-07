<script lang="ts">
  /** The full run log of a result, in a dialog. */
  import { api } from "../stores/session.svelte";
  import { ui } from "../stores/ui.svelte";
  let text = $state("");
  $effect(() => { if (ui.logFor) { text = "…"; api().resultLog(ui.logFor).then((t) => (text = t)).catch((e) => (text = e.message)); } });
</script>

{#if ui.logFor}
  <div id="newexp" class="open logmodal" role="presentation" onclick={(e) => { if (e.target === e.currentTarget) ui.logFor = ""; }}>
    <div class="sbox" style="padding:16px 18px;width:720px" role="dialog" aria-label="Run log">
      <div class="row between"><h2 style="margin:0">Run log</h2><button class="btn ghost" onclick={() => (ui.logFor = "")} aria-label="Close">✕</button></div>
      <pre class="log">{text}</pre>
    </div>
  </div>
{/if}
