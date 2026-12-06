<script lang="ts">
  import { ui } from "../stores/ui.svelte";
  const KEYS: [string, string][] = [
    ["M", "Switch Process / Interpret"], ["N", "Next item waiting for review"], ["A", "Accept the result on screen"],
    ["← →", "Previous / next item on a result page"], ["1 2 3", "Go to a step"], ["/", "Search"], ["[ ]", "Close or open the side panels"], ["Esc", "Close a dialog or menu"], ["?", "This list"],
  ];
</script>

{#if ui.help}
  <div id="newexp" class="open" role="presentation" onclick={(e) => { if (e.target === e.currentTarget) ui.help = false; }}>
    <div class="sbox" style="padding:18px 22px;width:420px" role="dialog" aria-label="Keyboard shortcuts">
      <h2 style="margin:0 0 10px">Keyboard</h2>
      <table class="t kv"><tbody>{#each KEYS as [k, v] (k)}<tr><td><kbd>{k}</kbd></td><td>{v}</td></tr>{/each}</tbody></table>
      <div class="row" style="justify-content:flex-end;margin-top:12px"><button class="btn" onclick={() => (ui.help = false)}>Close</button></div>
    </div>
  </div>
{/if}
