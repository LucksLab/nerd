<script lang="ts">
  /** The one hover tooltip. Its HTML comes from our own templates (escaped values), never from the server raw. */
  import { ui } from "../stores/ui.svelte";
  const W = typeof window === "undefined" ? 1400 : window.innerWidth;
</script>

<div id="tip" role="tooltip" style="display:{ui.tip ? 'block' : 'none'};left:{ui.tip ? Math.min(ui.tip.x + 14, W - 270) : 0}px;top:{ui.tip ? ui.tip.y + 14 : 0}px">
  {#if ui.tip}{@html ui.tip.html}{/if}
</div>
