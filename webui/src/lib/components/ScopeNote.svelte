<script lang="ts">
  import type { Node } from "../nodes";
  let { sc, experiment, tab }: { sc: Node | null; experiment: string; tab: string } = $props();
</script>

{#if sc}{" · in "}<b>{sc.level === "reaction" ? sc.short : sc.name}</b>{" "}<a href="#/p/{experiment}/{tab}">whole experiment</a>{:else}{" · whole experiment"}{/if}
