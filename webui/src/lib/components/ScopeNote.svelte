<script lang="ts">
  import type { Node } from "../nodes";
  let { sc, project, tab }: { sc: Node | null; project: string; tab: string } = $props();
</script>

{#if sc}{" · in "}<b>{sc.level === "reaction" ? sc.short : sc.name}</b>{" "}<a href="#/p/{project}/{tab}">whole experiment</a>{:else}{" · whole experiment"}{/if}
