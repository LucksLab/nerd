<script lang="ts">
  import { initials, PCOL } from "../format";
  import { person } from "../stores/session.svelte";
  let { id, size = 26 }: { id: string; size?: number } = $props();
  const p = $derived(person(id));
</script>

<span class="avatar" title={p.name} style="background:{PCOL[id] || '#888'};width:{size}px;height:{size}px;font-size:{Math.round(size * 0.42)}px">{initials(p.name, p.netid)}</span>
