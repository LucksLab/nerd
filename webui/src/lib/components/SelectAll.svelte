<script lang="ts">
  /** A run table's header checkbox: select (or clear) every row shown that can be selected. */
  import { ui } from "../stores/ui.svelte";

  let { keys, label = "Select every row shown" }: { keys: string[]; label?: string } = $props();
  const picked = $derived(keys.filter((k) => ui.selection.includes(k)).length);
  const all = $derived(keys.length > 0 && picked === keys.length);
  function toggle() {
    ui.selection = all ? ui.selection.filter((k) => !keys.includes(k)) : [...new Set([...ui.selection, ...keys])];
  }
</script>

<input type="checkbox" checked={all} indeterminate={picked > 0 && !all} disabled={!keys.length} onchange={toggle}
  aria-label={label} title={all ? "Clear the selection" : `${label} (${keys.length})`} />
