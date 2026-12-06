<script lang="ts">
  import { ui } from "../stores/ui.svelte";
</script>

<div id="toasts" aria-live="polite">
  {#each ui.toasts as t (t.id)}
    <div class="toast"><span>{t.icon}</span><div><b>{t.title}</b>{#if t.body}<br /><span class="faint">{t.body}</span>{/if}{#if t.href} <a href={t.href}>Open</a>{/if}</div></div>
  {/each}
</div>
