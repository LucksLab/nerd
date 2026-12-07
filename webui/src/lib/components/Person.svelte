<script lang="ts">
  /** an avatar plus netid, as in history and feeds */
  import Avatar from "./Avatar.svelte";
  import { person } from "../stores/session.svelte";
  let { id }: { id: string } = $props();
</script>

<span class="row" style="gap:6px;display:inline-flex;align-items:center"><Avatar {id} size={20} /><span class="mono" style="font-size:12px">{person(id).netid}</span></span>
