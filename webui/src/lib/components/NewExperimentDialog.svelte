<script lang="ts">
  /** New experiment: a folder with a .nerd/ inside. The API has no endpoint for this yet, so it shows the command. */
  import { session } from "../stores/session.svelte";
  import { toast, ui } from "../stores/ui.svelte";
  let name = $state("EKC.07.00.003"), about = $state(""), kind = $state<"probing" | "nmr">("probing");
  let folder = $state("~/LucksLab Dropbox/EKC/EKC.07.00.003");
  const cmd = $derived(`nerd experiment new "${folder}" --name ${name}`);
  function make() {
    navigator.clipboard?.writeText(cmd).catch(() => {});
    ui.newexp = false;
    toast({ icon: "›_", title: "Command copied", body: `Run it in a terminal, then reload. ${session.api?.kind === "mock" ? "(The mock can't make folders.)" : ""}` }, 6000);
  }
</script>

{#if ui.newexp}
  <div id="newexp" class="open" role="presentation" onclick={(e) => { if (e.target === e.currentTarget) ui.newexp = false; }}>
    <div class="sbox" style="padding:20px 22px;width:480px" role="dialog" aria-label="New experiment">
      <h2 style="margin:0 0 4px">New experiment</h2>
      <div class="muted" style="margin-bottom:14px">An experiment is a folder with a <span class="mono">.nerd/</span> inside. You own it; others can analyse it.</div>
      <div class="col" style="gap:12px">
        <label class="f"><span>Name</span><input class="input mono" bind:value={name} /></label>
        <label class="f"><span>What it's about</span><input class="input" bind:value={about} placeholder="fourU A8G mutant, DMS temperature series" /></label>
        <div class="f"><span>Kind</span><span class="seg"><button class={kind === "probing" ? "on" : ""} onclick={() => (kind = "probing")}>Chemical probing</button><button class={kind === "nmr" ? "on" : ""} onclick={() => (kind = "nmr")}>NMR kinetics</button></span></div>
        <label class="f"><span>Folder</span><input class="input mono grow" bind:value={folder} /></label>
        <div class="faint mono" style="font-size:11px">›_ {cmd}</div>
      </div>
      <div class="row" style="justify-content:flex-end;gap:8px;margin-top:18px">
        <button class="btn ghost" onclick={() => (ui.newexp = false)}>Cancel</button>
        <button class="btn primary" onclick={make}>Copy the command</button>
      </div>
    </div>
  </div>
{/if}
