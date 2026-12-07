<script lang="ts">
  /**
   * New experiment: a folder with a .nerd/ inside, made by POST /experiments
   * (the same as `nerd experiment new`). A folder dropped from Finder gives the
   * page only its name, so the server finds it by name; "Choose…" opens the
   * native picker on the server's computer.
   */
  import type { Folder } from "../api/types";
  import { defaultTab } from "../stores/ctx.svelte";
  import { api, refreshExperiments, session } from "../stores/session.svelte";
  import { toast, ui } from "../stores/ui.svelte";
  import { go } from "../router.svelte";
  import { droppedFolders } from "../folders";

  let name = $state("EKC.07.00.003"), about = $state(""), kind = $state<"probing" | "nmr">("probing");
  let folder = $state("~/LucksLab Dropbox/EKC/EKC.07.00.003");
  let existing = $state(false), needExisting = $state(false);
  let busy = $state(""), error = $state(""), note = $state("");
  let over = $state(false), matches = $state<Folder[]>([]);
  const q = (s: string) => (/^[\w.\/~-]+$/.test(s) ? s : `"${s}"`);
  const cmd = $derived(`nerd experiment new ${q(folder)} --name ${q(name)}${existing ? " --existing" : ""}`);
  const base = (p: string) => p.replace(/\/+$/, "").split("/").pop() ?? "";
  const parent = (p: string) => p.replace(/\/+$/, "").split("/").slice(0, -1).join("/");

  $effect(() => { if (ui.newexp) { error = ""; note = ""; matches = []; busy = ""; } });

  /** Keep the folder's last part in step with the name, while they agree. */
  function rename(e: Event) {
    const next = (e.currentTarget as HTMLInputElement).value;
    if (base(folder) === name) folder = `${parent(folder)}/${next}`;
    name = next;
  }
  function onFolderInput() { needExisting = false; existing = false; note = ""; }

  /** Use a folder: an empty one becomes the experiment; one with files gets the experiment inside it. */
  function use(f: Folder) {
    matches = []; error = ""; needExisting = false; existing = false;
    if (f.experiment) { error = `${f.path} is already an experiment.`; return; }
    if (!f.exists || f.empty) {
      folder = f.path; name = base(f.path) || name;
      note = "This folder becomes the experiment.";
    } else {
      folder = `${f.path}/${name}`;
      note = `${base(f.path)} has files, so the experiment goes in a new folder inside it.`;
    }
  }

  async function choose() {
    busy = "choose"; error = "";
    try { const f = await api().chooseFolder(); if (f) use(f); }
    catch (e) { error = (e as Error).message; }
    finally { busy = ""; }
  }

  async function drop(e: DragEvent) {
    over = false; busy = "find"; error = ""; matches = [];
    try {
      const r = await droppedFolders(e);
      if (r.folders.length === 1) use(r.folders[0]);
      else if (r.folders.length > 1) { matches = r.folders; note = ""; }
      else error = r.error;
    } catch (err) { error = (err as Error).message; }
    finally { busy = ""; }
  }

  async function make() {
    busy = "make"; error = "";
    try {
      const x = await api().newExperiment({ path: folder, name, existing });
      await refreshExperiments();
      ui.newexp = false;
      toast({ icon: "✓", title: `Made ${x.name}`, body: x.path });
      if (x.id) go(`#/p/${x.id}/${defaultTab(x.id)}`);
    } catch (e) {
      error = (e as Error).message;
      if (/not empty/.test(error)) needExisting = true;
    } finally { busy = ""; }
  }
</script>

{#if ui.newexp}
  <div id="newexp" class="open" role="presentation" onclick={(e) => { if (e.target === e.currentTarget) ui.newexp = false; }}
    ondragover={(e) => { e.preventDefault(); over = true; }} ondragleave={(e) => { if (!e.relatedTarget) over = false; }} ondrop={drop}>
    <div class="sbox nx {over ? 'over' : ''}" style="padding:20px 22px;width:520px" role="dialog" aria-label="New experiment">
      <h2 style="margin:0 0 4px">New experiment</h2>
      <div class="muted" style="margin-bottom:14px">An experiment is a folder with a <span class="mono">.nerd/</span> inside. You own it; others can analyse it.</div>
      <div class="col" style="gap:12px">
        <label class="f"><span>Name</span><input class="input mono" value={name} oninput={rename} /></label>
        <label class="f"><span>What it's about</span><input class="input" bind:value={about} placeholder="fourU A8G mutant, DMS temperature series" /></label>
        <div class="f"><span>Kind</span><span class="seg"><button class={kind === "probing" ? "on" : ""} onclick={() => (kind = "probing")}>Chemical probing</button><button class={kind === "nmr" ? "on" : ""} onclick={() => (kind = "nmr")}>NMR kinetics</button></span></div>
        <div class="f"><span>Folder</span>
          <span class="row grow" style="gap:6px"><input class="input mono grow" bind:value={folder} oninput={onFolderInput} /><button class="btn" onclick={choose} disabled={!!busy}>{busy === "choose" ? "Choosing…" : "Choose…"}</button></span>
        </div>
        <div class="drop faint">{busy === "find" ? "Finding the folder…" : "Or drag a folder here from Finder."}</div>
        {#if matches.length}
          <div class="col" style="gap:4px"><span class="muted">Several folders have that name. Which one?</span>
            {#each matches as m (m.path)}<button class="btn ghost sm mono" style="justify-content:flex-start" onclick={() => use(m)}>{m.path}</button>{/each}
          </div>
        {/if}
        {#if note}<div class="muted">{note}</div>{/if}
        {#if needExisting}<label class="row" style="gap:6px"><input type="checkbox" bind:checked={existing} /> Use this folder anyway: keep its files and add <span class="mono">.nerd/</span> beside them</label>{/if}
        {#if error}<div class="err">{error}</div>{/if}
        <div class="faint mono" style="font-size:11px">›_ {cmd}</div>
      </div>
      <div class="row" style="justify-content:flex-end;gap:8px;margin-top:18px">
        <button class="btn ghost" onclick={() => (ui.newexp = false)}>Cancel</button>
        <button class="btn primary" onclick={make} disabled={!!busy || !folder.trim() || (needExisting && !existing)}>{busy === "make" ? "Creating…" : "Create experiment"}</button>
      </div>
      {#if session.api?.kind === "mock"}<div class="faint" style="margin-top:8px;font-size:11px">The mock makes no folders.</div>{/if}
    </div>
  </div>
{/if}

<style>
  .nx.over { outline: 2px dashed var(--accent); outline-offset: -6px; }
  .drop { border: 1px dashed var(--line); border-radius: 6px; padding: 8px 10px; text-align: center; font-size: 12px; }
  .err { color: var(--fail); }
</style>
