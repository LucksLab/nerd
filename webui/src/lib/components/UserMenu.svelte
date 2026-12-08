<script lang="ts">
  /**
   * The menu under your name (bottom left): a small window, as in VS Code's or Claude Code's account menu.
   * This experiment (task history, new samples), the lab (saved results, registry), and nerd itself.
   */
  import { route } from "../router.svelte";
  import { ctx } from "../stores/ctx.svelte";
  import { isOwner } from "../stores/experiment.svelte";
  import { expName, meId, person, session } from "../stores/session.svelte";
  import { ui } from "../stores/ui.svelte";
  import Avatar from "./Avatar.svelte";
  import Icon, { type IconName } from "./Icon.svelte";

  const me = $derived(session.me ? person(meId()) : null);
  const exp = $derived(ctx.experiment);
  let asSel = $state(typeof localStorage !== "undefined" ? localStorage.getItem("nerd.mock.as") ?? "" : "");
  function viewAs(v: string) { localStorage.setItem("nerd.mock.as", v); location.reload(); }
  const close = () => (ui.umenu = false);
  type Item = { icon: IconName; label: string; href?: string; act?: () => void; sub?: string; on?: boolean; kbd?: string };
  const here = $derived<Item[]>(exp ? [
    { icon: "history", label: "Task history", sub: "runs, drops, accepts and imports", href: `#/p/${exp}/history`, on: ctx.module === "history" },
    ...(ctx.loaded && isOwner() ? [{ icon: "plus" as IconName, label: ctx.kind === "nmr" ? "New NMR reactions" : "New samples", sub: "import into this experiment", href: `#/p/${exp}/import`, on: ctx.module === "import" }] : []),
  ] : []);
  const labItems = $derived<Item[]>([
    { icon: "bookmark", label: "Saved results", sub: "accepted in every experiment", href: "#/lab", on: ctx.module === "lab" && route.q.tab !== "registry" },
    { icon: "registry", label: "Lab registry", sub: "constructs, buffers, sequencing runs", href: "#/lab?tab=registry", on: ctx.module === "lab" && route.q.tab === "registry" },
  ]);
  const nerdItems: Item[] = [
    { icon: "settings", label: "Settings", href: "#/settings" },
    { icon: "home", label: "All experiments", href: "#/" },
    { icon: "keyboard", label: "Keyboard shortcuts", act: () => (ui.help = true), kbd: "?" },
    { icon: "rocket", label: "First-run setup", href: "#/setup" },
  ];
</script>

{#snippet item(it: Item)}
  {#if it.href}
    <a class="um-it" class:on={it.on} href={it.href} onclick={close}><Icon name={it.icon} size={16} /><span class="grow"><span>{it.label}</span>{#if it.sub}<span class="um-sub">{it.sub}</span>{/if}</span>{#if it.kbd}<kbd>{it.kbd}</kbd>{/if}</a>
  {:else}
    <button class="um-it" onclick={() => { close(); it.act?.(); }}><Icon name={it.icon} size={16} /><span class="grow"><span>{it.label}</span>{#if it.sub}<span class="um-sub">{it.sub}</span>{/if}</span>{#if it.kbd}<kbd>{it.kbd}</kbd>{/if}</button>
  {/if}
{/snippet}

<div class="umenu um-win" role="dialog" aria-label="Your menu">
  {#if me}
    <div class="um-head">
      <Avatar id={me.id} />
      <div class="grow ellip"><b>{me.name}</b><div class="faint ellip" style="font-size:11px">{me.netid} · {session.me?.lab?.name ?? "no lab joined"}</div></div>
      <button class="btn ghost sm" onclick={close} aria-label="Close menu" title="Close  Esc"><Icon name="x" size={14} /></button>
    </div>
  {/if}
  {#if here.length}
    <div class="um-h">{expName(exp)}</div>
    {#each here as it (it.label)}{@render item(it)}{/each}
  {/if}
  <div class="um-h">Lab</div>
  {#each labItems as it (it.label)}{@render item(it)}{/each}
  <div class="um-h">nerd</div>
  {#each nerdItems as it (it.label)}{@render item(it)}{/each}
  {#if session.api?.kind === "mock"}
    <div class="um-foot faint">Mock data · view as
      <select bind:value={asSel} onchange={() => viewAs(asSel)} aria-label="View as">
        {#each session.me?.people ?? [] as p (p.id)}<option value={p.id} selected={p.id === meId()}>{p.netid}</option>{/each}
      </select>
    </div>
  {/if}
  {#if session.me?.version}<div class="um-foot faint">nerd v{session.me.version}</div>{/if}
</div>
