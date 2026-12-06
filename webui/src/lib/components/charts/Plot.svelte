<script lang="ts">
  /** A plot's frame: title, subtitle, controls, and Copy data / SQL. */
  import type { Snippet } from "svelte";
  import { toast } from "../../stores/ui.svelte";
  import { csvOf } from "./tip";

  let { id, title, sub = "", rows = [], sql = "", extra, children }: { id: string; title: string; sub?: string; rows?: Record<string, unknown>[]; sql?: string; extra?: Snippet; children: Snippet } = $props();
  function copy(what: "csv" | "sql") {
    const text = what === "csv" ? csvOf(rows) : `nerd query "${sql}"`;
    navigator.clipboard?.writeText(text).catch(() => {});
    toast({ icon: "⧉", title: what === "csv" ? `Copied ${rows.length} rows as CSV` : "Copied the query", body: what === "sql" ? text : undefined });
  }
</script>

<div class="plot" id="plot-{id}">
  <header>
    <h3>{@html title}</h3><span class="sub">{@html sub}</span>
    {#if extra}{@render extra()}{/if}
    <span class="tools" title="Copy this plot's data">
      {#if rows.length}<button class="btn ghost sm" onclick={() => copy("csv")}>Copy data</button>{/if}
      {#if sql}<button class="btn ghost sm" onclick={() => copy("sql")}>SQL</button>{/if}
    </span>
  </header>
  {@render children()}
</div>
