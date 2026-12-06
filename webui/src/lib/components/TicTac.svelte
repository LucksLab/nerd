<script lang="ts">
  /** One segment per step. Empty: not analysed · yellow: ran · green: accepted; partial fills bottom-up. */
  import type { StepProgress } from "../api/types";
  import { hideTip, showTip } from "../stores/ui.svelte";
  import { esc } from "../format";

  let { segs, names }: { segs: (StepProgress | undefined)[]; names: string[] } = $props();
  const CLS: Record<string, string> = { none: "", ran: "d", accepted: "a", running: "r", excluded: "x", na: "n" };

  function cls(s: StepProgress | undefined) {
    if (!s) return "n";
    if (s.state === "ran" && s.n_total > 1 && (s.n_accepted || s.n_ran < s.n_total)) return "p";
    if (s.state === "ran" && s.n_total > 1 && s.n_ran === s.n_total) return "d";
    return CLS[s.state];
  }
  function style(s: StepProgress | undefined) {
    if (!s || cls(s) !== "p") return undefined;
    const tot = s.n_total || 1, a = (s.n_accepted / tot) * 100, b = ((s.n_accepted + s.n_ran) / tot) * 100;
    const border = s.n_accepted && !s.n_ran && s.n_accepted === tot ? "var(--ok)" : s.n_accepted + s.n_ran ? "var(--warn)" : "var(--ink-3)";
    return `border-color:${border};background:linear-gradient(to top, var(--ok) 0 ${a}%, var(--warn) ${a}% ${b}%, transparent ${b}%)`;
  }
  const tip = $derived(segs.map((s, i) => `<div class="pt"><b>${esc(names[i] ?? "")}</b><span>${esc(s?.note ?? "doesn't apply")}</span></div>`).join(""));
</script>

<span class="pill" role="img" aria-label={segs.map((s, i) => `${names[i]}: ${s?.note ?? "n/a"}`).join("; ")} onmouseenter={(e) => showTip(tip, e)} onmousemove={(e) => showTip(tip, e)} onmouseleave={hideTip}>
  {#each segs as s, i (i)}<i class={cls(s)} style={style(s)}></i>{/each}
</span>
