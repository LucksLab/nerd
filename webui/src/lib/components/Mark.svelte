<script lang="ts">
  /** A small status mark: QC status or task state. */
  let { s }: { s: string } = $props();
  const M: Record<string, [string, string]> = {
    completed: ["ok", "✓"], completed_with_warnings: ["warn", "!"], partial_success: ["warn", "◐"], failed: ["fail", "✕"], failed_qc: ["fail", "✕"],
    running: ["run", ""], queued: ["run", ""], awaiting: ["run", ""], notrun: ["none", "–"],
  };
  const m = $derived(M[s] ?? ["none", "–"]);
  const LBL: Record<string, string> = { completed: "passed", completed_with_warnings: "warnings", partial_success: "partly", failed: "failed", failed_qc: "failed QC", running: "running", queued: "queued", awaiting: "collecting", notrun: "not run" };
</script>

<span class="mk {m[0]}" title={LBL[s] ?? s} aria-label={LBL[s] ?? s}>{m[1]}</span>
