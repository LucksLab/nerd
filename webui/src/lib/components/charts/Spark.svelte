<script lang="ts">
  let { vals, w = 90, h = 22, col = "var(--ink-3)" }: { vals: number[]; w?: number; h?: number; col?: string } = $props();
  const v = $derived(vals.map((x) => (Number.isFinite(x) && x > 0 ? x : 0)));
  const max = $derived(Math.max(0, ...v) || 1);
</script>

<svg width={w} height={h} aria-hidden="true">{#each v as x, i (i)}<rect x={(i * w) / v.length} y={h - (x / max) * h} width={Math.max(1, w / v.length - 0.5)} height={(x / max) * h} fill={col} />{/each}</svg>
