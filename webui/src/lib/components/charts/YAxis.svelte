<script lang="ts">
  /** Hairline grid with tick labels; `log` labels ticks as powers of ten. */
  import type { Scale } from "../../format";
  let { ys, ticks, x0, x1, fmt = (v: number) => String(v), log = false, title = "" }: { ys: Scale; ticks: number[]; x0: number; x1: number; fmt?: (v: number) => string; log?: boolean; title?: string } = $props();
</script>

{#each ticks as t (t)}
  <line class="gl" x1={x0} x2={x1} y1={ys(t)} y2={ys(t)} />
  <text x={x0 - 6} y={ys(t) + 4} text-anchor="end" class="tabnum">{#if log}10<tspan dy="-5" font-size="8">{t}</tspan>{:else}{fmt(t)}{/if}</text>
{/each}
{#if title && ticks.length}<text transform="translate(12,{(ys(ticks[0]) + ys(ticks[ticks.length - 1])) / 2}) rotate(-90)" text-anchor="middle">{title}</text>{/if}
