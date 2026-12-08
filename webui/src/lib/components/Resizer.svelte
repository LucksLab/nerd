<script lang="ts">
  /** A sidebar's draggable edge: drag to resize, double-click for the default width; ←/→ when focused. */
  import { setWidth, ui, WIDTH } from "../stores/ui.svelte";

  let { side }: { side: "left" | "right" } = $props();
  const collapsed = $derived(side === "left" ? ui.leftCollapsed : ui.rightCollapsed);
  const width = () => (side === "left" ? ui.leftW : ui.rightW);
  let drag: { x: number; w: number } | null = null;
  function down(e: PointerEvent) {
    if (e.button !== 0) return;
    drag = { x: e.clientX, w: width() };
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    document.body.classList.add("resizing");
    e.preventDefault();
  }
  function move(e: PointerEvent) {
    if (!drag) return;
    const dx = e.clientX - drag.x;
    setWidth(side, drag.w + (side === "left" ? dx : -dx));
  }
  function up() { drag = null; document.body.classList.remove("resizing"); }
  function key(e: KeyboardEvent) {
    const step = e.shiftKey ? 40 : 10;
    if (e.key === "ArrowLeft") { setWidth(side, width() + (side === "left" ? -step : step)); e.preventDefault(); }
    if (e.key === "ArrowRight") { setWidth(side, width() + (side === "left" ? step : -step)); e.preventDefault(); }
  }
</script>

{#if !collapsed}
  <!-- a window splitter (role=separator, focusable, with a value) is interactive in ARIA -->
  <!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
  <div class="rsz rsz-{side}" role="separator" aria-orientation="vertical" aria-label="Resize the {side} sidebar" aria-valuenow={width()} aria-valuemin={WIDTH[side].min} aria-valuemax={WIDTH[side].max} tabindex="0"
    title="Drag to resize · double-click for the default width"
    onpointerdown={down} onpointermove={move} onpointerup={up} onpointercancel={up} ondblclick={() => setWidth(side, null)} onkeydown={key}></div>
{/if}
