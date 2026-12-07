/** `use:tip={html}`: the shared hover tooltip. Values in the HTML are escaped by the caller. */
import { hideTip, showTip } from "../../stores/ui.svelte";

export function tip(node: Element, html: string) {
  let h = html;
  const move = (e: Event) => showTip(h, e as MouseEvent);
  node.addEventListener("mouseenter", move);
  node.addEventListener("mousemove", move);
  node.addEventListener("mouseleave", hideTip);
  return {
    update(v: string) { h = v; },
    destroy() { node.removeEventListener("mouseenter", move); node.removeEventListener("mousemove", move); node.removeEventListener("mouseleave", hideTip); hideTip(); },
  };
}
/** "10⁻⁵"-style tick label parts for log axes */
export const decadeTicks = (lo: number, hi: number) => { const out: number[] = []; for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) out.push(e); return out; };
export function csvOf(rows: Record<string, unknown>[]): string {
  if (!rows.length) return "";
  const cols = Object.keys(rows[0]);
  return [cols.join(","), ...rows.map((r) => cols.map((c) => String(r[c] ?? "")).join(","))].join("\n");
}
