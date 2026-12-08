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
/** Whole decades from lo to hi (log10 units), at most about 12 of them (every 2nd, 5th, … decade on a long axis). */
export const decadeTicks = (lo: number, hi: number) => {
  const out: number[] = [];
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi < lo) return out;
  const a = Math.ceil(lo), b = Math.floor(hi), span = b - a;
  const step = span <= 12 ? 1 : [2, 5, 10, 20, 50, 100].find((s) => span / s <= 12) ?? Math.ceil(span / 12);
  for (let e = Math.ceil(a / step) * step; e <= b; e += step) out.push(e);
  return out;
};
export function csvOf(rows: Record<string, unknown>[]): string {
  if (!rows.length) return "";
  const cols = Object.keys(rows[0]);
  return [cols.join(","), ...rows.map((r) => cols.map((c) => String(r[c] ?? "")).join(","))].join("\n");
}
