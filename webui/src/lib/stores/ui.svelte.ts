/** View state that isn't in the URL: panels, menus, toasts, the selection. */
export interface Toast { id: number; icon: string; title: string; body?: string; href?: string }

const saved = (k: string, d: boolean) => (typeof localStorage === "undefined" ? d : localStorage.getItem(k) === null ? d : localStorage.getItem(k) === "1");
const savedNum = (k: string, d: number) => { const v = typeof localStorage === "undefined" ? null : Number(localStorage.getItem(k)); return v && Number.isFinite(v) ? v : d; };
/** Sidebar widths: default and the range a drag keeps them in (px). */
export const WIDTH = { left: { def: 256, min: 200, max: 480 }, right: { def: 300, min: 240, max: 560 } };

export const ui = $state({
  leftCollapsed: saved("nerd.lc", false),
  rightCollapsed: saved("nerd.rc", false),
  leftW: savedNum("nerd.lw", WIDTH.left.def),
  rightW: savedNum("nerd.rw", WIDTH.right.def),
  /** open experiments in the sidebar (Interpret ones prefixed "I:") */
  popen: [] as string[],
  /** open groups and multi-sequencing rows */
  lopen: [] as string[],
  /** right panel sections */
  rsec: { reaction: true, details: true, tasks: true } as Record<string, boolean>,
  /** sidebar group/sort per experiment */
  gs: {} as Record<string, { group: "rg" | "temp" | "probe" | "none"; sort: "name" | "temp" | "time" }>,
  gsOpen: "",
  igb: "exp" as "exp" | "construct" | "probe" | "person",
  igbOpen: false,
  umenu: false,
  search: false,
  newexp: false,
  help: false,
  /** selected rows on a run table, by key; cleared when the table changes */
  selection: [] as string[],
  selTab: "",
  /** results ticked to compare in Interpret */
  icmp: [] as string[],
  /** the last mode, for History, which belongs to neither */
  mode: "process" as "process" | "interpret",
  cli: "",
  toasts: [] as Toast[],
  tip: null as null | { html: string; x: number; y: number },
  trayTask: "",
  logFor: "" as string,
  lastTab: {} as Record<string, string>,
});

let tid = 0;
export function toast(t: Omit<Toast, "id">, ms = 4200) {
  const id = ++tid;
  ui.toasts.push({ ...t, id });
  setTimeout(() => (ui.toasts = ui.toasts.filter((x) => x.id !== id)), ms);
}
export const toggleIn = (list: string[], k: string) => (list.includes(k) ? list.filter((x) => x !== k) : [...list, k]);
export function setCollapsed(side: "left" | "right", v: boolean) {
  if (side === "left") ui.leftCollapsed = v; else ui.rightCollapsed = v;
  try { localStorage.setItem(side === "left" ? "nerd.lc" : "nerd.rc", v ? "1" : "0"); } catch { /* private mode */ }
}
/** Set a sidebar's width (kept in its range) and remember it; null puts it back to its default. */
export function setWidth(side: "left" | "right", px: number | null) {
  const w = WIDTH[side], v = px == null ? w.def : Math.round(Math.min(w.max, Math.max(w.min, px)));
  if (side === "left") ui.leftW = v; else ui.rightW = v;
  try { localStorage.setItem(side === "left" ? "nerd.lw" : "nerd.rw", String(v)); } catch { /* private mode */ }
}
export function showTip(html: string, e: MouseEvent) { ui.tip = { html, x: e.clientX, y: e.clientY }; }
export function hideTip() { ui.tip = null; }
