/**
 * Navigation over the API's tree: one node per thing a page can be about
 * (reaction, group, series, NMR reaction), with parents, children and URLs.
 * No science here: progress is whatever the API said.
 */
import type { Id, Progress, Step, Tree, TreeGroup, TreeNmrReaction, TreeReaction, TreeSeries } from "./api/types";
import { fmtTime, sid6, slug } from "./format";
import { hrefOf } from "./router.svelte";

export type Level = "reaction" | "group" | "series" | "nmr";
export type Tab = "count" | "group" | "series" | "reaction";

export interface Node {
  level: Level;
  key: string;
  id: Id;
  experiment: string;
  name: string;
  /** short label for crumbs and the queue: "049", "25_4" */
  short: string;
  sub: string;
  parent: Node | null;
  children: Node[];
  progress: Progress;
  latest: Id | null;
  step: Step;
  rx?: TreeReaction;
  g?: TreeGroup;
  s?: TreeSeries;
  x?: TreeNmrReaction;
}

export interface Index {
  experiment: string;
  kind: Tree["kind"];
  nodes: Map<string, Node>;
  byId: Map<Id, Node>;
  groups: Node[];
  series: Node[];
  reactions: Node[];
  nmrs: Node[];
  /** sample id → reaction node (every sequencing sample) */
  bySample: Map<Id, Node>;
}

export const PARAM: Record<Level, string> = { reaction: "rx", group: "g", series: "s", nmr: "nx" };
export const TAB_OF: Record<Level, Tab> = { reaction: "count", group: "group", series: "series", nmr: "reaction" };
export const LEVEL_NAME: Record<Level, string> = { reaction: "reaction", group: "group", series: "series", nmr: "NMR reaction" };

export function buildIndex(t: Tree): Index {
  const ix: Index = { experiment: t.experiment, kind: t.kind, nodes: new Map(), byId: new Map(), groups: [], series: [], reactions: [], nmrs: [], bySample: new Map() };
  const add = (n: Node) => { ix.nodes.set(n.level + "/" + n.key, n); ix.byId.set(n.id, n); return n; };
  const keys = new Set<string>();
  /** a series' URL key: the end of its ID, made unique (two series can share their temperatures) */
  const seriesKey = (id: string) => { const k0 = slug(id); let k = k0; for (let i = 2; keys.has(k); i++) k = `${k0}-${i}`; keys.add(k); return k; };
  for (const s of t.series) {
    ix.series.push(add({ level: "series", key: seriesKey(s.id), id: s.id, experiment: t.experiment, name: s.label, short: s.label, sub: "", parent: null, children: [], progress: s.progress, latest: s.latest_result, step: "tempgrad", s }));
  }
  for (const g of t.groups) {
    const ser = g.series_id ? ix.byId.get(g.series_id) ?? null : null;
    const gn = add({ level: "group", key: g.label, id: g.id, experiment: t.experiment, name: g.label, short: g.label, sub: g.varies === "time" ? `${g.fixed.temperature_c} °C` : "endpoint", parent: ser, children: [], progress: g.progress, latest: g.latest_result, step: "timecourse", g });
    ix.groups.push(gn);
    for (const r of g.reactions) {
      const rn = add({
        level: "reaction", key: sid6(r.id), id: r.id, experiment: t.experiment, name: r.name, short: r.name.slice(0, 3),
        sub: g.varies !== "time" ? `${r.temperature_c} °C` : r.treated ? fmtTime(r.reaction_time_s) : "untreated (−)",
        parent: gn, children: [], progress: r.progress, latest: r.samples[0]?.latest_result ?? null, step: "mut_count", rx: r,
      });
      gn.children.push(rn);
      ix.reactions.push(rn);
      r.samples.forEach((s) => ix.bySample.set(s.id, rn));
    }
  }
  for (const s of ix.series) s.children = (s.s!.member_ids.map((id) => ix.byId.get(id)).filter(Boolean) as Node[]);
  for (const x of t.nmr_reactions) {
    const ser = ix.byId.get(x.series_id) ?? null;
    const name = `${x.temperature_c} °C · rep ${x.replicate}`;
    const n = add({ level: "nmr", key: sid6(x.id), id: x.id, experiment: t.experiment, name, short: `${x.reaction_type} · ${name}`, sub: x.substrate && x.substrate !== "none" ? x.substrate : "", parent: ser, children: [], progress: x.progress, latest: x.latest_result, step: "nmr_kinetic_fit", x });
    ix.nmrs.push(n);
    if (ser && !ser.children.includes(n)) ser.children.push(n);
  }
  return ix;
}

export function scopeOf(ix: Index | null, q: Record<string, string>): Node | null {
  if (!ix) return null;
  if (q.rx) return ix.nodes.get("reaction/" + q.rx) ?? null;
  if (q.nx) return ix.nodes.get("nmr/" + q.nx) ?? null;
  if (q.g) return ix.nodes.get("group/" + q.g) ?? null;
  if (q.s) return ix.nodes.get("series/" + q.s) ?? null;
  return null;
}

export const isEndpoint = (n: Node | null | undefined) => !!n && n.level === "group" && n.g!.varies !== "time";
export const pathOf = (n: Node) => { const p: Node[] = []; for (let x: Node | null = n; x; x = x.parent) p.unshift(x); return p; };

/** a node's result page */
export function nodeUrl(n: Node, extra: Record<string, string | undefined> = {}): string {
  return hrefOf(`/p/${n.experiment}/${TAB_OF[n.level]}`, { [PARAM[n.level]]: n.key, d: 1, ...extra });
}
/** a step's list (or the node's page on Mutation count), scoped to a node */
export function tabUrl(experiment: string, tab: string, n: Node | null): string {
  return hrefOf(`/p/${experiment}/${tab}`, n ? { [PARAM[n.level]]: n.key } : {});
}
export const siblingsOf = (ix: Index, n: Node): Node[] =>
  n.level === "group" ? ix.groups : n.parent ? n.parent.children : n.level === "series" ? ix.series : [n];
