/** Accepted results across experiments, for Interpret's sidebar and gallery. */
import type { ExternalAccepted, ResultSummary, Tree } from "../api/types";
import { buildIndex, type Index, type Node } from "../nodes";
import { api, session } from "./session.svelte";
import { proj } from "./experiment.svelte";

export interface SavedItem {
  exp: string;
  level: "series" | "group" | "nmr";
  node: Node | null;
  ext: ExternalAccepted | null;
  label: string;
  sub: string;
  construct: string;
  probe: string;
  people: string[];
  results: ResultSummary[];
  kids: Node[];
}

export const lab = $state({
  accepted: {} as Record<string, ResultSummary[]>,
  ix: {} as Record<string, Index>,
  external: [] as ExternalAccepted[],
  loaded: false,
});

let inflight: Promise<void> | null = null;
export function loadLab(force = false) {
  if (!session.api) return Promise.resolve(); // not booted yet; the caller's effect runs again once the experiment loads
  if (inflight && !force) return inflight;
  inflight = (async () => {
    const a = api();
    const ps = session.experiments.filter((p) => p.loaded);
    const [ext, ...per] = await Promise.all([
      a.externalAccepted(),
      ...ps.map(async (p) => {
        const [acc, t] = await Promise.all([a.accepted(p.id), p.id === proj.id && proj.tree ? Promise.resolve(proj.tree) : a.tree(p.id)]);
        return { id: p.id, acc, ix: buildIndex(t as Tree) };
      }),
    ]);
    lab.external = ext;
    for (const x of per) { lab.accepted[x.id] = x.acc; lab.ix[x.id] = x.ix; }
    lab.loaded = true;
  })();
  return inflight;
}

export function savedItems(): SavedItem[] {
  const out: SavedItem[] = [];
  for (const [exp, rs] of Object.entries(lab.accepted)) {
    const ix = lab.ix[exp];
    if (!ix) continue;
    const by = new Map<string, ResultSummary[]>();
    for (const r of rs) if (r.step !== "mut_count") (by.get(r.subject.id) ?? by.set(r.subject.id, []).get(r.subject.id)!).push(r);
    const counted = new Set(rs.filter((r) => r.step === "mut_count").map((r) => r.subject.id));
    for (const [sid, list] of by) {
      const n = ix.byId.get(sid);
      if (!n) continue;
      const level = n.level === "series" ? "series" : n.level === "group" ? "group" : "nmr";
      const step = list[0].step;
      out.push({
        exp, level, node: n, ext: null,
        label: n.level === "nmr" ? n.short : n.name,
        sub: step === "tempgrad" ? `${list.length} fit${list.length > 1 ? "s" : ""} · ${[...new Set(list.map((r) => String(r.settings.mode ?? "")))].filter(Boolean).join(" and ")}` : n.sub,
        construct: "4U_wt", probe: "DMS", people: [...new Set(list.map((r) => r.owner))], results: list,
        kids: n.level === "group" ? n.children.filter((c) => c.rx!.samples.some((s) => counted.has(s.id))) : [],
      });
    }
  }
  for (const r of lab.external) {
    out.push({ exp: r.experiment, level: r.step === "tempgrad" ? "series" : r.step === "timecourse" ? "group" : "nmr", node: null, ext: r, label: r.subject_label, sub: `${r.step === "tempgrad" ? "Series fit" : r.step === "timecourse" ? "Group fit" : "Reaction fit"} · ${session.me?.people.find((p) => p.id === r.owner)?.netid ?? r.owner} v${r.version}`, construct: r.construct === "–" ? "(none)" : r.construct, probe: r.probe, people: [r.owner], results: [], kids: [] });
  }
  return out;
}
