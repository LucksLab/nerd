/**
 * "Next to review" (N): the first item in this step's queue, then the later
 * steps. Built from the API's progress states; groups with staged drops first.
 */
import type { Index, Node, Tab } from "./nodes";
import { nodeUrl } from "./nodes";

export const STEPS_OF = (kind: "probing" | "nmr" | "both"): Tab[] => (kind === "nmr" ? ["reaction", "series"] : kind === "both" ? ["count", "group", "reaction", "series"] : ["count", "group", "series"]);
export const STEP_LABEL: Record<Tab, string> = { count: "Mutation count", group: "Group fit", series: "Series fit", reaction: "Reaction fit" };

export interface QItem { node: Node; seq?: string; href: string; label: string }

export function queueOf(ix: Index, tab: Tab, stagedGroups: Set<string>): QItem[] {
  const Q: QItem[] = [];
  if (tab === "count") {
    for (const n of ix.reactions) {
      const s = n.rx!.samples[0];
      if (s?.latest_result && !s.dropped && s.progress.mut_count?.state === "ran") Q.push({ node: n, seq: "1", href: nodeUrl(n), label: `${n.short} · ${n.sub}` });
    }
  } else if (tab === "group") {
    const gs = ix.groups.filter((g) => g.g!.varies === "time" && g.latest);
    const staged = gs.filter((g) => stagedGroups.has(g.id));
    const fresh = gs.filter((g) => !stagedGroups.has(g.id) && g.progress.timecourse?.state === "ran");
    for (const g of [...staged, ...fresh]) Q.push({ node: g, href: nodeUrl(g), label: `${g.name} · ${g.sub}` });
  } else if (tab === "series") {
    for (const s of ix.series) if (s.latest && s.progress.tempgrad?.state === "ran") Q.push({ node: s, href: nodeUrl(s), label: s.name });
  } else if (tab === "reaction") {
    for (const n of ix.nmrs) if (n.progress.nmr_kinetic_fit?.state === "ran") Q.push({ node: n, href: nodeUrl(n), label: n.short });
  }
  return Q;
}

export function nextUp(ix: Index, tab: string, stagedGroups: Set<string>, current?: { node: Node; seq?: string } | null): { href: string; label: string; title: string } | null {
  const st = STEPS_OF(ix.kind);
  let i = st.indexOf(tab as Tab);
  if (i < 0) i = 0;
  for (let j = i; j < st.length; j++) {
    const Q = queueOf(ix, st[j], stagedGroups).filter((x) => !(current && x.node.id === current.node.id && (x.seq ?? "1") === (current.seq ?? "1")));
    if (Q.length) return { href: Q[0].href, label: j === i ? `Next to review · ${Q.length}` : `Next: ${STEP_LABEL[st[j]]} · ${Q.length}`, title: `${STEP_LABEL[st[j]]} · ${Q[0].label}` };
  }
  return null;
}
