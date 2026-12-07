import { describe, expect, it } from "vitest";
import { MockApi } from "../api/mock/mock";

const P = "EKC.07.00.001";
const mk = () => new MockApi({ speed: 0, background: false });

describe("MockApi: the review loop", () => {
  it("stages a suggestion, re-fits into a new version, and accepts it", async () => {
    const api = mk();
    const tree = await api.tree(P);
    const g = tree.groups.find((x) => x.varies === "time" && x.latest_result)!;
    const before = (await api.results(P, { subject: g.id, step: "timecourse" })).length;
    const res = await api.residuals(g.latest_result!);
    expect(Array.isArray(res.suggested)).toBe(true);
    const s = g.reactions[1].samples[0];
    await api.stage(P, { group_id: g.id, kind: "sample", sample_id: s.id, reason: "test", from_step: "timecourse" });
    expect((await api.staged(P, g.id)).length).toBe(1);
    const task = await api.refit(P, g.id);
    expect(task.task_id).toMatch(/^tsk/);
    await new Promise((r) => setTimeout(r, 30));
    const after = await api.results(P, { subject: g.id, step: "timecourse" });
    expect(after.length).toBe(before + 1);
    const newest = after.sort((a, b) => b.created_at.localeCompare(a.created_at))[0];
    expect(newest.fresh).toBe(true);
    await api.accept(newest.id);
    const acc = await api.accepted(P, "timecourse");
    expect(acc.some((r) => r.id === newest.id)).toBe(true);
    const hist = await api.history(P);
    expect(hist[0].kind).toBe("accept");
  });

  it("walks the create draft to an import", async () => {
    const api = mk();
    let d = await api.draftList(P, { source: "local" });
    expect(d.rows.length).toBe(84);
    d = await api.putDraft(P, d);
    expect(d.pattern_counts[0]).toBeGreaterThan(0);
    for (let i = 0; i < 3; i++) {
      const sug = d.unmatched[0] ? await api.suggestPattern(P, d.unmatched[0]) : null;
      if (!sug) break;
      d = await api.putDraft(P, { ...d, patterns: [...d.patterns, sug.pattern] });
    }
    expect(d.unmatched).toEqual([]);
    for (const f of d.fills) d = await api.fill(P, { column: f.column, value: f.suggested });
    // a name the experiment doesn't know: map it, as the details step offers
    const bad = d.rows.flatMap((r, i) => (r.cells.construct.source === "bad" ? [i] : []));
    if (bad.length) d = await api.fill(P, { column: "construct", value: "4U_wt", rows: bad });
    d = await api.findGroups(P);
    d = await api.setLadder(P, "*", null);
    const checks = await api.checkDraft(P);
    expect(checks.filter((c) => !c.ok)).toEqual([]);
    const out = await api.importDraft(P);
    expect(out).toEqual({ ok: true, counts: { samples: 84, reaction_groups: 12 } });
  });

  it("refuses a stale draft", async () => {
    const api = mk();
    const d = await api.draft(P);
    await api.putDraft(P, d);
    await expect(api.putDraft(P, d)).rejects.toThrow(/revision/);
  });
});
