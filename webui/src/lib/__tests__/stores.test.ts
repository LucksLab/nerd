import { describe, expect, it } from "vitest";
import { MockApi } from "../api/mock/mock";
import { activeTasks, acceptedOf, isOwner, openExperiment, proj, stagedFor, versionsOf } from "../stores/experiment.svelte";
import { boot, netid, session, vlabel } from "../stores/session.svelte";
import { toggleIn, toast, ui } from "../stores/ui.svelte";

const P = "EKC.07.00.001";

describe("session and experiment stores on MockApi", () => {
  it("boots, opens a experiment and follows server events", async () => {
    const api = new MockApi({ speed: 0, background: false });
    await boot(api);
    expect(session.me?.person.netid).toBe("ekc");
    expect(session.experiments.map((p) => p.id)).toContain(P);
    expect(netid("ppl_smf")).toBe("smf");
    expect(vlabel({ owner: "ppl_ekc", version: 3 })).toBe("ekc v3");

    await openExperiment(P);
    expect(proj.loading).toBe(false);
    expect(proj.ix?.groups.length).toBeGreaterThan(10);
    expect(isOwner()).toBe(true);
    const g = proj.ix!.nodes.get("group/10_1")!;
    const vs = versionsOf(g.id, "timecourse");
    expect(vs.length).toBeGreaterThan(0);
    expect(vs.map((r) => r.created_at)).toEqual([...vs.map((r) => r.created_at)].sort().reverse());
    expect(acceptedOf(g.id, "timecourse")?.accepted).toBe(true);

    // staging arrives as a server event and refreshes the staged list
    const s = g.children[2].rx!.samples[0];
    await api.stage(P, { group_id: g.id, kind: "sample", sample_id: s.id, reason: "test", from_step: "timecourse" });
    await new Promise((r) => setTimeout(r, 80));
    expect(stagedFor(g.id).length).toBe(1);
    expect(activeTasks().every((t) => ["queued", "running", "awaiting"].includes(t.state))).toBe(true);
  });
});

describe("ui store", () => {
  it("toggles list membership and queues toasts", () => {
    expect(toggleIn(["a"], "b")).toEqual(["a", "b"]);
    expect(toggleIn(["a", "b"], "a")).toEqual(["b"]);
    toast({ icon: "✓", title: "Done", body: "" }, 10);
    expect(ui.toasts.at(-1)?.title).toBe("Done");
  });
});
