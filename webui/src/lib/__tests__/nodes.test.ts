import { beforeAll, describe, expect, it } from "vitest";
import { MockApi } from "../api/mock/mock";
import { buildIndex, isEndpoint, nodeUrl, pathOf, scopeOf, type Index } from "../nodes";
import { nextUp, queueOf } from "../queue";

const P = "EKC.07.00.001";
let ix: Index;
beforeAll(async () => {
  const api = new MockApi({ speed: 0, background: false });
  ix = buildIndex(await api.tree(P));
});

describe("tree index", () => {
  it("indexes series, groups and reactions", () => {
    expect(ix.groups.length).toBeGreaterThan(10);
    expect(ix.series.length).toBeGreaterThan(0);
    expect(ix.reactions.length).toBeGreaterThan(50);
    const g = ix.nodes.get("group/10_1")!;
    expect(g.children.length).toBe(7);
    expect(pathOf(g.children[0]).map((n) => n.level)).toEqual(["series", "group", "reaction"]);
  });
  it("resolves scope from the query and builds node links", () => {
    const g = scopeOf(ix, { g: "10_1" })!;
    expect(g.name).toBe("10_1");
    expect(nodeUrl(g)).toBe(`#/p/${P}/group?g=10_1&d=1`);
    const rx = g.children[0];
    expect(scopeOf(ix, { rx: rx.key })).toBe(rx);
    expect(scopeOf(ix, {})).toBeNull();
    expect(ix.groups.some(isEndpoint)).toBe(true);
  });
});

describe("queue", () => {
  it("lists what is waiting and moves past the current item", () => {
    const q = queueOf(ix, "group", new Set());
    expect(q.length).toBeGreaterThan(0);
    const first = nextUp(ix, "group", new Set(), null)!;
    expect(first.href).toBe(q[0].href);
    const after = nextUp(ix, "group", new Set(), { node: q[0].node });
    if (q.length > 1) expect(after?.href).not.toBe(q[0].href);
  });
});
