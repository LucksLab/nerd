import { describe, expect, it } from "vitest";
import { hrefOf, parseHash } from "../router.svelte";

describe("router", () => {
  it("parses the hash into parts and query", () => {
    expect(parseHash("#/p/EKC.07.00.001/group?g=10_1&d=1")).toEqual({ parts: ["p", "EKC.07.00.001", "group"], q: { g: "10_1", d: "1" } });
    expect(parseHash("")).toEqual({ parts: [], q: {} });
  });
  it("builds links and drops empty values", () => {
    expect(hrefOf("/p/X/count", { rx: "abc123", f: "", seq: null, d: 1 })).toBe("#/p/X/count?rx=abc123&d=1");
    expect(hrefOf("/")).toBe("#/");
  });
  it("round-trips", () => {
    const h = hrefOf("/p/X/import", { step: "names", on: "group/10_1" });
    const r = parseHash(h);
    expect(r.q).toEqual({ step: "names", on: "group/10_1" });
  });
});
