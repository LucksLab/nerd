import { describe, expect, it } from "vitest";
import { decadeTicks } from "../components/charts/tip";

describe("decadeTicks", () => {
  it("gives every decade on a short axis", () => {
    expect(decadeTicks(-4.3, -1.2)).toEqual([-4, -3, -2]);
  });
  it("keeps a long axis to about 12 ticks", () => {
    // a site whose fit could not pin k_obs down had an s.e. of ln k_obs of 6.5e8; the axis must not hang
    const t = decadeTicks(-17, 2.8e8);
    expect(t.length).toBeLessThanOrEqual(13);
    expect(decadeTicks(-18, -4)).toEqual([-18, -16, -14, -12, -10, -8, -6, -4]);
  });
  it("gives nothing for an axis it cannot draw", () => {
    expect(decadeTicks(NaN, 1)).toEqual([]);
    expect(decadeTicks(-1, Infinity)).toEqual([]);
    expect(decadeTicks(2, 1)).toEqual([]);
  });
});
