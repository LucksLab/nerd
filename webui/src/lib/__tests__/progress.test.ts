import { describe, expect, it } from "vitest";
import { aggregate, sp } from "../api/mock/progress";

describe("progress (mock server)", () => {
  it("rolls items up into one step", () => {
    const a = aggregate([sp("accepted", ""), sp("ran", ""), sp("none", "")]);
    expect(a.n_total).toBe(3);
    expect(a.n_ran).toBe(1);
    expect(a.n_accepted).toBe(1);
  });
});
