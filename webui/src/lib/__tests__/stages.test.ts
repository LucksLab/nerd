import { describe, expect, it } from "vitest";
import type { TaskStage } from "../api/types";
import { stageWord, stagedProgress, stepClass, stepsOf } from "../stages";

const s = (stage: TaskStage["stage"], n7?: boolean): TaskStage => ({ label: "s1", subject: "smp_1", stage, ...(n7 ? { n7 } : {}) });
const bar = (x: TaskStage) => stepsOf(x).map((_, i) => stepClass(x, i) || "-").join(" ");

describe("mut_count stages", () => {
  it("has a G→A step only for an N7 run", () => {
    expect(stepsOf(s("aligning"))).toEqual(["started", "aligning", "counting", "fetching", "done"]);
    expect(stepsOf(s("aligning", true))).toEqual(["started", "aligning", "counting", "counting_n7", "fetching", "done"]);
  });
  it("draws where a sample is", () => {
    expect(bar(s("counting"))).toBe("done done now - -");
    expect(bar(s("counted"))).toBe("done done done - -");
    expect(bar(s("counting", true))).toBe("done done now - - -");
    expect(bar(s("counting_n7", true))).toBe("done done done now - -");
    expect(bar(s("counted", true))).toBe("done done done done - -");
    expect(bar(s("done", true))).toBe("done done done done done done");
    expect(bar(s("failed", true))).toBe("bad bad bad bad bad bad");
  });
  it("words it", () => {
    expect(stageWord(s("counting_n7", true), { executor: "quest" })).toBe("ShapeMapper counting N7 (G→A)");
    expect(stageWord({ ...s("failed"), message: "ShapeMapper failed for s1 (exit 1): ERROR: x" }, { executor: "quest" })).toBe("failed: ShapeMapper failed for s1 (exit 1): ERROR: x");
  });
  it("gives the task's progress", () => {
    const t = { stages: [s("done", true), s("counting_n7", true)] } as any;
    expect(stagedProgress(t)).toBeCloseTo((1 + 3.5 / 6) / 2);
  });
});
