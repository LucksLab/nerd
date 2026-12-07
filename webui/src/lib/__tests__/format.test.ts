import { describe, expect, it } from "vitest";
import { ago, dayLabel, fmtConc, fmtTime, halfLife, int, kilo, median, nice, pct, scale, sciParts, sid6, slug } from "../format";

describe("format", () => {
  it("formats times, concentrations and counts", () => {
    expect(fmtTime(45)).toBe("45 s");
    expect(fmtTime(600)).toBe("10 min");
    expect(fmtTime(11820)).toBe("3.3 h");
    expect(fmtConc(0.0159)).toBe("15.9 mM");
    expect(fmtConc(5e-6)).toBe("5 µM");
    expect(kilo(12345)).toBe("12 k");
    expect(kilo(2_500_000)).toBe("2.50 M");
    expect(pct(12.345)).toBe("12.3 %");
    expect(int(1234.6)).toBe("1,235");
    expect(halfLife(1800)).toBe("30 min");
    expect(halfLife(36000)).toBe("10.0 h");
  });
  it("splits scientific notation", () => {
    expect(sciParts(3.2e-5)).toEqual({ m: "3.20", e: -5 });
  });
  it("says how long ago against the given clock", () => {
    const now = Date.parse("2024-11-30T22:40:00Z");
    expect(ago("2024-11-30T22:39:30Z", now)).toMatch(/just now|s ago|0 min/);
    expect(ago("2024-11-30T22:34:00Z", now)).toBe("6 min ago");
    expect(dayLabel("2024-11-30T22:00:00Z")).toBe("Sat, Nov 30");
  });
  it("makes ids short and slugs stable", () => {
    expect(sid6("smp_0123456789abcdef")).toBe("abcdef");
    expect(slug("4U_wt|pH6.5_A|DMS|10-80C")).toBe("10-80c");
  });
  it("picks nice ticks and linear scales", () => {
    expect(nice(0, 10)).toEqual([0, 2, 4, 6, 8, 10]);
    const s = scale(0, 10, 0, 100);
    expect(s(5)).toBe(50);
    expect(s.inv(25)).toBe(2.5);
    expect(median([3, 1, NaN, 2])).toBe(2);
  });
});

import { parseTimes, timesText } from "../format";
describe("parseTimes", () => {
  it("reads units and separators as the server does", () => {
    expect(parseTimes("30, 60\t2min;1h\n90s")).toEqual([30, 60, 120, 3600, 90]);
    expect(parseTimes("abc, , 5")).toEqual([5]);
    expect(parseTimes(timesText([15, 90, 120, 600, 7200, 5400]))).toEqual([15, 90, 120, 600, 7200, 5400]);
  });
});
