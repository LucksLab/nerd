import { describe, expect, it } from "vitest";
import { compile, parseName, treatedValue } from "../api/mock/patterns";

describe("name patterns (mock server)", () => {
  const main = compile("{id}-{construct_family}-{construct_name}-{temp}c-{replicate}-{tp_num}-{treated}");
  it("reads tokens up to the next delimiter", () => {
    expect(main.tokens).toEqual(["id", "construct_family", "construct_name", "temp", "replicate", "tp_num", "treated"]);
    expect(parseName("049-fourU-WT-10c-a-1-p", [main])).toEqual({
      pattern: 0, values: { id: "049", construct_family: "fourU", construct_name: "WT", temp: "10", replicate: "a", tp_num: "1", treated: "p" },
    });
  });
  it("falls through to the next pattern, or returns null", () => {
    const under = compile("{id}_{construct_family}_{construct_name}{temp}c_{replicate}_{tp_num}_{treated}");
    expect(parseName("053_fourU_WT10c_a_6_m", [main, under])?.pattern).toBe(1);
    expect(parseName("nothing like it", [main, under])).toBeNull();
  });
  it("maps treated", () => {
    expect(treatedValue("p")).toBe("1");
    expect(treatedValue("m")).toBe("0");
  });
});
