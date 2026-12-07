/**
 * The mock server's name-pattern reader (S10 patterns/preview). The real one
 * lives in services.inputs (moved from nerd/sheetbuilder).
 */

const TOKEN_RE: Record<string, string> = {
  id: "\\d+",
  temp: "\\d+(?:\\.\\d+)?",
  tp_num: "\\d+",
  reaction_time: "\\d+(?:\\.\\d+)?",
  time_min: "\\d+(?:\\.\\d+)?",
  time_hr: "\\d+(?:\\.\\d+)?",
  treated: "p|m|t|u|plus|minus",
};

export interface Compiled { pattern: string; tokens: string[]; re: RegExp }

export function compile(pattern: string): Compiled {
  const tokens: string[] = [];
  let src = "^";
  const parts = pattern.split(/(\{\w+\})/).filter(Boolean);
  parts.forEach((part, i) => {
    const m = part.match(/^\{(\w+)\}$/);
    if (!m) {
      src += part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      return;
    }
    tokens.push(m[1]);
    const next = parts[i + 1];
    const stop = next && !next.startsWith("{") ? next[0].replace(/[\]\\^-]/g, "\\$&") : "";
    src += `(${TOKEN_RE[m[1]] ?? (stop ? `[^${stop}]+?` : ".+?")})`;
  });
  return { pattern, tokens, re: new RegExp(src + "$", "i") };
}

export function parseName(name: string, compiled: Compiled[]): { pattern: number; values: Record<string, string> } | null {
  for (let i = 0; i < compiled.length; i++) {
    const m = name.match(compiled[i].re);
    if (!m) continue;
    const values: Record<string, string> = {};
    compiled[i].tokens.forEach((t, j) => (values[t] = m[j + 1]));
    return { pattern: i, values };
  }
  return null;
}

export const treatedValue = (v: string) => (/^(p|t|plus)$/i.test(v) ? "1" : "0");
