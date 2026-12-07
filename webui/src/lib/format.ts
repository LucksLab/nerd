/** Display formatting only: the API sends store units (s, M, °C, 1/s); these make them readable. */

export const esc = (s: unknown) =>
  String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

export const fmtTime = (s: number) => (s < 120 ? `${+s.toFixed(0)} s` : s < 7200 ? `${(s / 60).toFixed(0)} min` : `${(s / 3600).toFixed(1)} h`);
/**
 * Pasted reaction times in seconds, as the server reads them (parse_ladder_text):
 * commas, tabs, semicolons or new lines between values; 30s, 5min, 1h, or bare seconds.
 */
export function parseTimes(text: string): number[] {
  const out: number[] = [];
  for (const raw of (text ?? "").split(/[,\t\n;]+|\s{2,}/)) {
    const m = raw.trim().match(/^(-?\d+\.?\d*)\s*([a-zA-Z]*)$/);
    if (!m) continue;
    const unit = m[2].toLowerCase();
    const k = ["m", "min", "mins", "minute", "minutes"].includes(unit) ? 60 : ["h", "hr", "hrs", "hour", "hours"].includes(unit) ? 3600 : 1;
    out.push(+m[1] * k);
  }
  return out;
}
/** Times as a line the parser reads back: 30s, 2min, 1.5h */
export const timesText = (ts: number[]) => ts.map((s) => (s < 120 || s % 60 ? `${+s.toFixed(3)}s` : s < 7200 || s % 3600 ? `${s / 60}min` : `${s / 3600}h`)).join(", ");
export const fmtConc = (m: number) => (m >= 1e-3 ? `${+(m * 1e3).toPrecision(3)} mM` : `${+(m * 1e6).toPrecision(3)} µM`);
export const fmtK = (k: number) => `${k.toExponential(2)} s⁻¹`;
/** 1.23×10<sup>-4</sup> as parts, for templates that render the exponent */
export function sciParts(v: number): { m: string; e: number } {
  if (!Number.isFinite(v) || v === 0) return { m: "0", e: 0 };
  const e = Math.floor(Math.log10(Math.abs(v)));
  return { m: (v / 10 ** e).toFixed(2), e };
}
export const sciHtml = (v: number) => { const { m, e } = sciParts(v); return `${m}×10<sup>${e}</sup>`; };
/** 1.2 M, 340 k */
export const kilo = (x: number) => (!Number.isFinite(x) ? "–" : x >= 1e6 ? (x / 1e6).toFixed(2) + " M" : Math.round(x / 1000).toLocaleString("en-US") + " k");
export const pct = (x: number, d = 1) => (Number.isFinite(x) ? `${x.toFixed(d)} %` : "–");
export const int = (x: number) => (Number.isFinite(x) ? Math.round(x).toLocaleString("en-US") : "–");
export const halfLife = (s: number) => { const min = s / 60; return min < 120 ? `${min.toFixed(0)} min` : `${(min / 60).toFixed(1)} h`; };

export function ago(iso: string, nowMs: number): string {
  const d = (nowMs - Date.parse(iso)) / 60000;
  return d < 1 ? "just now" : d < 60 ? `${Math.round(d)} min ago` : d < 1440 ? `${Math.round(d / 60)} h ago` : `${Math.round(d / 1440)} d ago`;
}
export const dayLabel = (iso: string) =>
  new Date(iso).toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric", timeZone: "UTC" });

export const ntName = (b: string) => (b === "T" ? "U" : b);
export const ntColor = (b: string) => `var(--nt-${ntName(b)})`;

export const STEPNAME: Record<string, string> = { mut_count: "Mutation count", timecourse: "Group fit", tempgrad: "Series fit", nmr_kinetic_fit: "Reaction fit" };
export const STEPSHORT: Record<string, string> = { mut_count: "Mut. count", timecourse: "Group fit", tempgrad: "Series fit", nmr_kinetic_fit: "Reaction fit" };

export const initials = (name: string, netid: string) => {
  const w = (name || netid).replace(/\./g, " ").split(/\s+/).filter(Boolean);
  return (w.length > 1 ? w[0][0] + w[w.length - 1][0] : (w[0] || "?").slice(0, 2)).toUpperCase();
};
export const PCOL: Record<string, string> = { ppl_ekc: "#5b3fd6", ppl_smf: "#0b8a6a", ppl_jdl: "#c2562b" };

/** nice tick values for an axis */
export function nice(d0: number, d1: number, n = 5): number[] {
  const span = d1 - d0 || 1, step0 = Math.pow(10, Math.floor(Math.log10(span / n))), err = (n * step0) / span;
  const step = step0 * (err <= 0.15 ? 10 : err <= 0.35 ? 5 : err <= 0.75 ? 2 : 1);
  const out: number[] = [];
  for (let v = Math.ceil(d0 / step) * step; v <= d1 + 1e-12; v += step) out.push(+v.toPrecision(12));
  return out;
}
export type Scale = ((v: number) => number) & { inv: (p: number) => number };
export function scale(d0: number, d1: number, r0: number, r1: number): Scale {
  const f = ((v: number) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0)) as Scale;
  f.inv = (p: number) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0);
  return f;
}
export const median = (a: number[]) => { const s = a.filter(Number.isFinite).slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };
export const sid6 = (id: string) => id.slice(-6);
export const slug = (id: string) => id.split("|").pop()!.toLowerCase().replace(/[^a-z0-9_]+/g, "-");

/**
 * A timecourse site's fitted modification fraction at time t (s). nerd's model is
 * 1 − e^(−κ(1 − e^(−k_deg·t))) + fmod0; the fixtures' is baseline + amp·(1 − e^(−k_obs·t)).
 */
export function fitAt(s: { kappa?: number | null; fmod0?: number | null; kdeg_per_s?: number | null; amp?: number; baseline?: number; kobs_per_s: number }, t: number): number {
  if (s.kappa != null && s.kdeg_per_s != null) return 1 - Math.exp(-s.kappa * (1 - Math.exp(-s.kdeg_per_s * t))) + (s.fmod0 ?? 0);
  return (s.baseline ?? 0) + (s.amp ?? 0) * (1 - Math.exp(-s.kobs_per_s * t));
}
