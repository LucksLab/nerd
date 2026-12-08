/** Colours for compared results, in order (A, B, C, …); app.css defines --s1 … --s6 for light and dark. */
export const SERIES = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)", "var(--s6)"];
export const seriesColor = (i: number) => SERIES[i % SERIES.length];
/** A, B, C, … for compared results. */
export const letter = (i: number) => (i < 26 ? String.fromCharCode(65 + i) : String(i + 1));
