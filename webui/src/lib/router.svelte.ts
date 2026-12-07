/** Hash routing: the URL hash is the state, so every view can be copied as a link. */
export interface Route { parts: string[]; q: Record<string, string> }

export function parseHash(hash: string): Route {
  const [path, q = ""] = hash.replace(/^#/, "").split("?");
  return { parts: path.split("/").filter(Boolean), q: Object.fromEntries(new URLSearchParams(q)) };
}
export function hrefOf(path: string, q: Record<string, string | number | undefined | null> = {}): string {
  const qs = new URLSearchParams(Object.entries(q).filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => [k, String(v)])).toString();
  return "#" + path + (qs ? "?" + qs : "");
}

export const route = $state<Route>(parseHash(typeof location === "undefined" ? "" : location.hash));

if (typeof window !== "undefined") {
  window.addEventListener("hashchange", () => {
    const r = parseHash(location.hash);
    route.parts = r.parts;
    route.q = r.q;
  });
}

export function go(href: string) { location.hash = href.replace(/^#/, ""); }
export function setQ(patch: Record<string, string | number | undefined | null>) {
  const q: Record<string, string | number | undefined | null> = { ...route.q, ...patch };
  go(hrefOf("/" + route.parts.join("/"), q));
}
