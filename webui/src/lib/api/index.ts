/**
 * Picks the adapter. The built app, served by `nerd ui`, talks to the server (HttpApi);
 * `npm run dev` has no server behind it, so it runs on the fixtures (MockApi).
 * `?api=mock` or `?api=http` chooses either way.
 */
import type { Api } from "./api";
import { HttpApi } from "./http";

export type { Api } from "./api";

export function chooseApi(search: string = typeof location === "undefined" ? "" : location.search, dev: boolean = !!import.meta.env?.DEV): "mock" | "http" {
  const v = new URLSearchParams(search).get("api");
  if (v === "http" || v === "mock") return v;
  return dev ? "mock" : "http";
}

export async function makeApi(kind = chooseApi()): Promise<Api> {
  if (kind === "http") return new HttpApi();
  const { MockApi } = await import("./mock/mock");
  return new MockApi();
}
