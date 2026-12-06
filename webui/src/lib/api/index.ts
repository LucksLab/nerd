/** Picks the adapter: `?api=http` talks to the server; MockApi is the default until the backend lands. */
import type { Api } from "./api";
import { HttpApi } from "./http";

export type { Api } from "./api";

export function chooseApi(search: string = typeof location === "undefined" ? "" : location.search): "mock" | "http" {
  const v = new URLSearchParams(search).get("api");
  return v === "http" ? "http" : "mock";
}

export async function makeApi(kind = chooseApi()): Promise<Api> {
  if (kind === "http") return new HttpApi();
  const { MockApi } = await import("./mock/mock");
  return new MockApi();
}
