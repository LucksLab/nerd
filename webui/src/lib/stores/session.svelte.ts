/** Who you are, which adapter, the server's clock and the experiment list. */
import type { Api } from "../api";
import type { Me, Person, ExperimentSummary } from "../api/types";

export const session = $state({
  api: null as Api | null,
  me: null as Me | null,
  experiments: [] as ExperimentSummary[],
  /** server clock − browser clock, so "3 min ago" agrees with the server */
  skew: 0,
  error: "",
});

export const api = (): Api => session.api!;
export const nowMs = () => Date.now() + session.skew;
export const meId = () => session.me?.person.id ?? "";
export function person(id: string): Person {
  return session.me?.people.find((p) => p.id === id) ?? { id, netid: id.replace(/^ppl_/, ""), name: id };
}
export const netid = (id: string) => person(id).netid;
/** an experiment's name (its ID is an exp_ ID) */
export const expName = (id: string) => session.experiments.find((x) => x.id === id)?.name ?? id;
/** "ekc v3" */
export const vlabel = (r: { owner: string; version: number }) => `${netid(r.owner)} v${r.version}`;

export async function boot(a: Api) {
  session.api = a;
  const [me, experiments] = await Promise.all([a.me(), a.experiments()]);
  session.me = me;
  session.skew = Date.parse(me.now) - Date.now();
  session.experiments = experiments;
}
export async function refreshExperiments() {
  session.experiments = await api().experiments();
}
