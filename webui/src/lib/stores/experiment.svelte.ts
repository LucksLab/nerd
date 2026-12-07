/**
 * The open experiment: header, tree (with its navigation index), tasks,
 * staged drops and result summaries. Refetched when the server says so.
 */
import type { Inputs, ExperimentHeader, Result, ResultSummary, ServerEvent, Staged, Task, Tree } from "../api/types";
import { buildIndex, type Index } from "../nodes";
import { api, refreshExperiments } from "./session.svelte";

export const proj = $state({
  id: "",
  header: null as ExperimentHeader | null,
  tree: null as Tree | null,
  ix: null as Index | null,
  tasks: [] as Task[],
  staged: [] as Staged[],
  results: [] as ResultSummary[],
  inputs: null as Inputs | null,
  loading: false,
  error: "",
  /** bumps on every refresh, for views that fetch on their own */
  rev: 0,
});

let unsub: (() => void) | null = null;
let pending: Set<string> = new Set();
let timer: ReturnType<typeof setTimeout> | null = null;
const listeners = new Set<(e: ServerEvent) => void>();
export function onServerEvent(cb: (e: ServerEvent) => void) { listeners.add(cb); return () => listeners.delete(cb); }

export async function openExperiment(id: string) {
  if (proj.id === id) return;
  unsub?.();
  Object.assign(proj, { id, header: null, tree: null, ix: null, tasks: [], staged: [], results: [], inputs: null, loading: true, error: "" });
  try {
    proj.header = await api().experiment(id);
    if (!proj.header.loaded) { proj.loading = false; return; }
    await refresh(["tree", "tasks", "staged", "results"]);
    api().inputs(id).then((i) => { if (proj.id === id) proj.inputs = i; });
    unsub = api().subscribe(id, onEvent);
  } catch (e) {
    proj.error = (e as Error).message;
  }
  proj.loading = false;
}

function onEvent(e: ServerEvent) {
  listeners.forEach((cb) => cb(e));
  if (e.type === "task") { upsertTask(e.task); pending.add("tree"); if (e.task.state === "completed") pending.add("results"); }
  else if (e.type === "result") pending.add("results");
  else if (e.type === "staged") { pending.add("staged"); pending.add("tree"); } // the tree marks dropped samples
  else if (e.type === "tree") { pending.add("tree"); pending.add("results"); }
  if (timer) clearTimeout(timer);
  timer = setTimeout(() => { const p = [...pending]; pending = new Set(); refresh(p); }, 30);
}
function upsertTask(t: Task) {
  const i = proj.tasks.findIndex((x) => x.id === t.id);
  if (i >= 0) proj.tasks[i] = t; else proj.tasks.push(t);
}

export async function refresh(what: string[]) {
  const a = api(), id = proj.id;
  const jobs: Promise<unknown>[] = [];
  if (what.includes("tree")) jobs.push(a.tree(id).then((t) => { if (proj.id === id) { proj.tree = t; proj.ix = buildIndex(t); } }));
  if (what.includes("tasks")) jobs.push(a.tasks(id).then((t) => { if (proj.id === id) proj.tasks = t; }));
  if (what.includes("staged")) jobs.push(a.staged(id).then((s) => { if (proj.id === id) proj.staged = s; }));
  if (what.includes("results")) jobs.push(a.results(id).then((r) => { if (proj.id === id) proj.results = r; }));
  await Promise.all(jobs);
  proj.rev++;
  if (what.includes("tasks") || what.includes("tree")) refreshExperiments().catch(() => {});
}

// ------------------------------------------------------------------ lookups

/** every version of a subject's results for a step, newest first */
export const versionsOf = (subject: string, step?: string) =>
  proj.results.filter((r) => r.subject.id === subject && (!step || r.step === step)).sort((a, b) => b.created_at.localeCompare(a.created_at));
export const summaryOf = (id: string | null | undefined) => (id ? proj.results.find((r) => r.id === id) ?? null : null);
/** the accepted version, if any */
export const acceptedOf = (subject: string, step?: string) => versionsOf(subject, step).find((r) => r.accepted) ?? null;
export const stagedFor = (groupId: string) => proj.staged.filter((s) => s.group_id === groupId);
export const stagedGroups = () => new Set(proj.staged.map((s) => s.group_id));
export const activeTasks = () => proj.tasks.filter((t) => ["queued", "running", "awaiting"].includes(t.state));
export const runningOn = (subject: string) => activeTasks().find((t) => t.subjects.includes(subject)) ?? null;
/** Where a sample is in a submitted mut_count job that runs on it, when the job reports it. */
export const stageOn = (subject: string) => { const t = runningOn(subject); return t?.stages?.find((s) => s.subject === subject) ?? null; };
export const isOwner = () => proj.header?.role === "owner";

// payloads don't change once written: cache them by id
const payloads = new Map<string, Promise<Result>>();
export function fullResult(id: string): Promise<Result> {
  if (!payloads.has(id)) payloads.set(id, api().result(id).catch((e) => { payloads.delete(id); throw e; }));
  return payloads.get(id)!;
}
