/** HttpApi: the same interface over the real FastAPI layer (B3), under /api. */
import type { Api } from "./api";
import type { Draft, RunRequest, ServerEvent, SheetColumn, StageRequest, Step } from "./types";

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch("api" + path, {
    method,
    headers: body === undefined ? {} : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${method} ${path}: ${res.status} ${await res.text()}`);
  const type = res.headers.get("content-type") || "";
  return (type.includes("json") ? res.json() : res.text()) as Promise<T>;
}
const get = <T>(p: string) => call<T>("GET", p);
const post = <T>(p: string, b: unknown = {}) => call<T>("POST", p, b);
const qs = (o: Record<string, unknown>) => {
  const s = new URLSearchParams(Object.entries(o).filter(([, v]) => v !== undefined && v !== null).map(([k, v]) => [k, String(v)])).toString();
  return s ? "?" + s : "";
};
const P = (p: string) => `/experiments/${encodeURIComponent(p)}`;

export class HttpApi implements Api {
  readonly kind = "http" as const;
  me = () => get<any>("/me");
  experiments = () => get<any>("/experiments");
  experiment = (p: string) => get<any>(P(p));
  tree = (p: string) => get<any>(`${P(p)}/tree`);
  inputs = (p: string) => get<any>(`${P(p)}/inputs`);
  results = (p: string, q = {}) => get<any>(`${P(p)}/results${qs(q)}`);
  result = (id: string) => get<any>(`/results/${id}`);
  resultLog = (id: string) => get<string>(`/results/${id}/log`);
  accept = (id: string) => post<any>(`/results/${id}/accept`);
  unaccept = (id: string) => post<any>(`/results/${id}/unaccept`);
  reject = (id: string) => post<any>(`/results/${id}/reject`);
  residuals = (id: string) => get<any>(`/results/${id}/residuals`);
  kdegContext = (id: string) => get<any>(`/results/${id}/kdeg-context`);
  staged = (p: string, group?: string) => get<any>(`${P(p)}/staged${qs({ group })}`);
  stage = (p: string, body: StageRequest) => post<any>(`${P(p)}/staged`, body);
  unstage = (id: string) => call<void>("DELETE", `/staged/${id}`);
  refit = (p: string, g: string) => post<any>(`${P(p)}/groups/${g}/refit`);
  spec = (step: Step) => get<any>(`/specs/${step}`);
  dryRun = (p: string, body: RunRequest) => post<any>(`${P(p)}/run`, { ...body, dry_run: true });
  run = (p: string, body: RunRequest) => post<any>(`${P(p)}/run`, { ...body, dry_run: false });
  tasks = (p: string) => get<any>(`${P(p)}/tasks`);
  task = (id: string) => get<any>(`/tasks/${id}`);
  taskLogs = (id: string) => get<string>(`/tasks/${id}/logs`);
  subscribe(p: string, cb: (e: ServerEvent) => void) {
    const es = new EventSource(`api${P(p)}/events`);
    es.onmessage = (m) => cb(JSON.parse(m.data));
    return () => es.close();
  }
  checkExecutor = (name: string) => post<any>(`/executors/${name}/check`);
  history = (p: string, o: { before?: string; limit?: number } = {}) => get<any>(`${P(p)}/history${qs(o)}`);
  draft = (p: string) => get<any>(`${P(p)}/draft`);
  putDraft = (p: string, d: Draft) => call<any>("PUT", `${P(p)}/draft`, d);
  draftList = (p: string, body: object) => post<any>(`${P(p)}/draft/list`, body);
  previewPatterns = (p: string, patterns: string[]) => post<any>(`${P(p)}/draft/patterns/preview`, { patterns });
  suggestPattern = (p: string, name: string) => post<any>(`${P(p)}/draft/patterns/suggest`, { name });
  tokens = () => get<any>("/tokens");
  fill = (p: string, body: { column: SheetColumn; value: string; rows?: number[] }) => post<any>(`${P(p)}/draft/fill`, body);
  findGroups = (p: string) => post<any>(`${P(p)}/draft/groups/find`);
  setLadder = (p: string, label: string, ladder: number | null) => post<any>(`${P(p)}/draft/groups/${encodeURIComponent(label)}/ladder`, { ladder });
  ladders = () => get<any>("/ladders");
  checkDraft = (p: string) => post<any>(`${P(p)}/draft/check`);
  importDraft = (p: string) => post<any>(`${P(p)}/draft/import`);
  writeConfig = (p: string, csv: boolean) => post<any>(`${P(p)}/draft/write-config`, { csv });
  accepted = (p: string, step?: Step) => get<any>(`${P(p)}/accepted${qs({ step })}`);
  externalAccepted = () => get<any>("/lab/accepted");
  settings = () => get<any>("/settings");
  registry = () => get<any>("/lab/registry");
}
