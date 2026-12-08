/**
 * HttpApi: the Api interface over the real FastAPI layer (B3), under /api.
 *
 * The API (docs/design/ui-handoff-v7.md §4) is the contract; the UI's types
 * (./types.ts) came first, from the fixtures. This adapter maps one onto the
 * other in a single place, so the pages need not know which server they are
 * talking to. Where the API has nothing to say (the lab module, A6), it
 * answers empty rather than inventing data.
 */
import type { Api } from "./api";
import type {
  CheckItem, Draft, EntityFields, EntityType, NtRow, RegistryStatus, KnownEntry, AssignableType, StagedFiles, Folder, NewExperiment, RegistryKind, SheetImported, DraftGroup, DraftRow, DryRun, ExecutorCheck, ExecutorSetupStatus, ExperimentHeader, ExperimentKind, ExperimentSummary, HistoryEvent,
  Id, ImportOutcome, Inputs, Kdeg, KdegContext, Ladder, Me, PatternPreview, Progress, ProgressState, Registry, Residuals, Result,
  ResultQuery, ResultSummary, RunRequest, ServerEvent, Settings, SheetColumn, StageRequest, Staged, Step, StepProgress, StepSpec, Task,
  TaskState, Token, Tree, TreeGroup, TreeNmrReaction, TreeReaction, TreeSample, TreeSeries,
  QuestSsh, SetupChecks,
} from "./types";
import { SHEET_COLUMNS } from "./types";

// ------------------------------------------------------------------ transport

/** An error the server refused with: its status and the API's {error, hint}. */
export class ApiError extends Error {
  constructor(readonly status: number, message: string, readonly hint: string | null = null, readonly type: string | null = null) { super(message); }
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch("api" + path, {
    method,
    headers: body === undefined ? {} : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const type = res.headers.get("content-type") || "";
  if (!res.ok) {
    let msg = `${method} ${path}: ${res.status}`, hint: string | null = null, etype: string | null = null;
    if (type.includes("json")) {
      const j = await res.json().catch(() => null);
      const detail = j?.detail;
      msg = j?.error ?? (typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map((d: any) => d.msg).join("; ") : msg);
      hint = j?.hint ?? null;
      etype = j?.type ?? null;
    } else {
      msg = (await res.text()) || msg;
    }
    throw new ApiError(res.status, hint ? `${msg} (${hint})` : msg, hint, etype);
  }
  return (type.includes("json") ? res.json() : res.text()) as Promise<T>;
}
const get = <T = any>(p: string) => call<T>("GET", p);
const post = <T = any>(p: string, b: unknown = {}) => call<T>("POST", p, b);
const qs = (o: Record<string, unknown>) => {
  const s = new URLSearchParams(Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => [k, String(v)])).toString();
  return s ? "?" + s : "";
};
const E = (e: string) => `/experiments/${encodeURIComponent(e)}`;
const num = (v: unknown): number => (v === null || v === undefined || v === "" ? NaN : Number(v));

// ------------------------------------------------------------------ progress

const STATE: Record<string, ProgressState> = {
  none: "none", ran: "ran", accepted: "accepted", running: "running", excluded: "excluded", na: "na", partial: "ran", failed: "none",
};
const STATE_WORD: Record<string, string> = {
  none: "not analysed yet", ran: "ran, not reviewed yet", accepted: "accepted", running: "running", excluded: "left out on purpose",
  na: "doesn't apply", partial: "partly done",
};

/** One progress entry from the tree (S7) as the tic-tacs read it. */
export function stepProgress(p: any): StepProgress {
  if (!p) return { state: "na", note: "doesn't apply", n_accepted: 0, n_ran: 0, n_total: 0, running: false };
  const parts: string[] = [];
  if (p.n_total > 1) parts.push(`${p.n_accepted} accepted · ${p.n_ran} not reviewed · ${p.n_total} in all`);
  else parts.push(STATE_WORD[p.state] ?? p.state);
  if (p.n_staged) parts.push(`${p.n_staged} drop${p.n_staged > 1 ? "s" : ""} staged`);
  if (p.n_excluded && p.n_total > 1) parts.push(`${p.n_excluded} left out`);
  if (p.version && p.n_total <= 1) parts.push(`v${p.version}`);
  if (p.note) parts.push(p.note);
  return {
    state: STATE[p.state] ?? "none",
    note: parts.join(" · "),
    n_accepted: p.n_accepted ?? 0,
    n_ran: p.n_ran ?? 0,
    n_total: p.n_total ?? 0,
    running: !!p.running,
  };
}
const progressOf = (p: Record<string, any> | undefined): Progress =>
  Object.fromEntries(Object.entries(p ?? {}).map(([k, v]) => [k, stepProgress(v)])) as Progress;

// ------------------------------------------------------------------ results

const TASK_STATE: Record<string, TaskState> = {
  pending: "queued", submitted: "queued", running: "running", awaiting_collection: "awaiting", collecting: "running",
  completed: "completed", completed_with_warnings: "completed_with_warnings", partial_success: "completed_with_warnings",
  failed: "failed", failed_qc: "failed", cancelled: "failed", cached: "completed",
};

function summary(r: any, experiment: string): ResultSummary {
  const qc = r.qc ?? { status: r.status, checks: [] };
  // nerd 0.3 keeps a tempgrad's mode per fit; the pages read settings.mode
  const settings = r.step === "tempgrad" && r.settings && r.settings.mode === undefined && r.settings.fits?.[0]?.mode
    ? { ...r.settings, mode: r.settings.fits[0].mode } : r.settings ?? {};
  return {
    ...r,
    settings,
    experiment,
    qc: { status: qc.status ?? r.status, checks: (qc.checks ?? []).map((c: any) => ({ ...c, value: c.value ?? "–", level: c.level ?? "ok" })) },
    pick: r.pick ?? null,
    accepted: !!r.accepted,
    is_latest: !!r.is_latest,
    fresh: !!r.fresh,
    metrics: r.metrics ? metricsObj(r.metrics) : undefined,
    changes: r.changes ? changesOf(r.changes) : undefined,
  };
}
function metricsObj(m: any): any {
  if (!Array.isArray(m)) return m;
  return Object.fromEntries(m.map((x: any) => [x.name, x.value]));
}
function changesOf(c: any) {
  const dropped = c.dropped ?? [];
  return {
    from_result: c.refit_of,
    dropped: dropped.map((d: any) => d.kind === "point" ? `${d.sample_name ?? d.sample ?? d.sample_id} at ${d.site}` : d.sample_name ?? d.sample ?? d.sample_id).join(", "),
    dropped_samples: dropped.filter((d: any) => d.kind === "sample").map((d: any) => d.sample_id),
    dropped_points: dropped.filter((d: any) => d.kind === "point").length,
    median_r2_before: num(c.median_r2_before),
    median_r2_after: num(c.median_r2_after),
    n_sites_moved: c.n_sites_moved ?? 0,
  };
}

/** The k_deg checks that reached warn or fail, in words ("uses 30 % of sites (warn below 50 %)"). */
function kdegFlags(k: any): string[] {
  const pc = (v: number) => `${Math.round(v * 100)} %`;
  const say: Record<string, (v: number, c: any) => string> = {
    kdeg_ci95_rel: (v, c) => `95 % CI ±${pc(v)} (warn above ±${pc(c.warn)})`,
    global_sites_fraction: (v, c) => `global fit uses ${pc(v)} of sites (warn below ${pc(c.warn)})`,
    global_chi2_red: (v, c) => `χ²_red ${v.toFixed(2)} (warn above ${c.warn})`,
    kdeg_reference_fold: (v, c) => `${v.toFixed(1)}× from the NMR reference (warn above ${c.warn}×)`,
  };
  const out: string[] = [];
  for (const c of k.checks ?? []) {
    if (c.level !== "warn" && c.level !== "fail") continue;
    const v = Number(c.value);
    out.push(c.message ?? (say[c.name] && Number.isFinite(v) ? say[c.name](v, c) : `${c.name} ${c.value}`));
  }
  // a flag the server names that no check above covers
  for (const name of k.flags ?? []) if (!(k.checks ?? []).some((c: any) => c.name === name && (c.level === "warn" || c.level === "fail"))) out.push(String(name));
  return out;
}

function kdegOf(k: any): Kdeg | null {
  if (!k || k.value_per_s == null) return null;
  const value = num(k.value_per_s);
  const ratio = num(k.nmr_ratio);
  const ref = k.reference;
  return {
    value_per_s: value,
    se_per_s: num(k.se_per_s),
    half_life_s: num(k.half_life_s),
    ci95: (k.ci95 ?? [NaN, NaN]) as [number, number],
    n_sites: k.n_sites ?? 0,
    n_sites_total: k.n_sites_total ?? 0,
    chi2_red: num(k.chi2_red),
    nmr_per_s: ref?.kdeg_per_s != null ? num(ref.kdeg_per_s) : Number.isFinite(ratio) && ratio ? value / ratio : NaN,
    nmr_ratio: ratio,
    flags: kdegFlags(k),
    sites_used: k.sites_used ?? [],
    sites_used_from: k.sites_used_from ?? null,
    checks: k.checks ?? [],
  };
}

function payloadOf(step: Step, p: any): any {
  if (!p) return p;
  if (step === "mut_count") {
    const rx = p.reactivity ?? {};
    const vt = (p.valtypes ?? []).includes("modrate") ? "modrate" : p.valtypes?.[0] ?? "modrate";
    const nums = (a: any[] | undefined) => (a ?? []).map(num);
    return { reactivity: { site: rx.site ?? [], base: rx.base ?? "", modrate: nums(rx[vt]), depth: nums(rx.depth) }, metrics: metricsObj(p.metrics ?? []), valtypes: p.valtypes ?? [], histograms: p.histograms ?? null };
  }
  if (step === "timecourse") {
    const site = (s: any) => ({
      ...s, kobs_per_s: num(s.kobs_per_s), log_kobs: num(s.log_kobs), log_kobs_err: num(s.log_kobs_err), r2: num(s.r2),
      kappa: s.kappa ?? null, fmod0: s.fmod0 ?? null, kdeg_per_s: s.kdeg_per_s ?? null,
    });
    return { ...p, sites: (p.sites ?? []).map(site), rounds: (p.rounds ?? []).map((r: any) => ({ ...r, sites: (r.sites ?? []).map(site) })), kdeg: kdegOf(p.kdeg) };
  }
  if (step === "nmr_kinetic_fit") {
    const t = p.trace;
    let trace = null;
    if (t && Array.isArray(t.t_s) && t.t_s.length) {
      const values = (t.values ?? t.fraction ?? []).map(num);
      trace = { t_s: t.t_s.map(num), fraction: values, fitted: t.fitted ? t.fitted.map(num) : null, species: t.species ?? null, units: t.units ?? null };
    }
    return { ...p, k_per_s: num(p.k_per_s), k_err_per_s: num(p.k_err_per_s), trace };
  }
  return p;
}

// ------------------------------------------------------------------ the draft (S10)

/** The sheet's columns, as the UI names them, to the draft's columns. */
const COLUMN: Record<SheetColumn, string> = {
  sample: "sample_name", construct: "construct", temperature: "temperature", replicate: "replicate", tp: "",
  treated: "treated", reaction_time: "reaction_time", probe: "probe", probe_concentration: "probe_concentration",
  buffer: "buffer", RT: "RT", done_by: "done_by", sequencing_run: "sequencing_run_name", r1: "r1_file", r2: "r2_file",
};
const ORIGIN: Record<string, string> = { fastq: "fastq", pattern: "name", batch: "bulk", group: "group", manual: "hand" };
const FILL_COLUMNS: SheetColumn[] = ["probe", "probe_concentration", "buffer", "RT", "done_by", "sequencing_run", "temperature", "replicate"];
/** The UI writes {token}; the draft and nerd samples write [token]. */
const toServerPattern = (p: string) => p.replace(/\{(\w+)\}/g, "[$1]");
const toUiPattern = (p: string) => p.replace(/\[(\w+)\]/g, "{$1}");
const mostCommon = (vals: string[]) => {
  const n = new Map<string, number>();
  for (const v of vals) if (v) n.set(v, (n.get(v) ?? 0) + 1);
  return [...n.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? "";
};

interface DraftState { raw: any; summary: Draft["summary"]; overwrite: boolean; ladders: Ladder[] }

function draftOf(st: DraftState): Draft {
  const d = st.raw;
  const rows: DraftRow[] = (d.rows ?? []).map((r: any) => {
    const cells = {} as DraftRow["cells"];
    for (const [k] of SHEET_COLUMNS) {
      const col = COLUMN[k];
      if (k === "tp") { const v = r.context?.tp_num ?? r.context?.tp ?? ""; cells[k] = { value: v === "" ? "" : String(v), source: v === "" ? "" : "name" }; continue; }
      const v = r.values?.[col];
      const origin = r.origins?.[col] ?? "";
      const bad = (k === "construct" || k === "buffer" || k === "sequencing_run") && v && d.resolution?.[col]?.[v] === "missing";
      cells[k] = { value: v === null || v === undefined ? "" : String(v), source: (bad ? "bad" : ORIGIN[origin] ?? "") as any };
    }
    return { cells, pattern: r.pattern_index ?? null, uid: r.uid } as DraftRow;
  });
  const patterns = (d.patterns ?? []).map(toUiPattern);
  const counts = patterns.map((_: string, i: number) => (d.rows ?? []).filter((r: any) => r.pattern_index === i).length);
  const groups: DraftGroup[] | null = d.groups?.length
    ? d.groups.map((g: any) => ({
      label: g.label, varies: g.varies === "time" ? "time" : "temperature",
      conditions: Object.entries(g.fixed ?? {}).filter(([, v]) => v !== "" && v !== null).map(([k, v]) => `${k} ${v}`).join(" · "),
      n_samples: g.n_rows ?? g.rows?.length ?? 0, n_time_points: g.timepoints?.length ?? 0,
      ladder: g.ladder ? Math.max(-1, st.ladders.findIndex((l) => l.name === g.ladder.name)) : null,
      suggested_ladder: null, ladder_points: g.ladder?.points_s ?? null, needs_ladder: !!g.needs_ladder, key_id: g.key_id,
    }))
    : null;
  return {
    experiment: d.experiment,
    revision: d.revision,
    owner: d.owner,
    saved_at: d.updated_at ?? "",
    source: { kind: d.source === "quest" ? "quest" : "local", dirs: { local: d.source === "quest" ? "" : d.fq_dir ?? "", quest: d.source === "quest" ? d.fq_dir ?? "" : "" } },
    summary: st.summary ?? (rows.length ? { files: rows.length * 2, pairs: rows.length, unpaired: 0 } : null),
    rows,
    patterns,
    pattern_counts: (d.counts?.read ?? 0) > 0 || counts.some((n: number) => n) ? counts : [],
    unmatched: (d.rows ?? []).filter((r: any) => r.unmatched).map((r: any) => r.values?.sample_name ?? ""),
    overwrite_hand_edits: st.overwrite,
    fills: FILL_COLUMNS.map((c) => ({ column: c, suggested: mostCommon(rows.map((r) => r.cells[c].value)) })),
    groups,
    created: !!d.last_import,
    staged: { construct: d.staged?.construct ?? [], buffer: d.staged?.buffer ?? [], sequencing_run: d.staged?.sequencing_run ?? [] },
    resolution: { construct: d.resolution?.construct ?? {}, buffer: d.resolution?.buffer ?? {}, sequencing_run: d.resolution?.sequencing_run_name ?? {} },
  };
}

// ------------------------------------------------------------------ the adapter

export class HttpApi implements Api {
  readonly kind = "http" as const;
  private inputsCache = new Map<string, Promise<Inputs>>();
  private kinds = new Map<string, ExperimentKind>();
  private drafts = new Map<string, DraftState>();
  private ladderCache: Ladder[] = [];
  /** series ID → its members, from the last tree: POST /run takes groups and NMR reactions, not series */
  private seriesMembers = new Map<string, Id[]>();
  /** the experiment the page is in, for calls that take ?experiment= */
  private current = "";

  // who and where
  me = () => get<Me>("/me");
  async experiments(): Promise<ExperimentSummary[]> {
    const r = await get("/experiments");
    return (r.experiments ?? []).map((x: any) => { this.kinds.set(x.id, x.kind); return { ...x, title: x.title ?? "", loaded: x.loaded !== false }; });
  }
  async experiment(e: string): Promise<ExperimentHeader> {
    this.current = e;
    const x = await get(E(e));
    this.kinds.set(e, x.kind);
    return { ...x, title: x.title ?? "", loaded: x.loaded !== false };
  }

  // tree (S7)
  async tree(e: string): Promise<Tree> {
    const [t, inputs, staged] = await Promise.all([get(`${E(e)}/tree`), this.inputs(e), this.staged(e).catch(() => [] as Staged[])]);
    const samples = new Map(inputs.samples.map((s) => [s.id, s]));
    const runs = new Map(inputs.sequencing_runs.map((r) => [r.id, r]));
    const rgFixed = new Map(inputs.reaction_groups.map((g) => [g.id, g.fixed]));
    const noRun = { id: "", name: "", date: "", sequencer: "" };
    const stagedSample = new Map(staged.filter((s) => s.kind === "sample").map((s) => [s.sample_id, s]));

    // series: those a tempgrad result made, then one candidate per set of conditions no series covers yet
    const series: TreeSeries[] = (t.series ?? []).map((s: any) => ({
      id: s.id, label: s.label ?? s.id, kind: s.source === "nmr" ? "nmr" : s.source === "endpoint" ? "endpoint" : "time",
      member_ids: [...(s.group_ids ?? []), ...(s.nmr_reaction_ids ?? [])],
      latest_result: s.progress?.tempgrad?.result_id ?? null, progress: { tempgrad: stepProgress(s.progress?.tempgrad) },
    }));
    const known = new Set(series.map((s) => s.id));
    const candidate = (id: string, label: string, kind: TreeSeries["kind"], member: Id): string => {
      let s = series.find((x) => x.id === id);
      if (!s) {
        s = { id, label, kind, member_ids: [], latest_result: null, progress: { tempgrad: { state: "none", note: "no series fit yet", n_accepted: 0, n_ran: 0, n_total: 1, running: false } }, candidate: true };
        series.push(s);
      }
      if (!s.member_ids.includes(member)) s.member_ids.push(member);
      return id;
    };
    const seriesOf = (cell: any, member: Id, fallback: () => string): string | null => {
      const ids: string[] = (cell?.series ?? []).filter((x: string) => known.has(x));
      return ids.find((x) => series.find((s) => s.id === x)?.member_ids.includes(member)) ?? ids[0] ?? fallback();
    };

    const groups: TreeGroup[] = (t.groups ?? []).map((g: any) => {
      const fixed = rgFixed.get(g.id) ?? {};
      const time = g.varies === "time";
      const gp = progressOf(g.progress);
      const reactions: TreeReaction[] = (g.reactions ?? []).map((r: any) => {
        const inp = samples.get(r.id);
        const st = stagedSample.get(r.id);
        const seq: TreeSample[] = (r.sequencing_samples ?? []).map((s: any, i: number) => {
          const si = samples.get(s.id) ?? inp;
          return {
            id: s.id, key: String(i + 1), run: (si && runs.get(si.sequencing_run)) ?? noRun, topup: s.kind === "derived_sample",
            r1: si?.r1 ?? "", r2: si?.r2 ?? "", latest_result: s.progress?.mut_count?.result_id ?? null,
            dropped: st && i === 0 ? { reason: st.reason, staged: true } : null,
            progress: progressOf(s.progress),
          };
        });
        const mc = stepProgress(r.progress?.mut_count);
        const leftOut = mc.state === "excluded";
        return {
          id: r.id, name: r.name ?? r.id, temperature_c: num(r.temperature_c), reaction_time_s: num(r.time_s), treated: !!r.treated,
          replicate: r.replicate ?? 1, group_id: g.id, samples: seq, left_out: leftOut,
          progress: {
            mut_count: mc,
            timecourse: !time ? stepProgress(null) : st ? { ...gp.timecourse!, state: "excluded", note: `dropped: ${st.reason}; the group needs a re-fit` } : leftOut ? { ...gp.timecourse!, state: "excluded", note: "left out of the group's fit" } : gp.timecourse!,
            tempgrad: gp.tempgrad ?? stepProgress(null),
          },
        };
      });
      const label = [g.construct, g.buffer, g.probe].filter(Boolean).join(" · ");
      const series_id = seriesOf(g.progress?.tempgrad, g.id, () => candidate(`candidate|${g.varies}|${[g.construct, g.buffer, g.probe].join("_")}`, label || "series", time ? "time" : "endpoint", g.id));
      return {
        id: g.id, label: g.label, varies: time ? "time" : "temperature",
        fixed: { temperature_c: g.temperature_c ?? (fixed as any).temperature_c, reaction_time_s: (fixed as any).reaction_time_s },
        series_id, reactions, latest_result: g.progress?.timecourse?.result_id ?? null, last_failure: null,
        progress: gp,
      };
    });
    const nmr: TreeNmrReaction[] = (t.nmr_reactions ?? []).map((x: any) => {
      const label = `NMR ${x.reaction_type === "deg" ? "degradation" : "adduction"}${x.substrate && x.substrate !== "none" ? " · " + x.substrate : ""}`;
      const series_id = seriesOf(x.progress?.tempgrad, x.id, () => candidate(`candidate|nmr|${x.reaction_type}_${x.substrate ?? "none"}`, label, "nmr", x.id))!;
      return {
        id: x.id, reaction_type: x.reaction_type, temperature_c: num(x.temperature_c), replicate: x.replicate ?? 1, substrate: x.substrate ?? null,
        series_id, latest_result: x.progress?.nmr_kinetic_fit?.result_id ?? null, progress: progressOf(x.progress), label: x.label,
      };
    });
    // a series' members follow the tree's membership, so a group in several series is listed under the one it shows in
    for (const s of series) s.member_ids = s.member_ids.filter((id) => groups.some((g) => g.id === id && g.series_id === s.id) || nmr.some((x) => x.id === id && x.series_id === s.id));
    for (const s of series) this.seriesMembers.set(s.id, s.member_ids);
    const kind: ExperimentKind = this.kinds.get(e) ?? (groups.length && nmr.length ? "both" : nmr.length ? "nmr" : "probing");
    return { experiment: e, kind, groups, series: series.filter((s) => s.member_ids.length), nmr_reactions: nmr };
  }
  inputs(e: string): Promise<Inputs> {
    if (!this.inputsCache.has(e)) {
      this.inputsCache.set(e, get(`${E(e)}/inputs`).then((i) => ({ ...i, derived_samples: i.derived_samples ?? [] })).catch((err) => { this.inputsCache.delete(e); throw err; }));
    }
    return this.inputsCache.get(e)!;
  }

  // results
  async results(e: string, q: ResultQuery = {}): Promise<ResultSummary[]> {
    const r = await get(`${E(e)}/results${qs({ step: q.step, subject: q.subject, owner: q.owner, latest: q.latest ? "true" : "false" })}`);
    return (r.results ?? []).map((x: any) => summary(x, e));
  }
  async result(id: string): Promise<Result> {
    const r = await get(`/results/${id}`);
    return { ...summary(r, this.current), payload: payloadOf(r.step, r.payload) } as Result;
  }
  resultLog = (id: string) => get<string>(`/results/${id}/log`);
  accept = async (id: string) => summary(await post(`/results/${id}/accept`), this.current);
  unaccept = async (id: string) => summary(await post(`/results/${id}/unaccept`), this.current);
  reject = async (id: string) => summary(await post(`/results/${id}/reject`), this.current);

  // review loop
  async residuals(id: string): Promise<Residuals> {
    const r = await get(`/results/${id}/residuals`);
    const samples = r.samples ?? [];
    return {
      result_id: r.result_id,
      times: samples.map((s: any) => num(s.time_s)),
      sites: (r.sites ?? []).map((s: any) => (typeof s === "number" ? s : s.site)),
      samples: samples.map((s: any) => s.sample_id),
      cells: r.cells ?? [],
      left_out: r.left_out ?? samples.filter((s: any) => s.excluded).map((s: any) => s.sample_id),
      excluded_points: r.excluded_points ?? [],
      threshold_sd: num(r.threshold?.warn ?? r.threshold_sd),
      suggested: (r.suggested ?? []).map((s: any) => ({ sample_id: s.sample_id, site: s.site ?? null, valtype: s.valtype ?? r.valtype ?? "modrate" })),
      valtype: r.valtype,
    };
  }
  async kdegContext(id: string): Promise<KdegContext> {
    const k = await get(`/results/${id}/kdeg-context`);
    const checks: any[] = k.kdeg?.checks ?? [];
    const warn = (name: string) => { const c = checks.find((x) => x.name === name); return c?.warn ?? NaN; };
    const fold = warn("kdeg_reference_fold");
    return {
      groups: (k.groups ?? []).map((g: any) => ({ group_id: g.group_id, label: g.label, temperature_c: num(g.temperature_c), kdeg_per_s: num(g.kdeg_per_s), se: num(g.se), result_id: g.result_id })),
      nmr: (k.nmr ?? []).map((n: any) => ({ temperature_c: num(n.temperature_c), k_per_s: num(n.k_per_s), se: num(n.se) })),
      nmr_fit: k.nmr_fit ? { ea_kcal_per_mol: num(k.nmr_fit.ea_kcal_per_mol), ln_a: num(k.nmr_fit.ln_a), reference: { experiment: this.current, label: k.nmr_fit.target_label ?? "NMR Arrhenius fit" } } : null,
      free_round_kdeg: (k.free_round_kdeg ?? []).map((x: any) => num(typeof x === "number" ? x : x.kdeg_per_s)).filter(Number.isFinite),
      thresholds: {
        ci_rel: warn("kdeg_ci95_rel"), coverage: warn("global_sites_fraction"), chi2_red: warn("global_chi2_red"),
        nmr_ratio: Number.isFinite(fold) ? [1 / fold, fold] : [NaN, NaN],
      },
      candidates: k.candidates ?? [],
    };
  }
  async staged(e: string, group?: string): Promise<Staged[]> {
    const r = await get(`${E(e)}/staged${qs({ group })}`);
    return (r.staged ?? []).map(stagedOf);
  }
  async stage(e: string, body: StageRequest): Promise<Staged[]> {
    const { from_step, ...rest } = body;
    void from_step;
    const r = await post(`${E(e)}/staged`, rest);
    return (r.staged ?? []).map(stagedOf);
  }
  unstage = async (id: string) => { await call("DELETE", `/staged/${id}`); };
  refit = (e: string, g: string) => post<{ task_id: string }>(`${E(e)}/groups/${encodeURIComponent(g)}/refit`, {});

  // running steps
  async spec(step: Step): Promise<StepSpec> {
    const s = await get(`/specs/${step}${qs({ experiment: this.current })}`);
    const props = Object.fromEntries(Object.entries(s.properties ?? {}).map(([k, v]: [string, any]) => [k, {
      ...v, type: v.type ?? "", description: v.description ?? "", default: v.default === null || v.default === undefined ? "" : typeof v.default === "object" ? JSON.stringify(v.default) : String(v.default),
      "x-unit": v["x-unit"] ?? "", "x-source": SOURCE[v["x-source"]] ?? v["x-source"] ?? "",
    }]));
    return { step, title: s.title ?? step, type: "object", properties: props };
  }
  async dryRun(e: string, body: RunRequest): Promise<DryRun> {
    const r = await post(`${E(e)}/run`, this.runBody(body, true));
    return { ...r, selection: r.selection ?? [], commands: [r.command, ...(r.commands ?? [])].filter(Boolean), makes: r.makes ?? 0 };
  }
  run = (e: string, body: RunRequest) => post<{ task_id: string }>(`${E(e)}/run`, this.runBody(body, false));
  private runBody(b: RunRequest, dry: boolean) {
    const subjects = [...new Set(b.subjects.flatMap((s) => this.seriesMembers.get(s) ?? [s]))];
    return { step: b.step, subjects, set: b.set, uses: b.uses, exclude: b.exclude, outliers: b.outliers, executor: b.executor, force: b.force, dry_run: dry };
  }
  async tasks(e: string): Promise<Task[]> {
    const r = await get(`${E(e)}/tasks`);
    return (r.tasks ?? []).map(taskOf);
  }
  task = async (id: string) => taskOf(await get(`/tasks/${id}`));
  taskLogs = (id: string) => get<string>(`/tasks/${id}/logs`);
  cancelTask = async (id: string) => taskOf(await post(`/tasks/${id}/cancel`));
  subscribe(e: string, cb: (ev: ServerEvent) => void) {
    const es = new EventSource(`api${E(e)}/events`);
    es.onmessage = (m) => {
      const d = JSON.parse(m.data);
      if (d.type === "task") cb({ type: "task", task: taskOf(d.task) });
      else if (d.type === "result") cb({ type: "result", result: summary(d.result, e) });
      else if (d.type === "event") cb({ type: "event", event: eventOf(d.event, e) });
      else if (d.type === "staged") cb({ type: "staged" });
      else if (d.type === "tree") { this.inputsCache.delete(e); cb({ type: "tree" }); }
    };
    return () => es.close();
  }
  async newExperiment(body: NewExperiment): Promise<ExperimentSummary> {
    const x = await post("/experiments", body);
    if (x.id) this.kinds.set(x.id, x.kind);
    return { ...x, title: x.title ?? "", loaded: x.loaded !== false };
  }
  chooseFolder = async (): Promise<Folder | null> => (await post("/folders/choose")).folder ?? null;
  findFolder = async (name: string): Promise<Folder[]> => (await post("/folders/find", { name })).folders ?? [];
  chooseFile = async (): Promise<string | null> => (await post("/files/choose")).path ?? null;
  async openFolder(path: string): Promise<ExperimentSummary> {
    const x = await post("/experiments/open", { path });
    if (x.id) this.kinds.set(x.id, x.kind);
    return { ...x, title: x.title ?? "", loaded: x.loaded !== false };
  }
  importSheet = (e: string, path: string) => post<SheetImported>(`${E(e)}/import-sheet`, { path });
  saveSetting = async (section: string, key: string, value: string, confirmLab = false, experiment?: string | null) => {
    const e = experiment === undefined ? this.current : experiment ?? undefined;
    await post(`/settings/value${qs({ experiment: e })}`, { section, key, value, confirm_lab: confirmLab });
  };
  saveIdentity = async (name: string, netid: string) => { await post("/setup/identity", { name, netid }); };
  joinLab = async (path: string) => { await post("/setup/lab", { path }); };
  executorSetupStatus = (name: string) => get<ExecutorSetupStatus>(`/setup/executor/${encodeURIComponent(name)}`);
  saveExecutorLogin = async (name: string, ssh_host: string, netid?: string, lab: { account?: string; partition?: string; containerSif?: string; confirmLab?: boolean } = {}) => {
    await post("/setup/executor", { name, ssh_host, netid, account: lab.account, partition: lab.partition, container_sif: lab.containerSif, confirm_lab: lab.confirmLab ?? false });
  };
  sshAliases = async (): Promise<string[]> => (await get("/setup/ssh-aliases")).aliases ?? [];
  labFolder = async () => (await get<{ path: string | null }>("/setup/lab-folder")).path;
  questSsh = (netid: string) => get<QuestSsh>(`/setup/quest-ssh${qs({ netid })}`);
  addQuestSsh = (netid: string, alias?: string) => post<{ alias: string; message: string }>("/setup/quest-ssh", { netid, alias: alias || null });
  makeExecutorFolders = (name: string) => post<{ ok: boolean; message: string; hint?: string }>(`/setup/executor/${encodeURIComponent(name)}/folders`);
  setupChecks = (executor = "quest") => get<SetupChecks>(`/setup/checks${qs({ executor })}`);
  addRegistryEntry = (kind: RegistryKind, fields: Record<string, string | number | string[]>) => post<{ status: string; id: string }>("/lab/registry", { kind, fields });
  checkExecutor = (name: string) => post<ExecutorCheck>(`/executors/${encodeURIComponent(name)}/check${qs({ experiment: this.current })}`);

  // history
  async history(e: string, o: { before?: string; limit?: number } = {}): Promise<HistoryEvent[]> {
    const r = await get(`${E(e)}/history${qs({ before: o.before, limit: o.limit })}`);
    return (r.events ?? []).map((x: any) => eventOf(x, e));
  }

  // create (S10): the server keeps the draft and its revision; every change answers with the new draft
  private async draftState(e: string): Promise<DraftState> {
    let st = this.drafts.get(e);
    if (!st) {
      const [raw, ladders] = await Promise.all([get(`${E(e)}/draft`), this.ladders()]);
      st = { raw, summary: null, overwrite: false, ladders };
      this.drafts.set(e, st);
    }
    return st;
  }
  private async change(e: string, path: string, body: Record<string, unknown>, method = "POST"): Promise<any> {
    const st = await this.draftState(e);
    let r: any;
    try {
      r = await call(method, `${E(e)}/draft${path}`, { revision: st.raw.revision, ...body });
    } catch (err) {
      if ((err as ApiError).status === 409) this.drafts.delete(e); // someone else changed it: read it again
      throw err;
    }
    if (r?.draft) st.raw = r.draft;
    return r;
  }
  async draft(e: string): Promise<Draft> {
    this.drafts.delete(e);
    return draftOf(await this.draftState(e));
  }
  async putDraft(e: string, d: Draft): Promise<Draft> {
    const st = await this.draftState(e);
    st.overwrite = d.overwrite_hand_edits;
    const cur = draftOf(st);
    if (d.patterns.join("\n") !== cur.patterns.join("\n")) {
      await this.change(e, "/patterns/apply", { patterns: d.patterns.map(toServerPattern), force: d.overwrite_hand_edits });
    } else if (JSON.stringify(d.rows) !== JSON.stringify(cur.rows)) {
      const raw = st.raw.rows ?? [];
      const rows = d.rows.map((r, i) => {
        const values = { ...(raw[i]?.values ?? {}) };
        for (const [k] of SHEET_COLUMNS) if (COLUMN[k] && r.cells[k].value !== cur.rows[i]?.cells[k].value) values[COLUMN[k]] = r.cells[k].value;
        return { uid: raw[i]?.uid, values };
      });
      await this.change(e, "", { rows }, "PUT");
    }
    return draftOf(st);
  }
  async draftList(e: string, body: { source?: "local" | "quest"; dir?: string; listing?: string; names?: string }): Promise<Draft> {
    const r = await this.change(e, "/list", body.listing ? { listing: body.listing } : body.names ? { names: body.names } : { source: body.source, dir: body.dir });
    const st = this.drafts.get(e)!;
    st.summary = { files: r.result.files, pairs: r.result.pairs, unpaired: r.result.unpaired?.length ?? 0 };
    return draftOf(st);
  }
  async previewPatterns(e: string, patterns: string[]): Promise<PatternPreview> {
    const r = await post(`${E(e)}/draft/patterns/preview`, { patterns: patterns.map(toServerPattern) });
    return {
      pattern_counts: (r.patterns ?? []).map((p: any) => p.matched ?? 0),
      unmatched: (r.unmatched ?? []).map((u: any) => u.sample_name),
      rows: (r.rows ?? []).map((x: any) => ({ name: x.sample_name, pattern: x.pattern ?? null, values: x.values ?? {} })),
    };
  }
  async suggestPattern(e: string, name: string) {
    const r = await post(`${E(e)}/draft/patterns/suggest`, { name });
    return r.pattern ? { pattern: toUiPattern(r.pattern), note: r.message ?? "" } : null;
  }
  async tokens(): Promise<Token[]> {
    const r = await get("/tokens");
    return (r.tokens ?? []).map((t: any) => ({ name: t.name, help: `${t.description ?? ""}${t.column ? ` Fills ${t.column}.` : ""}`, color: null }));
  }
  async fill(e: string, body: { column: SheetColumn; value: string; rows?: number[] }): Promise<Draft> {
    const st = await this.draftState(e);
    const uids = body.rows?.map((i) => st.raw.rows[i]?.uid).filter((u: unknown) => u !== undefined);
    await this.change(e, "/fill", { column: COLUMN[body.column], value: body.value, rows: uids });
    return draftOf(st);
  }
  entityFields = () => get<EntityFields>("/entity-fields");
  async stageEntity(e: string, type: EntityType, record: Record<string, string>, ntRows?: NtRow[]) {
    const r = await this.change(e, "/stage", { entity_type: type, record, nt_rows: ntRows ?? null });
    return { draft: draftOf(this.drafts.get(e)!), registry: (r?.result?.registry ?? null) as RegistryStatus };
  }
  async unstageEntity(e: string, type: EntityType, value: string): Promise<Draft> {
    await this.change(e, "/unstage", { entity_type: type, value });
    return draftOf(this.drafts.get(e)!);
  }
  ntRows = (e: string, sequence: string, copyFrom?: string) =>
    post<{ nt_rows: NtRow[]; source: string }>(`${E(e)}/draft/nt-rows`, { sequence, copy_from: copyFrom || null });
  async stageFiles(e: string, paths: string[]) {
    const r = await this.change(e, "/stage-files", { paths });
    return { draft: draftOf(this.drafts.get(e)!), result: r.result as StagedFiles };
  }
  knownEntries = async (e: string, type: AssignableType): Promise<KnownEntry[]> => (await get<{ entries: KnownEntry[] }>(`${E(e)}/draft/known/${type}`)).entries;
  async assignEntity(e: string, type: AssignableType, value: string, key: string) {
    const r = await this.change(e, "/assign", { entity_type: type, value, key });
    return { draft: draftOf(this.drafts.get(e)!), ref: r.result.ref as string, rows: r.result.rows as number, staged: !!r.result.staged };
  }
  async findGroups(e: string): Promise<Draft> {
    await this.change(e, "/groups/find", {});
    return draftOf(this.drafts.get(e)!);
  }
  async setLadder(e: string, label: string, ladder: number | null): Promise<Draft> {
    const st = await this.draftState(e);
    const ladders = st.ladders.length ? st.ladders : await this.ladders();
    if (label === "*") {
      // every time group without one gets the first saved ladder long enough for it
      for (const g of (st.raw.groups ?? []).filter((x: any) => x.varies === "time" && !x.ladder)) {
        const l = ladders.find((x) => x.times_s.length >= (g.timepoints?.length ?? 0));
        if (l) await this.change(e, `/groups/${encodeURIComponent(g.label)}/ladder`, { ladder: l.name });
      }
    } else {
      const l = ladder === null ? null : ladders[ladder];
      await this.change(e, `/groups/${encodeURIComponent(label)}/ladder`, l ? { ladder: l.name } : {});
    }
    return draftOf(st);
  }
  async setLadderTimes(e: string, label: string, text: string, name?: string): Promise<Draft> {
    const st = await this.draftState(e);
    await this.change(e, `/groups/${encodeURIComponent(label)}/ladder`, name ? { text, name } : { text });
    return draftOf(st);
  }
  async saveLadder(name: string, text: string): Promise<Ladder[]> {
    await post("/ladders", { name, text });
    return this.ladders();
  }
  async ladders(): Promise<Ladder[]> {
    const r = await get("/ladders");
    this.ladderCache = (r.ladders ?? []).map((l: any) => ({ name: l.name, times_s: l.points_s ?? [] }));
    for (const st of this.drafts.values()) st.ladders = this.ladderCache;
    return this.ladderCache;
  }
  async checkDraft(e: string): Promise<CheckItem[]> {
    const r = await post(`${E(e)}/draft/check`);
    return (r.checks ?? []).map((c: any) => ({ step: c.step, ok: !!c.ok, message: c.message }));
  }
  async importDraft(e: string): Promise<ImportOutcome> {
    const r = await this.change(e, "/import", {});
    this.inputsCache.delete(e);
    const issue = (x: any) => x.line ?? [x.code, x.hint ?? x.message].filter(Boolean).join(": ");
    return {
      ok: !!r.ok, counts: r.counts ? { samples: r.counts.samples ?? 0, reaction_groups: r.counts.reaction_groups ?? 0 } : undefined,
      errors: (r.errors ?? []).map(issue), added_to_lab: r.added_to_lab ?? [],
    };
  }
  async writeConfig(e: string, csv: boolean) {
    const r = await this.change(e, "/write-config", { csv });
    return { paths: r.paths ?? [] };
  }

  // interpret, settings, lab
  async accepted(e: string, step?: Step): Promise<ResultSummary[]> {
    const r = await get(`${E(e)}/accepted${qs({ step })}`);
    return (r.results ?? []).map((x: any) => summary(x, e));
  }
  /** The lab module (A6) is not in this wave: no experiment but the ones open here has accepted results. */
  externalAccepted = async () => [];
  async settings(experiment?: string | null): Promise<Settings> {
    try {
      const e = experiment === undefined ? this.current : experiment ?? undefined;
      const r = await get(`/settings${qs({ experiment: e })}`);
      return { sections: (r.sections ?? []).map((s: any) => ({ section: s.section, rows: (s.rows ?? []).map((x: any) => ({ ...x, value: settingText(x.value), source: SOURCE[x.source] ?? x.source, overrides: x.overrides ?? "" })) })) };
    } catch (err) {
      if ((err as ApiError).status === 404) return { sections: [] };
      throw err;
    }
  }
  async registry(): Promise<Registry> {
    try { return await get<Registry>("/lab/registry"); }
    catch (err) {
      if ((err as ApiError).status !== 404) throw err;
      const e = this.current;
      return e ? (await this.inputs(e)).registry : { constructs: [], buffers: [], additives: [], probes: [], people: [] };
    }
  }
}

/** A setting's value as its field shows it and saves it back (TOML: lists as [..], booleans as true/false). */
function settingText(v: unknown): string {
  if (v === null || v === undefined) return "";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}
/** Settings levels as the API names them, to the words the UI shows. */
const SOURCE: Record<string, string> = { user: "you", you: "you", experiment: "experiment", lab: "lab", nerd: "built-in", default: "built-in", builtin: "built-in", "built-in": "built-in", preset: "built-in" };

function stagedOf(s: any): Staged {
  return { ...s, site: s.site ?? null, valtype: s.valtype ?? null, from_step: "timecourse" };
}
function taskOf(t: any): Task {
  return { ...t, state: TASK_STATE[t.state] ?? "completed", nerd_state: t.state, subjects: t.subjects ?? [], message: t.message ?? "", result_count: t.result_count ?? t.results?.length ?? 0, scope: t.scope ?? t.label ?? "" };
}
function eventOf(x: any, e: string): HistoryEvent {
  return { ...x, experiment: e, subject_id: x.subject_id ?? "", detail: x.detail ?? {} };
}
