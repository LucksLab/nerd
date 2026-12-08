/**
 * MockApi: a fake nerd server in the browser, serving docs/design/fixtures/*.json
 * (made by scripts/make_design_fixtures.py) through the §4 interface.
 *
 * It holds state (accepts, staged drops, re-fits, runs, the create draft) for
 * the session, and plays the backend's part: progress (S7), residuals and
 * k_deg are precomputed in the fixtures; what changes after a re-fit is faked
 * here, not in the UI.
 */
import type { Api } from "../api";
import type {
  CheckItem, Draft, EntityFields, EntityType, NtRow, RegistryStatus, KnownEntry, AssignableType, StagedFiles, DraftGroup, DraftRow, DryRun, ExecutorCheck, ExecutorSetupStatus, ExternalAccepted, HistoryEvent, Id, ImportOutcome, Inputs,
  KdegContext, Ladder, Me, MutCountPayload, NmrReaction, PatternPreview, Person, Progress, ExperimentHeader, ExperimentSummary,
  Registry, Residuals, Result, ResultQuery, ResultSummary, RunRequest, Sample, SequencingRun, ServerEvent, Settings, SettingRow, SheetColumn,
  SampleStage, StageRequest, Staged, Step, StepProgress, StepSpec, Task, TimecoursePayload, Token, Tree, TreeGroup, TreeNmrReaction,
  TreeReaction, TreeSample, TreeSeries,
} from "../types";
import { SHEET_COLUMNS } from "../types";
import { parseTimes } from "../../format";
import { aggregate, sp } from "./progress";
import { compile, parseName, treatedValue } from "./patterns";

import inputsJ from "$fixtures/inputs.json";
import labJ from "$fixtures/lab.json";
import nmrJ from "$fixtures/nmr.json";
import experimentsJ from "$fixtures/experiments.json";
import resultsJ from "$fixtures/results.json";
import tasksJ from "$fixtures/tasks.json";
import reviewJ from "$fixtures/review.json";
import eventsJ from "$fixtures/events.json";
import draftJ from "$fixtures/draft.json";
import uiJ from "$fixtures/ui.json";

const PROBING = "EKC.07.00.001";
const NMRP = "EKC.07.00.002";
const T0 = Date.parse("2024-11-30T22:40:00Z"); // the fixtures' clock: just after the newest timestamp in them
const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x));
const later = (ms: number) => new Promise((r) => setTimeout(r, ms));
const median = (a: number[]) => { const s = a.filter(Number.isFinite).slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };
const ACTIVE = new Set(["queued", "running", "awaiting"]);

type R = Result & { derived_from?: Id; notes?: Record<Id, string> };

export interface MockOptions { me?: Id; speed?: number; background?: boolean }

/** What GET /entity-fields answers (nerd/sheetbuilder/catalog.py). */
const ENTITY_FIELDS: EntityFields = {
  fields: {
    construct: [
      { name: "disp_name", label: "disp_name", required: true, help: "How samples refer to this construct." },
      { name: "family", label: "family", required: true }, { name: "name", label: "name", required: true },
      { name: "version", label: "version", required: true }, { name: "sequence", label: "sequence", required: true, type: "textarea" },
    ],
    buffer: [
      { name: "disp_name", label: "disp_name", required: true }, { name: "name", label: "name", required: true },
      { name: "pH", label: "pH", required: true, type: "number" }, { name: "composition", label: "composition", required: true },
    ],
    sequencing_run: [
      { name: "run_name", label: "run_name", required: true }, { name: "date", label: "date (YYMMDD)", required: true },
      { name: "sequencer", label: "sequencer", required: true }, { name: "run_manager", label: "run_manager", required: true },
    ],
  },
  lookup: { construct: "disp_name", buffer: "disp_name", sequencing_run: "run_name" },
};

export class MockApi implements Api {
  readonly kind = "mock" as const;
  private meId: Id;
  private speed: number;
  private started = Date.now();
  private people: Person[];
  private registry_: Registry;
  private experiments_: ExperimentSummary[];
  private samples: Sample[];
  private groups: Inputs["reaction_groups"];
  private runs: SequencingRun[];
  private nmr: NmrReaction[];
  private results_: R[];
  private tasks_: Task[];
  private staged_: Staged[] = [];
  private events_: HistoryEvent[];
  private residuals_: Record<Id, Residuals>;
  private kctx: any;
  private draft_: Draft;
  private draftInit: any;
  private listeners = new Map<string, Set<(e: ServerEvent) => void>>();
  private seq = 0;

  constructor(opts: MockOptions = {}) {
    const stored = typeof localStorage !== "undefined" ? localStorage.getItem("nerd.mock.as") : null;
    this.meId = opts.me ?? stored ?? (uiJ as any).me;
    this.speed = opts.speed ?? 1;
    const lab = labJ as any;
    this.people = lab.registry.people.map((p: Person) => (p.id === "ppl_ekc" ? { ...p, name: "Edric Choi" } : p));
    this.registry_ = { ...lab.registry, people: this.people,
      sequencing_runs: [{ id: "seq_260904-vh01990", name: "260904_VH01990", date: "260904", sequencer: "NextSeq", run_manager: "EKC", added_by: "ppl_ekc" }] };
    this.experiments_ = (experimentsJ as any).experiments.map((p: any) => ({ ...p, loaded: !!p.this_fixture }));
    const inp = clone(inputsJ as any);
    this.samples = inp.samples;
    this.groups = inp.reaction_groups;
    this.runs = inp.sequencing_runs;
    this.nmr = clone((nmrJ as any).nmr_reactions);
    this.results_ = [
      ...clone((resultsJ as any).results).map((r: any) => ({ ...r, experiment: PROBING })),
      ...clone((nmrJ as any).results).map((r: any) => ({ ...r, experiment: NMRP })),
    ];
    this.tasks_ = clone((tasksJ as any).tasks);
    this.events_ = clone((eventsJ as any).events);
    this.residuals_ = clone((reviewJ as any).residuals);
    this.kctx = (reviewJ as any).kdeg_context;
    this.draftInit = (draftJ as any).draft;
    this.draft_ = this.freshDraft();
    if (opts.background !== false) this.background();
  }

  // ------------------------------------------------------------ plumbing
  private now() { return new Date(T0 + (Date.now() - this.started)).toISOString(); }
  private id(kind: string) { return `${kind}_mock${Date.now().toString(36)}${(this.seq++).toString(36)}`; }
  private emit(p: string, e: ServerEvent) { this.listeners.get(p)?.forEach((cb) => cb(e)); }
  private wait(ms = 15) { return later(ms * this.speed); }
  private experimentOfStep(step: Step) { return step === "nmr_kinetic_fit" ? NMRP : PROBING; }
  private sample(id: Id) { return this.samples.find((s) => s.id === id)!; }
  private group(id: Id) { return this.groups.find((g) => g.id === id || g.label === id)!; }
  private resultsOf(subject: Id, step?: Step) {
    return this.results_.filter((r) => r.subject.id === subject && (!step || r.step === step)).sort((a, b) => b.created_at.localeCompare(a.created_at));
  }
  private latest(subject: Id, step?: Step) { return this.resultsOf(subject, step)[0] || null; }
  private isAccepted(r: R) { return r.pick === "picked" || (r.step === "mut_count" && r.qc.status === "completed" && r.pick !== "rejected"); }
  private log(experiment: string, kind: HistoryEvent["kind"], subject_kind: string, subject_id: Id, result_id: Id | null, detail: Record<string, unknown>) {
    const ev: HistoryEvent = { id: this.id("evt"), experiment, owner: this.meId, at: this.now(), kind, subject_kind, subject_id, result_id, detail };
    this.events_.push(ev);
    this.emit(experiment, { type: "event", event: ev });
  }
  private summary(r: R): ResultSummary {
    const { payload, derived_from, notes, ...rest } = r;
    const latest = this.latest(r.subject.id, r.step);
    const out: ResultSummary = { ...clone(rest), accepted: this.isAccepted(r), is_latest: latest?.id === r.id, fresh: latest?.id === r.id && !this.isAccepted(r) };
    if (r.step === "mut_count") out.metrics = (payload as MutCountPayload).metrics;
    return out;
  }
  private running(subject: Id) { return this.tasks_.find((t) => ACTIVE.has(t.state) && t.subjects.includes(subject)); }

  /** The jdl mut count on 70_3 finishes a while after you open the app. */
  private background() {
    const t = this.tasks_.find((x) => x.state === "running");
    if (!t) return;
    t.progress = 0.57;
    setTimeout(() => {
      t.state = "awaiting"; t.progress = 0.95;
      this.emit(t.experiment, { type: "task", task: clone(t) });
      setTimeout(() => this.finishTask(t, t.subjects, "ppl_jdl"), 3000 * this.speed);
    }, 25000 * this.speed);
  }

  // ------------------------------------------------------------ who and where
  async me(): Promise<Me> {
    await this.wait();
    const lab = (labJ as any).lab;
    return { person: this.people.find((p) => p.id === this.meId)!, lab, people: this.people, now: this.now(), version: "0.3.9" } as Me;
  }
  async experiments() { await this.wait(); return clone(this.experiments_.map((p) => ({ ...p, running_tasks: this.tasks_.filter((t) => t.experiment === p.id && ACTIVE.has(t.state)).length }))); }
  async experiment(p: string): Promise<ExperimentHeader> {
    await this.wait();
    const x = this.experiments_.find((y) => y.id === p);
    if (!x) throw new Error(`No experiment ${p}`);
    return { ...clone(x), role: x.owner === this.meId ? "owner" : "collaborator" };
  }

  // ------------------------------------------------------------ tree (S7)
  private seriesList(): { id: string; label: string; kind: TreeSeries["kind"]; members: Id[] }[] {
    const time = this.groups.filter((g) => g.varies === "time");
    const ep = this.groups.filter((g) => g.varies !== "time");
    return [
      { id: "4U_wt|pH6.5_A|dms|10-80C", label: "4U_wt · pH6.5_A · DMS", kind: "time", members: time.map((g) => g.id) },
      { id: "4U_wt|pH6.5_A|dms|10-37C", label: "4U_wt · pH6.5_A · DMS · 10–37 °C", kind: "time", members: time.filter((g) => (g.fixed.temperature_c ?? 99) <= 37).map((g) => g.id) },
      ...ep.map((g) => ({ id: "endpoint|" + g.label, label: `4U_wt · pH6.5_A · DMS · endpoint`, kind: "endpoint" as const, members: [g.id] })),
    ];
  }
  private fitProgress(subject: Id, step: Step, label: string): StepProgress {
    const run = this.running(subject);
    if (run) return sp("running", "running");
    const latest = this.latest(subject, step);
    if (!latest) {
      const failed = this.tasks_.find((t) => t.state === "failed" && t.subjects.includes(subject));
      return sp("none", failed ? "not analysed yet (the last run failed)" : "not analysed yet");
    }
    const n = this.staged_.filter((s) => s.group_id === subject).length;
    if (n) return sp("ran", `${n} drop${n > 1 ? "s" : ""} staged; re-fit, then review`);
    const who = this.people.find((p) => p.id === latest.owner)?.netid ?? latest.owner;
    const qcNote = latest.qc.status === "completed_with_warnings" ? ` · QC warning: ${latest.qc.checks.filter((c) => c.level !== "ok").map((c) => c.name).join(", ")}` : "";
    return this.isAccepted(latest) ? sp("accepted", `reviewed and accepted · ${who} v${latest.version}`) : sp("ran", `${who} v${latest.version} · not reviewed yet${qcNote}`);
    void label;
  }
  private droppedInfo(sampleId: Id): TreeSample["dropped"] {
    const st = this.staged_.find((s) => s.sample_id === sampleId && s.kind === "sample" && s.from_step === "mut_count");
    if (st) return { reason: st.reason, staged: true };
    const g = this.groups.find((x) => x.sample_ids.includes(sampleId));
    const r = g && this.latest(g.id, "timecourse");
    const reason = r?.notes?.[sampleId];
    return reason ? { reason, staged: false } : null;
  }
  private sampleProgress(s: Sample): Progress {
    const run = this.running(s.id);
    if (run) return { mut_count: sp("running", "running") };
    const d = this.droppedInfo(s.reaction_of ?? s.id);
    if (d && !s.reaction_of) return { mut_count: sp("excluded", `left out: ${d.reason}`) };
    const r = this.latest(s.id, "mut_count");
    if (!r) return { mut_count: sp("none", "imported, not counted yet") };
    if (this.isAccepted(r)) return { mut_count: sp("accepted", r.qc.status === "completed" && r.pick !== "picked" ? "passed QC, accepted" : "reviewed and kept despite a QC warning") };
    return { mut_count: sp("ran", `counted, not reviewed yet · QC warning: ${r.qc.checks.filter((c) => c.level !== "ok").map((c) => c.name).join(", ")}`) };
  }

  async tree(p: string): Promise<Tree> {
    await this.wait();
    if (p === NMRP) return this.nmrTree();
    if (p !== PROBING) return { experiment: p, kind: "probing", groups: [], series: [], nmr_reactions: [] };
    const series = this.seriesList();
    const seriesProg = new Map(series.map((s) => [s.id, s.kind === "endpoint" ? sp("na", "endpoint group: no fit engine yet") : this.fitProgress(s.id, "tempgrad", s.label)]));
    const runsById = new Map(this.runs.map((r) => [r.id, r]));
    const groups: TreeGroup[] = this.groups.map((g) => {
      const latest = this.latest(g.id, "timecourse");
      const used = new Set(latest?.uses.map((u) => u.id) ?? []);
      const ser = series.find((s) => s.kind === "time" && s.members.includes(g.id)) ?? series.find((s) => s.members.includes(g.id))!;
      const fit = g.varies === "time" ? this.fitProgress(g.id, "timecourse", g.label) : sp("na", "no fit engine for endpoint groups yet");
      const serP = ser.kind === "time" ? seriesProg.get(ser.id)! : sp("na", "not in a series");
      const reactions: TreeReaction[] = g.sample_ids.map((sid) => {
        const s = this.sample(sid);
        const all = [s, ...this.samples.filter((x) => x.reaction_of === sid)];
        const samples: TreeSample[] = all.map((x, i) => ({
          id: x.id, key: String(i + 1), run: runsById.get(x.sequencing_run)!, topup: !!x.reaction_of, r1: x.r1, r2: x.r2,
          latest_result: this.latest(x.id, "mut_count")?.id ?? null, progress: this.sampleProgress(x), dropped: this.droppedInfo(x.reaction_of ?? x.id),
        }));
        const counted = samples.filter((x) => x.latest_result).length;
        let count = samples[0].progress.mut_count!;
        if (count.state !== "running" && count.state !== "excluded" && counted && counted < samples.length) {
          const ok = count.state === "accepted";
          count = { state: "ran", note: `${counted} of ${samples.length} sequencing samples counted`, n_accepted: ok ? 1 : 0, n_ran: ok ? 0 : 1, n_total: samples.length, running: false };
        }
        const leftOut = !!latest && !!this.latest(sid, "mut_count") && !this.resultsOf(sid, "mut_count").some((m) => used.has(m.id));
        const dropped = samples[0].dropped;
        const fitP = g.varies !== "time" ? sp("na", "endpoint group: no fit engine yet")
          : dropped?.staged ? sp("excluded", "dropped; the group needs a re-fit")
          : leftOut && latest ? sp("excluded", `left out of ${this.who(latest.owner)} v${latest.version}`) : fit;
        return {
          id: sid, name: s.name, temperature_c: s.temperature_c, reaction_time_s: s.reaction_time_s, treated: s.treated, replicate: s.replicate,
          group_id: g.id, samples, left_out: leftOut, progress: { mut_count: count, timecourse: fitP, tempgrad: serP },
        };
      });
      const failed = this.tasks_.filter((t) => t.state === "failed" && t.subjects.includes(g.id)).sort((a, b) => b.created_at.localeCompare(a.created_at))[0];
      return {
        id: g.id, label: g.label, varies: g.varies, fixed: { temperature_c: g.fixed.temperature_c, reaction_time_s: g.fixed.reaction_time_s as number | undefined },
        series_id: ser.kind === "time" ? ser.id : null, reactions, latest_result: latest?.id ?? null,
        last_failure: failed ? { task_id: failed.id, owner: failed.owner, message: failed.message, at: failed.created_at } : null,
        progress: { mut_count: aggregate(reactions.map((r) => r.progress.mut_count!)), timecourse: fit, tempgrad: serP },
      };
    });
    return {
      experiment: p, kind: "probing", groups, nmr_reactions: [],
      series: series.map((s) => ({ id: s.id, label: s.label, kind: s.kind, member_ids: s.members, latest_result: this.latest(s.id, "tempgrad")?.id ?? null, progress: { tempgrad: seriesProg.get(s.id)! } })),
    };
  }
  private nmrTree(): Tree {
    const series: TreeSeries[] = (["deg", "add"] as const).map((t) => {
      const id = `nmr|DMS ${t === "deg" ? "degradation" : "adduction"}`;
      return { id, label: `NMR · DMS ${t === "deg" ? "degradation" : "adduction"}`, kind: "nmr", member_ids: this.nmr.filter((x) => x.reaction_type === t).map((x) => x.id), latest_result: this.latest(id, "tempgrad")?.id ?? null, progress: { tempgrad: this.fitProgress(id, "tempgrad", t) } };
    });
    const rx: TreeNmrReaction[] = this.nmr.map((x) => {
      const s = series.find((y) => y.member_ids.includes(x.id))!;
      return { id: x.id, reaction_type: x.reaction_type, temperature_c: x.temperature_c, replicate: x.replicate, substrate: x.substrate, series_id: s.id, latest_result: this.latest(x.id)?.id ?? null, progress: { nmr_kinetic_fit: this.fitProgress(x.id, "nmr_kinetic_fit", ""), tempgrad: s.progress.tempgrad } };
    });
    return { experiment: NMRP, kind: "nmr", groups: [], series, nmr_reactions: rx };
  }
  private who(id: Id) { return this.people.find((p) => p.id === id)?.netid ?? id; }

  async inputs(p: string): Promise<Inputs> {
    await this.wait();
    const inp = inputsJ as any;
    return clone({
      experiment: p, owner: inp.owner, sequencing_runs: this.runs,
      samples: p === PROBING ? this.samples : [], reaction_groups: p === PROBING ? this.groups : [],
      nmr_reactions: p === NMRP ? this.nmr : [], registry: this.registry_,
    });
  }

  // ------------------------------------------------------------ results
  async results(p: string, q: ResultQuery = {}): Promise<ResultSummary[]> {
    await this.wait();
    let rs = this.results_.filter((r) => r.experiment === p && (!q.step || r.step === q.step) && (!q.subject || r.subject.id === q.subject) && (!q.owner || r.owner === q.owner));
    rs = rs.sort((a, b) => b.created_at.localeCompare(a.created_at));
    const out = rs.map((r) => this.summary(r));
    return q.latest ? out.filter((r) => r.is_latest) : out;
  }
  async result(id: string): Promise<Result> {
    await this.wait();
    const r = this.results_.find((x) => x.id === id);
    if (!r) throw new Error(`No result ${id}`);
    const payload = clone(r.payload) as any;
    // The mock's mut counts were run with --per-read-histograms: mutations per read about Poisson(rate × length).
    if (r.step === "mut_count" && !payload.histograms) {
      const m = payload.metrics ?? {}, n = payload.reactivity?.site?.length ?? 80;
      const lam = Math.min(1.2, Math.max(0.05, (m.median_mutation_rate ?? 0.01) * n * 0.1));
      const pois = (l: number) => Array.from({ length: 21 }, (_, k) => { let f = Math.exp(-l); for (let i = 1; i <= k; i++) f *= l / i; return { mutations: k, fraction: +f.toPrecision(6) }; });
      payload.histograms = { modrate: pois(lam), GAmodrate: pois(lam * 0.4) };
    }
    // The mock's group fits: round 1 is each site's own fit; the global round fitted the A and C sites with R² ≥ 0.8.
    if (r.step === "timecourse" && payload.kdeg && !payload.kdeg.sites_used) {
      const sites = (payload.sites ?? []) as { site: number; base: string; r2: number }[];
      payload.rounds = payload.rounds ?? [{ round_id: "round1_free", round: "free", status: "completed", sites: sites.map((s) => ({ ...s, valtype: "modrate" })) }];
      payload.kdeg.sites_used = sites.filter((s) => "AC".includes(s.base) && s.r2 >= 0.8).map((s) => ({ site: s.site, valtype: "modrate" }));
      payload.kdeg.sites_used_from = "fit";
    }
    return { ...this.summary(r), payload };
  }
  async resultLog(id: string): Promise<string> {
    await this.wait();
    const r = this.results_.find((x) => x.id === id)!;
    if (r.step !== "mut_count") return `${r.step} ${r.id}\nsettings: ${JSON.stringify(r.settings)}\nqc: ${r.qc.status}\n`;
    const m = (r.payload as MutCountPayload).metrics;
    const s = this.sample(r.subject.id);
    return [
      `# ${s.name} · ${r.id}`, `$ shapemapper --name ${s.name} --target 4U_wt.fa --amplicon --dms --min-depth 5000 --nproc 8`, "",
      "[read merging]", `Pairs:               ${m.read_pairs.toLocaleString()}`, `Combined pairs:      ${(m.read_pairs - m.not_merged).toLocaleString()} (${m.merged_pct}%)`,
      `Mean length:         ${m.merged_mean_len}`, `Too short:           ${m.too_short}%`, `Uncombined pairs:    ${m.not_merged.toLocaleString()}`, "",
      "[alignment]", `${m.aligned_pct}% overall alignment rate`, `  aligned exactly 1 time: ${m.aligned_once_pct}%`, `  aligned >1 times:       ${m.aligned_multi_pct}%`, `  aligned 0 times:        ${m.not_aligned_pct}%`, "",
      "[counting]", `Reads counted:       ${m.counted_reads.toLocaleString()}`, `Median depth:        ${Math.round(m.median_depth).toLocaleString()}`, `Median mutation rate: ${(m.median_mutation_rate * 100).toFixed(3)}%`, "", "done.",
    ].join("\n");
  }
  private mine(id: string) {
    const r = this.results_.find((x) => x.id === id);
    if (!r) throw new Error(`No result ${id}`);
    if (r.owner !== this.meId) throw new Error(`Only ${this.who(r.owner)} can give a verdict on this result.`);
    return r;
  }
  private subjectKindOf(r: R) { return r.subject.kind; }
  async accept(id: string) {
    await this.wait();
    const r = this.mine(id);
    r.pick = "picked";
    this.log(r.experiment, "accept", this.subjectKindOf(r), r.subject.id, r.id, { step: r.step, version: r.version });
    this.emit(r.experiment, { type: "result", result: this.summary(r) });
    this.emit(r.experiment, { type: "tree" });
    return this.summary(r);
  }
  async unaccept(id: string) {
    await this.wait();
    const r = this.mine(id);
    r.pick = null;
    this.log(r.experiment, "unaccept", this.subjectKindOf(r), r.subject.id, r.id, { step: r.step, version: r.version });
    this.emit(r.experiment, { type: "tree" });
    return this.summary(r);
  }
  async reject(id: string) {
    await this.wait();
    const r = this.mine(id);
    r.pick = "rejected";
    this.emit(r.experiment, { type: "tree" });
    return this.summary(r);
  }

  // ------------------------------------------------------------ review loop
  async residuals(id: string): Promise<Residuals> {
    await this.wait();
    let key = id;
    while (!this.residuals_[key]) {
      const r = this.results_.find((x) => x.id === key);
      if (!r?.derived_from) throw new Error(`No residuals for ${id}`);
      key = r.derived_from;
    }
    return clone(this.residuals_[key]);
  }
  async kdegContext(id: string): Promise<KdegContext> {
    await this.wait();
    const groups = this.groups.filter((g) => g.varies === "time").map((g) => {
      const r = id && this.results_.find((x) => x.id === id)?.subject.id === g.id ? this.results_.find((x) => x.id === id)! : this.latest(g.id, "timecourse");
      return r ? { group_id: g.id, label: g.label, temperature_c: g.fixed.temperature_c!, kdeg_per_s: (r.payload as TimecoursePayload).kdeg!.value_per_s, se: (r.payload as TimecoursePayload).kdeg!.se_per_s, result_id: r.id } : null;
    }).filter(Boolean) as KdegContext["groups"];
    let key = id;
    while (!this.kctx.free_round_kdeg[key]) {
      const r = this.results_.find((x) => x.id === key);
      if (!r?.derived_from) break;
      key = r.derived_from;
    }
    return clone({ groups, nmr: this.kctx.nmr, nmr_fit: this.kctx.nmr_fit, free_round_kdeg: this.kctx.free_round_kdeg[key] ?? [], thresholds: this.kctx.thresholds });
  }
  async staged(p: string, group?: string) {
    await this.wait();
    void p;
    return clone(this.staged_.filter((s) => s.owner === this.meId && (!group || s.group_id === group)));
  }
  async stage(p: string, body: StageRequest) {
    await this.wait();
    const groups = body.group_id ? [body.group_id] : this.groups.filter((g) => g.varies === "time" && g.sample_ids.includes(body.sample_id)).map((g) => g.id);
    const made: Staged[] = [];
    for (const g of groups) {
      const dup = this.staged_.find((s) => s.group_id === g && s.sample_id === body.sample_id && s.kind === body.kind && (s.site ?? null) === (body.site ?? null));
      if (dup) continue;
      const st: Staged = { id: this.id("stg"), owner: this.meId, group_id: g, kind: body.kind, sample_id: body.sample_id, site: body.site ?? null, valtype: body.valtype ?? (body.kind === "point" ? "modrate" : null), reason: body.reason, created_at: this.now(), from_step: body.from_step ?? "timecourse" };
      this.staged_.push(st);
      made.push(st);
    }
    if (!body.group_id || body.from_step === "mut_count") this.log(p, "stage_drop", "sample", body.sample_id, null, { reason: body.reason, groups });
    this.emit(p, { type: "staged" });
    this.emit(p, { type: "tree" });
    return clone(made);
  }
  async unstage(id: string) {
    await this.wait();
    const st = this.staged_.find((s) => s.id === id);
    this.staged_ = this.staged_.filter((s) => s.id !== id);
    if (st?.from_step === "mut_count") {
      // a drop from the Mutation count page was staged in every group: undo all of it
      this.staged_ = this.staged_.filter((s) => !(s.sample_id === st.sample_id && s.from_step === "mut_count"));
      this.log(PROBING, "unstage_drop", "sample", st.sample_id, null, {});
    }
    this.emit(PROBING, { type: "staged" });
    this.emit(PROBING, { type: "tree" });
  }
  async refit(p: string, groupId: string) {
    await this.wait();
    const g = this.group(groupId);
    const st = this.staged_.filter((s) => s.group_id === g.id && s.owner === this.meId);
    const r0 = this.latest(g.id, "timecourse")!;
    const task: Task = { id: this.id("tsk"), experiment: p, step: "timecourse", owner: this.meId, executor: "local", state: "running", scope: g.label, subjects: [g.id], result_count: 0, message: "", created_at: this.now(), progress: 0.4 };
    this.tasks_.push(task);
    this.staged_ = this.staged_.filter((s) => !st.includes(s));
    this.emit(p, { type: "task", task: clone(task) });
    this.emit(p, { type: "staged" });
    this.emit(p, { type: "tree" });
    setTimeout(() => this.finishRefit(task, g, r0, st), 1400 * this.speed);
    return { task_id: task.id };
  }
  private finishRefit(task: Task, g: Inputs["reaction_groups"][number], r0: R, st: Staged[]) {
    const dropS = [...new Set(st.filter((s) => s.kind === "sample").map((s) => s.sample_id))];
    const dropP = st.filter((s) => s.kind === "point");
    const ids = new Set(dropS.flatMap((sid) => this.resultsOf(sid, "mut_count").map((m) => m.id)));
    const v = Math.max(0, ...this.resultsOf(g.id, "timecourse").filter((x) => x.owner === this.meId).map((x) => x.version)) + 1;
    const pay = clone(r0.payload) as TimecoursePayload;
    let moved = 0;
    pay.sites = pay.sites.map((s, i) => {
      const m = (Math.sin((i + 1) * 12.9898 + v * 78.233) * 43758.5453) % 1;
      const hit = Math.abs(m) > 0.92;
      if (hit) moved++;
      const k = s.kobs_per_s * (hit ? 0.62 : 1);
      return { ...s, r2: +Math.min(0.995, (+s.r2 || 0.9) + 0.02 + (dropS.length ? 0.025 : 0)).toFixed(3), kobs_per_s: k, log_kobs: Math.log(k) };
    });
    const names = (sids: Id[]) => sids.map((sid) => this.sample(sid).name.slice(0, 3)).join(", ");
    const desc = [dropS.length ? `${dropS.length} time point${dropS.length > 1 ? "s" : ""} (${names(dropS)})` : "", dropP.length ? `${dropP.length} single point${dropP.length > 1 ? "s" : ""}` : ""].filter(Boolean).join(" and ");
    const notes = { ...(r0.notes ?? {}) };
    st.filter((s) => s.kind === "sample" && s.from_step === "mut_count").forEach((s) => (notes[s.sample_id] = s.reason));
    const settings = { ...r0.settings, exclude: [...new Set([...((r0.settings.exclude as Id[]) ?? []), ...dropS])], outliers: [...((r0.settings.outliers as string[]) ?? []), ...dropP.map((s) => `${g.label}:${this.sample(s.sample_id).name.slice(0, 3)}:${s.site}:${s.valtype}`)], notes };
    const nr: R = {
      ...clone(r0), id: this.id("res"), owner: this.meId, version: v, task: task.id, created_at: this.now(), pick: null, uses: r0.uses.filter((u) => !ids.has(u.id)),
      settings, qc: { status: "completed", checks: r0.qc.checks.map((c) => ({ ...c, level: "ok" as const })) }, payload: pay, derived_from: r0.id, notes,
      changes: { from_result: r0.id, dropped: desc, dropped_samples: dropS, dropped_points: dropP.length, median_r2_before: +median((r0.payload as TimecoursePayload).sites.map((s) => +s.r2)).toFixed(2), median_r2_after: +median(pay.sites.map((s) => +s.r2)).toFixed(2), n_sites_moved: moved },
    };
    const res = clone(this.residuals_[this.residualKey(r0.id)]);
    res.result_id = nr.id;
    res.left_out = [...new Set([...res.left_out, ...dropS])];
    res.samples.forEach((sid, i) => { if (dropS.includes(sid)) res.cells[i] = res.cells[i].map(() => null); });
    res.excluded_points = [...res.excluded_points, ...dropP.map((s) => `${s.site}|${s.sample_id}`)];
    res.suggested = res.suggested.filter((x) => !dropS.includes(x.sample_id) && !dropP.some((d) => d.sample_id === x.sample_id && d.site === x.site));
    this.residuals_[nr.id] = res;
    this.results_.push(nr);
    task.state = "completed"; task.result_count = 1; task.results = [nr.id]; task.progress = 1;
    this.log(task.experiment, "refit", "reaction_group", g.id, nr.id, { dropped: desc, version: v });
    this.emit(task.experiment, { type: "task", task: clone(task) });
    this.emit(task.experiment, { type: "result", result: this.summary(nr) });
    this.emit(task.experiment, { type: "tree" });
  }
  private residualKey(id: Id) {
    let key = id;
    while (!this.residuals_[key]) key = this.results_.find((x) => x.id === key)!.derived_from!;
    return key;
  }

  // ------------------------------------------------------------ running steps
  async spec(step: Step): Promise<StepSpec> { await this.wait(); return clone((uiJ as any).specs[step]); }
  private command(body: RunRequest): string[] {
    const flag = { mut_count: "--samples", timecourse: "--groups", tempgrad: "--series", nmr_kinetic_fit: "--reactions" }[body.step];
    const set = Object.entries(body.set);
    const label = (id: Id) => this.samples.find((s) => s.id === id)?.name.slice(0, 3) ?? this.groups.find((g) => g.id === id)?.label ?? id;
    return [`nerd run ${body.step} ${flag} ${body.subjects.map(label).join(",")}${body.exclude.length ? " --exclude " + body.exclude.map(label).join(",") : ""}${set.length ? " --set " + set.map(([k, v]) => `${k}=${v}`).join(",") : ""} --on ${body.executor}`];
  }
  async dryRun(p: string, body: RunRequest): Promise<DryRun> { await this.wait(); void p; return { selection: body.subjects, commands: this.command(body), makes: body.subjects.length }; }
  async run(p: string, body: RunRequest) {
    await this.wait();
    const label = (id: Id) => this.samples.find((s) => s.id === id)?.name.slice(0, 3) ?? this.groups.find((g) => g.id === id)?.label ?? this.nmr.find((x) => x.id === id)?.reaction_type ?? id;
    const t: Task = { id: this.id("tsk"), experiment: p, step: body.step, owner: this.meId, executor: body.executor, state: "queued", scope: body.subjects.slice(0, 4).map(label).join(", ") + (body.subjects.length > 4 ? ` +${body.subjects.length - 4}` : ""), subjects: body.subjects, result_count: 0, message: "", created_at: this.now(), progress: 0.05 };
    this.tasks_.push(t);
    this.log(p, "run", "task", t.id, null, { step: t.step, state: "queued", scope: t.scope });
    this.emit(p, { type: "task", task: clone(t) });
    this.emit(p, { type: "tree" });
    // A mut_count job on Quest says where each sample is (nerd reads each ShapeMapper log as it runs).
    const staged = body.step === "mut_count" && body.executor === "quest";
    const n7 = String((body.set as Record<string, unknown>)["params.output_N7"] ?? "") === "true";
    const stages = (...at: SampleStage[]) => { if (staged) t.stages = body.subjects.map((id, i) => ({ label: this.samples.find((x) => x.id === id)?.name ?? id, subject: id, stage: at[Math.min(i, at.length - 1)], ...(n7 ? { n7: true } : {}) })); };
    stages("queued");
    setTimeout(() => { if (t.cancelled) return; t.state = "running"; t.progress = 0.2; stages("aligning", "waiting"); this.emit(p, { type: "task", task: clone(t) }); this.emit(p, { type: "tree" }); }, 1500 * this.speed);
    setTimeout(() => { if (t.cancelled) return; t.progress = 0.7; stages("counted", n7 ? "counting_n7" : "counting", "aligning", "waiting"); this.emit(p, { type: "task", task: clone(t) }); }, 3800 * this.speed);
    setTimeout(() => { if (!staged || t.cancelled) return; t.state = "awaiting"; stages("fetching"); this.emit(p, { type: "task", task: clone(t) }); }, 5000 * this.speed);
    setTimeout(() => { if (!t.cancelled) this.finishTask(t, body.subjects, this.meId); }, 6000 * this.speed);
    return { task_id: t.id };
  }
  private finishTask(t: Task, subjects: Id[], owner: Id) {
    const made: Id[] = [];
    for (const sub of subjects) {
      const s = this.samples.find((x) => x.id === sub);
      const prev = this.latest(sub, t.step) ?? (s?.reaction_of ? this.latest(s.reaction_of, t.step) : null);
      if (!prev) continue;
      const v = Math.max(0, ...this.resultsOf(sub, t.step).filter((x) => x.owner === owner).map((x) => x.version)) + 1;
      const nr: R = { ...clone(prev), id: this.id("res"), subject: { ...prev.subject, id: sub }, owner, version: v, task: t.id, created_at: this.now(), pick: null, derived_from: prev.id, changes: undefined };
      if (nr.step === "mut_count") nr.qc = { status: "completed", checks: [] };
      this.results_.push(nr);
      made.push(nr.id);
    }
    t.state = "completed"; t.result_count = made.length; t.results = made; t.progress = 1;
    if (t.stages) t.stages = t.stages.map((x) => ({ ...x, stage: "done" }));
    this.emit(t.experiment, { type: "task", task: clone(t) });
    this.emit(t.experiment, { type: "tree" });
  }
  async tasks(p: string) { await this.wait(); return clone(this.tasks_.filter((t) => t.experiment === p)); }
  async task(id: string) { await this.wait(); return clone(this.tasks_.find((t) => t.id === id)!); }
  async cancelTask(id: string) {
    await this.wait();
    const t = this.tasks_.find((x) => x.id === id)!;
    t.cancelled = true;
    t.state = "failed"; t.nerd_state = "cancelled"; t.message = "Cancelled; what it finished is kept";
    if (t.stages) t.stages = t.stages.map((s) => ({ ...s, stage: s.stage === "counted" || s.stage === "done" ? "done" : "not_run", message: s.stage === "counted" || s.stage === "done" ? undefined : "Sample did not run: the job was cancelled before its turn." }));
    this.emit(t.experiment, { type: "task", task: clone(t) });
    return clone(t);
  }
  async taskLogs(id: string) {
    await this.wait();
    const t = this.tasks_.find((x) => x.id === id)!;
    return `${t.step} on ${t.scope} (${t.executor})\n${t.state === "failed" ? "ERROR " + t.message : t.state === "completed" ? `done: ${t.result_count} results` : (t.stages ?? []).map((s) => `${s.label}: ${s.stage}`).join("\n") || "…"}`;
  }
  subscribe(p: string, cb: (e: ServerEvent) => void) {
    if (!this.listeners.has(p)) this.listeners.set(p, new Set());
    this.listeners.get(p)!.add(cb);
    return () => this.listeners.get(p)?.delete(cb);
  }
  async checkExecutor(name: string): Promise<ExecutorCheck> {
    await later(1100 * this.speed);
    return { ok: true, host: name === "quest" ? "quest-login" : name, user: this.who(this.meId), message: "/projects/b1044 is readable", checked_at: this.now() };
  }

  // ------------------------------------------------------------ history
  async history(p: string, opts: { before?: string; limit?: number } = {}) {
    await this.wait();
    return clone(this.events_.filter((e) => e.experiment === p && (!opts.before || e.at < opts.before)).sort((a, b) => b.at.localeCompare(a.at)).slice(0, opts.limit ?? 500));
  }

  // ------------------------------------------------------------ create (S10)
  private freshDraft(): Draft {
    const d = this.draftInit;
    return {
      experiment: PROBING, revision: d.revision, owner: d.owner, saved_at: d.saved_at, source: clone(d.source), summary: null, rows: [],
      patterns: [...d.patterns], pattern_counts: [], unmatched: [], overwrite_hand_edits: false, fills: clone(d.fills), groups: null, created: false,
      staged: { construct: [], buffer: [], sequencing_run: [] }, resolution: { construct: {}, buffer: {}, sequencing_run: {} },
    };
  }
  private touch(): Draft {
    const d = this.draft_;
    d.revision++; d.saved_at = this.now();
    // what the server's resolution says: staged, unknown (a "bad" cell) or known
    for (const t of ["construct", "buffer", "sequencing_run"] as EntityType[]) {
      const key = ENTITY_FIELDS.lookup[t];
      const staged = new Set(d.staged[t].map((r) => r[key]));
      d.resolution[t] = {};
      for (const r of d.rows) {
        const v = r.cells[t].value;
        if (v) d.resolution[t][v] = staged.has(v) ? "staged" : r.cells[t].source === "bad" ? "missing" : "db";
      }
    }
    return clone(d);
  }
  private emptyRow(): DraftRow { return { cells: Object.fromEntries(SHEET_COLUMNS.map(([k]) => [k, { value: "", source: "" }])) as DraftRow["cells"], pattern: null }; }
  private applyPatterns() {
    const d = this.draft_;
    const comp = d.patterns.map(compile);
    const counts = d.patterns.map(() => 0);
    const unmatched: string[] = [];
    const known = this.draftInit.known_constructs as string[];
    for (const row of d.rows) {
      const name = row.cells.sample.value;
      const hit = parseName(name, comp);
      const set = (k: SheetColumn, v: string, src: DraftRow["cells"][SheetColumn]["source"]) => {
        if (row.cells[k].source === "hand" && !d.overwrite_hand_edits) return;
        row.cells[k] = { value: v, source: src };
      };
      if (!hit) { unmatched.push(name); row.pattern = null; continue; }
      counts[hit.pattern]++;
      row.pattern = hit.pattern;
      const v = hit.values;
      const con = v.construct ?? (v.construct_family && v.construct_name ? `${v.construct_family}_${v.construct_name}` : "");
      if (row.cells.construct.source !== "bulk") set("construct", known.includes(con) ? this.draftInit.construct_display : con, known.includes(con) ? "name" : "bad");
      if (v.temp) set("temperature", v.temp, "name");
      set("replicate", v.replicate ?? "–", "name");
      set("tp", v.tp_num ?? "–", "name");
      if (v.treated) set("treated", treatedValue(v.treated), "name");
    }
    d.pattern_counts = counts;
    d.unmatched = unmatched;
  }
  private applyGroups() {
    const d = this.draft_;
    if (!d.groups) return;
    const ladders = this.draftInit.ladders as Ladder[];
    for (const g of this.draftInit.groups as any[]) {
      const dg = d.groups.find((x) => x.label === g.label)!;
      for (const name of g.sample_names as string[]) {
        const row = d.rows.find((r) => r.cells.sample.value === name);
        if (!row) continue;
        let val = "";
        if (g.varies !== "time") val = "600";
        else if (row.cells.treated.value === "0") val = "0";
        else if (dg.ladder != null) {
          const times = dg.ladder === -1 ? dg.ladder_points ?? [] : ladders[dg.ladder]?.times_s ?? [];
          val = String(times[(+row.cells.tp.value || 1) - 1] ?? "");
        }
        row.cells.reaction_time = val ? { value: val, source: "group" } : { value: "", source: "" };
      }
    }
  }
  async draft(p: string) { await this.wait(); void p; return clone(this.draft_); }
  async putDraft(p: string, d: Draft) {
    await this.wait();
    void p;
    if (d.revision !== this.draft_.revision) throw new Error(`The draft changed elsewhere (revision ${this.draft_.revision}); reload it.`);
    this.draft_ = clone(d);
    if (this.draft_.rows.length) this.applyPatterns();
    return this.touch();
  }
  async draftList(p: string, body: { source?: "local" | "quest"; dir?: string }) {
    await this.wait(80);
    void p;
    if (body.source) this.draft_.source.kind = body.source;
    if (body.dir) this.draft_.source.dirs[this.draft_.source.kind] = body.dir;
    const listing = this.draftInit.listing as { name: string; r1: string; r2: string }[];
    this.draft_.rows = listing.map((l) => {
      const row = this.emptyRow();
      row.cells.sample = { value: l.name, source: "fastq" };
      row.cells.r1 = { value: l.r1, source: "fastq" };
      row.cells.r2 = { value: l.r2, source: "fastq" };
      return row;
    });
    this.draft_.summary = { files: listing.length * 2, pairs: listing.length, unpaired: 0 };
    this.draft_.pattern_counts = [];
    this.draft_.unmatched = [];
    this.draft_.groups = null;
    return this.touch();
  }
  async previewPatterns(p: string, patterns: string[]): Promise<PatternPreview> {
    await this.wait();
    void p;
    const comp = patterns.map(compile);
    const counts = patterns.map(() => 0);
    const rows = this.draft_.rows.map((r) => {
      const hit = parseName(r.cells.sample.value, comp);
      if (hit) counts[hit.pattern]++;
      return { name: r.cells.sample.value, pattern: hit?.pattern ?? null, values: hit?.values ?? {} };
    });
    return { pattern_counts: counts, unmatched: rows.filter((r) => r.pattern === null).map((r) => r.name), rows };
  }
  async suggestPattern(p: string, name: string) {
    await this.wait();
    void p;
    const lib = this.draftInit.pattern_library as { pattern: string; note: string }[];
    return lib.find((x) => !this.draft_.patterns.includes(x.pattern) && compile(x.pattern).re.test(name)) ?? null;
  }
  async tokens(): Promise<Token[]> { await this.wait(); return clone(this.draftInit.tokens); }
  async fill(p: string, body: { column: SheetColumn; value: string; rows?: number[] }) {
    await this.wait();
    void p;
    this.draft_.rows.forEach((r, i) => {
      if (body.rows && !body.rows.includes(i)) return;
      if (r.cells[body.column].source === "hand" && !this.draft_.overwrite_hand_edits && !body.rows) return;
      const unknownBuffer = body.column === "buffer" && body.value && !this.knownList("buffer").some((b) => !b.copy && b.ref === body.value);
      r.cells[body.column] = { value: body.value, source: unknownBuffer ? "bad" : "bulk" };
    });
    return this.touch();
  }
  async entityFields(): Promise<EntityFields> {
    await this.wait();
    return clone(ENTITY_FIELDS);
  }
  async stageEntity(p: string, type: EntityType, record: Record<string, string>, ntRows?: NtRow[]) {
    await this.wait();
    void p;
    const key = ENTITY_FIELDS.lookup[type];
    const name = record[key] ?? "";
    for (const f of ENTITY_FIELDS.fields[type]) if (f.required && !String(record[f.name] ?? "").trim()) throw new Error(`The new ${type.replace("_", " ")} needs ${f.name}.`);
    const d = this.draft_;
    d.staged[type] = [...d.staged[type].filter((r) => r[key] !== name), { ...record, ...(ntRows ? { nt_rows: ntRows } : {}) }];
    for (const r of d.rows) if (r.cells[type].value === name && r.cells[type].source === "bad") r.cells[type].source = "hand";
    return { draft: this.touch(), registry: "added_to_lab" as RegistryStatus };
  }
  async unstageEntity(p: string, type: EntityType, value: string) {
    await this.wait();
    void p;
    const key = ENTITY_FIELDS.lookup[type];
    this.draft_.staged[type] = this.draft_.staged[type].filter((r) => r[key] !== value);
    for (const r of this.draft_.rows) if (r.cells[type].value === value && r.cells[type].source === "hand") r.cells[type].source = "bad";
    return this.touch();
  }
  private knownList(type: AssignableType): KnownEntry[] {
    const other = { kind: "other" as const, experiment: "01.075.probe_more_HIV", path: "~/LucksLab Dropbox/EKC/01.075.probe_more_HIV" };
    if (type === "buffer") {
      const staged = this.draft_.staged.buffer.map((r): KnownEntry => ({
        key: `staged:${String(r.disp_name).toLowerCase()}`, id: null, type, disp_name: r.disp_name, name: r.name, ph: Number(r.pH), composition: r.composition,
        sources: [{ kind: "staged" }], ref: r.disp_name, copy: false,
      }));
      return [
        ...staged,
        { key: "buf_schwalbe-bistris", id: "buf_schwalbe-bistris", type, disp_name: "Schwalbe BisTris", name: "Schwalbe_bistris", ph: 6.5, composition: "50 mM bis-tris, 10 mM MgCl2", sources: [{ kind: "experiment" }, { kind: "lab" }], ref: "Schwalbe BisTris", copy: false },
        { key: "buf_ph6.5_a", id: "buf_ph6.5_a", type, disp_name: "pH6.5_A", name: "pH6.5_A", ph: 6.5, composition: "50 mM bis-tris, 10 mM MgCl2", sources: [{ kind: "experiment" }, { kind: "lab" }], ref: "pH6.5_A", copy: false },
        { key: "buf_hepes_7.5", id: "buf_hepes_7.5", type, disp_name: "HEPES_7.5", name: "HEPES_7.5", ph: 7.5, composition: "50 mM HEPES, 100 mM NaCl", sources: [{ kind: "lab" }], ref: "HEPES_7.5", copy: false },
        { key: "buf_hiv_ph6.4", id: "buf_hiv_ph6.4", type, disp_name: "HIV_pH6.4", name: "HIV_pH6.4", ph: 6.4, composition: "150 mM bis-tris, 25 mM NaCl", sources: [other], ref: "HIV_pH6.4", copy: true },
      ];
    }
    const nt = (seq: string) => ({ sites: null, regions: null, length: seq.length, sequence: seq });
    const staged = this.draft_.staged.construct.map((r): KnownEntry => ({
      key: `staged:${String(r.disp_name).toLowerCase()}`, id: null, type, disp_name: r.disp_name, name: r.name, family: r.family, version: r.version,
      ...nt(String(r.sequence ?? "")), sources: [{ kind: "staged" }], ref: r.disp_name, copy: false,
    }));
    return [
      ...staged,
      { key: "con_4u0wt", id: "con_4u0wt", type, disp_name: this.draftInit.construct_display, name: "4U_wt", family: "4U", version: "1",
        ...nt("ggaaAGCUUCGAUCGAAGCUUcgcuu"), sources: [{ kind: "experiment" }, { kind: "lab" }], ref: this.draftInit.construct_display, copy: false },
      { key: "con_4ua8c", id: "con_4ua8c", type, disp_name: "4U_A8C", name: "4U_A8C", family: "4U", version: "1",
        ...nt("ggaaAGCUUCGCUCGAAGCUUcgcuu"), sources: [{ kind: "lab" }], ref: "4U_A8C", copy: false },
      { key: "con_hivwt", id: "con_hivwt", type, disp_name: "HIV_wt", name: "HIV_wt", family: "HIV-1_TAR", version: "2",
        ...nt("ggcacctcataacataacTAACCAGATCTGAGCCTGGGAGCTCTCTGGAATCCactaacctcactcacaatc"), sites: "-18..-1,1..69", regions: null,
        sources: [other], ref: "HIV_wt", copy: true },
    ];
  }
  async knownEntries(p: string, type: AssignableType) {
    await this.wait();
    void p;
    return clone(this.knownList(type));
  }
  async assignEntity(p: string, type: AssignableType, value: string, key: string) {
    await this.wait();
    void p;
    const target = this.knownList(type).find((c) => c.key === key);
    if (!target) throw new Error(`No ${type} ${key}.`);
    const d = this.draft_;
    const rows = d.rows.filter((r) => r.cells[type].value.toLowerCase() === value.toLowerCase());
    if (!rows.length) throw new Error(`No sample names ${type} "${value}".`);
    if (target.copy) {
      const record: Record<string, string> = type === "construct"
        ? { disp_name: target.disp_name ?? "", family: target.family ?? "", name: target.name ?? "", version: target.version ?? "", sequence: target.sequence ?? "" }
        : { disp_name: target.disp_name ?? "", name: target.name ?? "", pH: String(target.ph ?? ""), composition: target.composition ?? "" };
      d.staged[type] = [...d.staged[type].filter((r) => r.disp_name !== record.disp_name), record];
    }
    for (const r of rows) r.cells[type] = { value: target.ref, source: "hand" };
    return { draft: this.touch(), ref: target.ref, rows: rows.length, staged: target.copy };
  }
  async stageFiles(p: string, paths: string[]) {
    await this.wait();
    void p;
    if (!paths.length) throw new Error("Name an entry file or a folder of them.");
    const d = this.draft_;
    const folder = paths[0].replace(/\/$/, "");
    const construct = { disp_name: "DEL14", family: "HIV-1_TAR", name: "DEL14", version: "1", sequence: "ggcacctcataacataacTAACCAGATCTGAGCCTGGGAGCTCTCTGGAATCCactaacctcactcacaatc" };
    const buffer = { disp_name: "HIV_pH6.4", name: "HIV_pH6.4", pH: "6.4", composition: "150 mM bis-tris, 25 mM NaCl" };
    d.staged.construct = [...d.staged.construct.filter((r) => r.disp_name !== construct.disp_name), construct];
    d.staged.buffer = [...d.staged.buffer.filter((r) => r.disp_name !== buffer.disp_name), buffer];
    const run = { run_name: "260904_VH01990", date: "260904", sequencer: "NextSeq", run_manager: "EKC" };
    d.staged.sequencing_run = [...d.staged.sequencing_run.filter((r) => r.run_name !== run.run_name), run];
    const result: StagedFiles = {
      staged: [
        { file: `${folder}/DEL14.construct`, type: "construct", value: "DEL14", registry: "added_to_lab" },
        { file: `${folder}/HIV_pH6.4.buffer`, type: "buffer", value: "HIV_pH6.4", registry: "added_to_lab" },
        { file: `${folder}/260904_VH01990.seqrun`, type: "sequencing_run", value: "260904_VH01990", registry: "copied" },
      ],
      errors: [{ file: `${folder}/U4.construct`, error: "construct U4: nt_info base 31 is G but the sequence has U there.", hint: null }],
    };
    return { draft: this.touch(), result };
  }
  async ntRows(p: string, sequence: string, copyFrom?: string) {
    await this.wait();
    void p;
    const seq = sequence.replace(/\s+/g, "");
    if (!seq) throw new Error("Enter the construct's sequence first.");
    const first = seq.search(/[A-Z]/), last = seq.length - 1 - [...seq].reverse().join("").search(/[A-Z]/);
    return {
      source: copyFrom ? "staged" : "case",
      nt_rows: [...seq].map((b, i) => ({ site: i + 1, base: b.toUpperCase().replace("T", "U"), base_region: first < 0 ? "1" : i < first ? "0" : i > last ? "2" : "1" })),
    };
  }
  async findGroups(p: string) {
    await this.wait(60);
    void p;
    this.draft_.groups = (this.draftInit.groups as any[]).map((g): DraftGroup => ({
      label: g.label, varies: g.varies, n_samples: g.sample_names.length, n_time_points: g.n_time_points, ladder: null, suggested_ladder: g.suggested_ladder,
      conditions: g.varies === "time" ? `${g.temperature_c} °C · ${this.draftInit.construct_display} · pH6.5_A · rep a` : "endpoint · varies temperature · 10 min",
    }));
    this.applyGroups();
    return this.touch();
  }
  async setLadder(p: string, label: string, ladder: number | null) {
    await this.wait();
    void p;
    const g = this.draft_.groups?.find((x) => x.label === label);
    if (g) { g.ladder = ladder; g.ladder_points = null; }
    if (label === "*") this.draft_.groups?.forEach((x) => { if (x.varies === "time" && x.ladder == null) x.ladder = ladder ?? x.suggested_ladder; });
    this.applyGroups();
    return this.touch();
  }
  async setLadderTimes(p: string, label: string, text: string, name?: string) {
    await this.wait();
    void p; void name;
    const times = parseTimes(text);
    if (!times.length) throw new Error("No times in that text. Write them like 30s, 5min, 1h, or seconds.");
    const g = this.draft_.groups?.find((x) => x.label === label);
    if (!g) throw new Error(`The draft has no reaction group ${label}.`);
    const saved = (this.draftInit.ladders as Ladder[]).findIndex((l) => l.times_s.join() === times.join());
    g.ladder = saved >= 0 ? saved : -1;
    g.ladder_points = times;
    this.applyGroups();
    return this.touch();
  }
  async ladders(): Promise<Ladder[]> { await this.wait(); return clone(this.draftInit.ladders); }
  async saveLadder(name: string, text: string): Promise<Ladder[]> {
    await this.wait();
    const times = parseTimes(text);
    if (!name.trim()) throw new Error("Name the ladder.");
    if (!times.length) throw new Error("No times in that text. Write them like 30s, 5min, 1h, or seconds.");
    const ladders = (this.draftInit.ladders as Ladder[]).filter((l) => l.name !== name.trim());
    this.draftInit = { ...this.draftInit, ladders: [...ladders, { name: name.trim(), times_s: times }] };
    return clone(this.draftInit.ladders);
  }
  async checkDraft(p: string): Promise<CheckItem[]> {
    await this.wait();
    void p;
    const d = this.draft_;
    const out: CheckItem[] = [];
    const src = d.source.kind === "quest" ? " on Quest" : "";
    out.push(d.summary ? { step: "source", ok: true, message: `${d.summary.pairs} FASTQ pairs found${src}` } : { step: "source", ok: false, message: "No FASTQ folder listed yet" });
    if (!d.pattern_counts.length) out.push({ step: "names", ok: false, message: "Names not read yet" });
    else out.push(d.unmatched.length ? { step: "names", ok: false, message: `${d.unmatched.length} names don't match the pattern` } : { step: "names", ok: true, message: "Every name read" });
    const bad = d.rows.some((r) => r.cells.construct.source === "bad");
    const empty = d.fills.filter((f) => d.rows.some((r) => !r.cells[f.column].value)).length;
    const det = [bad ? `Construct "EKC_WT" isn't in the experiment` : "", !d.pattern_counts.length ? "" : empty ? `${empty} column${empty > 1 ? "s" : ""} still empty` : ""].filter(Boolean);
    out.push(det.length || !d.pattern_counts.length ? { step: "details", ok: false, message: det.join(" · ") || "Names not read yet" } : { step: "details", ok: true, message: "Every column filled, every value known" });
    if (!d.groups) out.push({ step: "groups", ok: false, message: "Reaction groups not found yet" });
    else {
      const need = d.groups.filter((g) => g.varies === "time" && g.ladder == null).length;
      out.push(need ? { step: "groups", ok: false, message: `${need} groups need reaction times` } : { step: "groups", ok: true, message: `${d.groups.length} reaction groups, every time point has a time` });
    }
    return out;
  }
  async importDraft(p: string): Promise<ImportOutcome> {
    const checks = await this.checkDraft(p);
    const bad = checks.filter((c) => !c.ok);
    if (bad.length) return { ok: false, errors: bad.map((c) => c.message) };
    this.draft_.created = true;
    const counts = { samples: this.draft_.rows.length, reaction_groups: this.draft_.groups?.length ?? 0 };
    this.log(p, "create", "experiment", p, null, counts);
    const added_to_lab = [...this.draft_.staged.construct.map((r) => ({ kind: "construct", id: "", name: String(r.name) })),
      ...this.draft_.staged.buffer.map((r) => ({ kind: "buffer", id: "", name: String(r.name) }))];
    this.touch();
    return { ok: true, counts, added_to_lab };
  }
  async writeConfig(p: string, csv: boolean) {
    await this.wait();
    void p;
    return { paths: csv ? ["inputs/samples.csv", "inputs/reaction_groups.csv", "inputs/sequencing_runs.csv"] : ["configs/create_meta.yaml", "configs/samples.csv"] };
  }

  // ------------------------------------------------------------ interpret, settings, lab
  async accepted(p: string, step?: Step) {
    await this.wait();
    const fits = this.results_.filter((r) => r.experiment === p && r.step !== "mut_count" && r.pick === "picked" && (!step || r.step === step));
    const used = new Set(fits.flatMap((r) => r.uses.map((u) => u.id)));
    const counts = step && step !== "mut_count" ? [] : this.results_.filter((r) => r.experiment === p && r.step === "mut_count" && used.has(r.id));
    return [...fits, ...counts].map((r) => this.summary(r));
  }
  async externalAccepted(): Promise<ExternalAccepted[]> { await this.wait(); return clone((uiJ as any).external_accepted); }
  // folders: the mock has no file system, so every folder it hands out is new and empty
  async newExperiment(body: { path: string; name?: string }): Promise<ExperimentSummary> {
    await this.wait();
    const path = body.path.replace(/\/+$/, "");
    const name = body.name || path.split("/").pop() || "experiment";
    const x: ExperimentSummary = {
      id: this.id("exp"), name, title: "", kind: "probing", owner: this.meId, path, last_activity: this.now(),
      counts: { results: 0 }, running_tasks: 0, picked_not_saved: 0, loaded: false,
    };
    this.experiments_.unshift(x);
    return clone(x);
  }
  async chooseFolder() { await this.wait(); return { path: "~/LucksLab Dropbox/EKC/new-experiment", exists: true, empty: true, experiment: false }; }
  async findFolder(name: string) { await this.wait(); return [{ path: `~/LucksLab Dropbox/EKC/${name}`, exists: true, empty: true, experiment: false }]; }
  async chooseFile() { await this.wait(); return "~/LucksLab Dropbox/EKC/samples.csv"; }
  async openFolder(path: string): Promise<ExperimentSummary> {
    await this.wait();
    const x = this.experiments_.find((y) => y.path === path);
    if (x) return clone(x);
    return this.newExperiment({ path });
  }
  async importSheet(_p: string, _path: string) { await this.wait(); return { ok: true, status: "completed", task_id: null, counts: { samples: 0 }, errors: [], warnings: [] }; }
  async saveSetting(section: string, key: string, value: string, _c?: boolean, experiment?: string | null) {
    await this.wait();
    const row = this.settings_.sections.find((x) => x.section === section)?.rows.find((r) => r.key === key);
    if (!row) throw new Error(`The Settings page has no ${section} ${key}.`);
    // an empty value removes it here: the default comes back
    const def = this.settingDefaults.get(`${section}|${key}`) ?? "";
    row.value = value === "" ? def : value; row.source = value === "" ? "built-in" : section.startsWith("executor ") && ["host", "remote_base_dir", "container_cache_dir"].includes(key) ? "you" : experiment === null ? "lab" : "experiment";
  }
  async saveIdentity(_n: string, _id: string) { await this.wait(); }
  async joinLab(_p: string) { await this.wait(); }
  async executorSetupStatus(name: string): Promise<ExecutorSetupStatus> { await this.wait(); return { name, defined: true, lab: null, account: "b1044", partition: "buyin", container_sif: "/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif", suggested_container_sif: "/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif", host: "quest" }; }
  async saveExecutorLogin(_n: string, _h: string, _id?: string, _lab?: { account?: string; partition?: string; containerSif?: string; confirmLab?: boolean }) { await this.wait(); }
  async sshAliases() { await this.wait(); return this.mockHosts.slice(); }
  /** the mock's ~/.ssh/config: empty until "Add to ~/.ssh/config" (?ssh=none starts without a Quest host) */
  private mockHosts = typeof location !== "undefined" && location.hash.includes("ssh=none") ? [] as string[] : ["quest"];
  async labFolder() { await this.wait(); return "~/LucksLab Dropbox/LucksLab/DataDrop/nerd_main"; }
  async questSsh(netid: string) {
    await this.wait();
    const alias = "quest";
    return { config: "~/.ssh/config", login: "login.quest.northwestern.edu", reaching: this.mockHosts.slice(),
      suggested: this.mockHosts.length ? null : { alias, block: `Host ${alias}\n    HostName login.quest.northwestern.edu\n    User ${netid}\n    ServerAliveInterval 60\n    ServerAliveCountMax 3\n    ControlMaster auto\n    ControlPath ~/.ssh/nerd-%C\n    ControlPersist 15m\n` } };
  }
  async addQuestSsh(_netid: string, alias = "quest") { await this.wait(); this.mockHosts.push(alias); return { alias, message: `Added Host ${alias} to ~/.ssh/config. Log in once with \`ssh ${alias}\` (password and Duo).` }; }
  async makeExecutorFolders(_name: string) { await this.wait(); return { ok: true, message: "Created (or found) /scratch/ekc/nerd-runs, /scratch/ekc/nerd-container-cache on quest." }; }
  async setupChecks(_executor = "quest") {
    await this.wait();
    return { executor: "quest", summary: ["You: Edric Choi (ekc)", "Lab: LucksLab", "Jobs: nerd connected to quest; Slurm answers (sbatch, squeue)", "Folders: /scratch/ekc/nerd-runs is writable", "Containers: the ShapeMapper image is readable"],
      checks: [{ section: "executors", name: "ssh", status: "ok", message: "nerd connected to quest." }] };
  }
  async addRegistryEntry(kind: string, fields: Record<string, unknown>) {
    await this.wait();
    if (kind === "seqrun") {
      const run = { id: `seq_${String(fields.run_name).toLowerCase().replace(/[^0-9a-z.]+/g, "-")}`, name: String(fields.run_name), date: String(fields.date), sequencer: String(fields.sequencer), run_manager: String(fields.run_manager), added_by: "ppl_ekc" };
      this.registry_.sequencing_runs = [...(this.registry_.sequencing_runs ?? []).filter((r) => r.id !== run.id), run];
      return { status: "added", id: run.id };
    }
    return { status: "added", id: `${kind}_${String(fields.name ?? "new")}` };
  }
  /** the Settings page's sections as the server gives them: each step's defaults, then each executor */
  private settings_: Settings = {
    sections: [
      { section: "mut_count defaults", rows: [
        ["plugin", "shapemapper", "built-in"], ["tool.version", "", "built-in"], ["tool.execution", "", "built-in"], ["tool.container.image", "", "built-in"], ["tool.container.sif", "", "built-in"],
        ["params.amplicon", "true", "built-in"], ["params.dms_mode", "true", "lab"], ["params.output_N7", "false", "built-in"], ["params.output_parsed_mutations", "false", "built-in"],
        ["params.per_read_histograms", "false", "built-in"], ["params.unpaired_mode", "", "built-in"], ["params.n_proc", "8", "experiment"],
      ].map(([key, value, source]) => ({ key, value, source: source as SettingRow["source"], overrides: source === "experiment" ? "built-in: none" : "" })) },
      { section: "timecourse defaults", rows: [
        ["engine", "python_baseline"], ["rounds", ""], ["valtype", "modrate"], ["min_points", "3"], ["kdeg_seed", ""], ["engine_options.initial_kdeg", ""], ["engine_options.initialize_kdeg_arrhenius", ""],
        ["engine_options.constrained_kdeg", ""], ["engine_options.global_selection", ""], ["engine_options.global_filters.bases", ""], ["engine_options.global_filters.r2_threshold", ""],
        ["engine_options.global_profiled_bounds_pad", "3.0"],
      ].map(([key, value]) => ({ key, value, source: "built-in" as const, overrides: "" })) },
      { section: "tempgrad defaults", rows: ["data_source", "mode", "engine", "model", "view"].map((key) => ({ key, value: "", source: "built-in" as const, overrides: "" })) },
      { section: "nmr_kinetic_fit defaults", rows: ["fit_type", "plugin", "species", "substrates", "model"].map((key) => ({ key, value: "", source: "built-in" as const, overrides: "" })) },
      { section: "executor quest", rows: [
        ["type", "ssh_slurm", "built-in"], ["preset", "quest", "lab"], ["host", "quest", "you"], ["remote_base_dir", "/scratch/ekc/nerd-runs", "built-in"],
        ["container_cache_dir", "/scratch/ekc/nerd-container-cache", "built-in"], ["container_runtime", "singularity", "built-in"],
        ["container_sif", "/projects/b1044/Software/nerd-containers/shapemapper2/shapemapper2-v2.3-release.sif", "lab"], ["preamble", '["module load singularityce/4.3.1-gcc-8.5.0"]', "built-in"],
        ["account", "b1044", "lab"], ["partition", "buyin", "lab"], ["resources.cpus", "8", "lab"], ["resources.memory", "32G", "lab"], ["resources.time", "04:00:00", "lab"],
      ].map(([key, value, source]) => ({ key, value, source: source as SettingRow["source"], overrides: "" })) },
    ],
  };
  private settingDefaults = new Map(this.settings_.sections.flatMap((s) => s.rows.filter((r) => r.source === "built-in").map((r) => [`${s.section}|${r.key}`, r.value] as const)));
  async settings(_experiment?: string | null): Promise<Settings> { await this.wait(); return clone(this.settings_); }
  async registry(): Promise<Registry> { await this.wait(); return clone(this.registry_); }
}
