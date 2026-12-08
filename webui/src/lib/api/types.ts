/**
 * The API contract: docs/design/ui-handoff-v7.md §4, as TypeScript.
 *
 * Hand-written for now; once the backend publishes /api/openapi.json these
 * come from `openapi-typescript`. Units follow the store: seconds, M, °C,
 * 1/s, kcal/mol. The UI formats them for display.
 */

export type Id = string;
export type Step = "mut_count" | "timecourse" | "tempgrad" | "nmr_kinetic_fit";
export type QcStatus = "completed" | "completed_with_warnings" | "partial_success" | "failed" | "failed_qc";
/** "both": probing groups and NMR reactions in one experiment */
export type ExperimentKind = "probing" | "nmr" | "both";

// ---------------------------------------------------------------- who and where

export interface Person { id: Id; netid: string; name: string }
export interface Me {
  person: Person;
  lab: { name: string; path: string } | null;
  /** everyone in the lab registry, for names and initials */
  people: Person[];
  /** the server's clock, so "3 min ago" agrees with it */
  now: string;
  /** true until `nerd setup` has set a NetID */
  setup_needed?: boolean;
  lab_warning?: string | null;
  /** the nerd version serving the web app */
  version?: string | null;
}

export interface ExperimentSummary {
  id: string;
  name: string;
  title: string;
  kind: ExperimentKind;
  owner: Id;
  path: string;
  last_activity: string;
  counts: { samples?: number; reaction_groups?: number; nmr_reactions?: number; results: number };
  running_tasks: number;
  picked_not_saved: number;
  /** false when the folder isn't readable here (or, in the mock, has no data) */
  loaded: boolean;
  /** why it isn't loaded */
  problem?: string | null;
}
/** A folder on this computer, as the server sees it (POST /folders/choose and /folders/find). */
export interface Folder { path: string; exists: boolean; empty: boolean; experiment: boolean }
/** POST /experiments/{e}/import-sheet: as the draft's import answers, without the draft. */
export interface SheetImported { ok: boolean; status: string; task_id: string | null; counts: Record<string, number>; errors: { line: string; hint?: string | null }[]; warnings: { line: string }[] }
export type RegistryKind = "construct" | "buffer" | "additive" | "probe";
export interface NewExperiment { path: string; name?: string; existing?: boolean }
export interface ExperimentHeader extends ExperimentSummary { role: "owner" | "collaborator" }

// ---------------------------------------------------------------- tree and progress (S7)

/** none: imported, not analysed · ran: not reviewed · accepted · running · excluded: left out on purpose · na: doesn't apply */
export type ProgressState = "none" | "ran" | "accepted" | "running" | "excluded" | "na";
export interface StepProgress {
  state: ProgressState;
  n_accepted: number;
  n_ran: number;
  n_total: number;
  running: boolean;
  /** the hover text, in words */
  note: string;
}
export type Progress = Partial<Record<Step, StepProgress>>;

export interface SequencingRun { id: Id; name: string; date: string; sequencer: string; run_manager?: string; added_by?: Id | null }

/** One FASTQ pair of a reaction. A reaction sequenced twice has two. */
export interface TreeSample {
  id: Id;
  /** 1-based position among the reaction's sequencing samples, as a string ("1", "2") */
  key: string;
  run: SequencingRun;
  topup: boolean;
  r1: string;
  r2: string;
  latest_result: Id | null;
  /** dropped from fits on the Mutation count page: staged, or already in the group's latest fit */
  dropped: { reason: string; staged: boolean } | null;
  progress: Progress;
}
/** One tube. Its id is its first sequencing sample's id. */
export interface TreeReaction {
  id: Id;
  name: string;
  temperature_c: number;
  reaction_time_s: number;
  treated: boolean;
  replicate: number;
  group_id: Id;
  samples: TreeSample[];
  /** set when this reaction is left out of its group's latest fit */
  left_out: boolean;
  progress: Progress;
}
export interface TreeGroup {
  id: Id;
  label: string;
  varies: "time" | "temperature";
  fixed: { temperature_c?: number; reaction_time_s?: number };
  series_id: string | null;
  reactions: TreeReaction[];
  latest_result: Id | null;
  /** a newer attempt failed (from tasks) */
  last_failure: { task_id: Id; owner: Id; message: string; at: string } | null;
  progress: Progress;
}
export interface TreeSeries {
  id: string;
  label: string;
  kind: "time" | "endpoint" | "nmr";
  member_ids: Id[];
  latest_result: Id | null;
  progress: Progress;
  /** not fitted yet: conditions that would make a series (HttpApi groups them; the API lists only fitted series) */
  candidate?: boolean;
}
export interface TreeNmrReaction {
  id: Id;
  reaction_type: "deg" | "add";
  temperature_c: number;
  replicate: number;
  substrate: string | null;
  series_id: string;
  latest_result: Id | null;
  progress: Progress;
  /** its data folder's name, e.g. ATP_20C_rep1 */
  label?: string;
}
export interface Tree {
  experiment: string;
  kind: ExperimentKind;
  groups: TreeGroup[];
  series: TreeSeries[];
  nmr_reactions: TreeNmrReaction[];
}

// ---------------------------------------------------------------- inputs

export interface Sample {
  id: Id;
  name: string;
  reaction_group: Id;
  construct: Id;
  buffer: Id;
  additives: string[];
  temperature_c: number;
  probe: Id;
  probe_concentration_m: number;
  reaction_time_s: number;
  treated: boolean;
  replicate: number;
  rt_protocol: string;
  sequencing_run: Id;
  r1: string;
  r2: string;
  done_by: string;
  /** a second sequencing sample of this reaction (the first sample's id) */
  reaction_of?: Id;
}
export interface ReactionGroup {
  id: Id;
  label: string;
  varies: "time" | "temperature";
  fixed: Record<string, unknown> & { temperature_c?: number; reaction_time_s?: number };
  sample_ids: Id[];
}
export interface NmrReaction {
  id: Id;
  reaction_type: "deg" | "add";
  temperature_c: number;
  replicate: number;
  substrate: string | null;
  probe: Id;
  probe_concentration_m: number;
  buffer: Id;
  nmr_machine: string;
}
export interface Construct { id: Id; name: string; disp_name: string; family: string; version: number; sequence: string; length_nt: number; added_by: Id }
export interface Buffer { id: Id; name: string; disp_name: string; pH: number; composition_text: string; added_by: Id }
export interface Additive { id: Id; name: string; kind: string; default_unit: string; added_by: Id }
export interface Probe { id: Id; name: string; disp_name: string; solvent: string }
export interface Registry { constructs: Construct[]; buffers: Buffer[]; additives: Additive[]; probes: Probe[]; people: Person[]; sequencing_runs?: SequencingRun[] }
export interface Inputs {
  experiment: string;
  owner: Id;
  sequencing_runs: SequencingRun[];
  samples: Sample[];
  reaction_groups: ReactionGroup[];
  nmr_reactions: NmrReaction[];
  registry: Registry;
}

// ---------------------------------------------------------------- results

export interface QcCheck { name: string; value: number | string; warn?: number; level: "ok" | "warn" | "fail" }
export interface Qc { status: QcStatus; checks: QcCheck[] }
export interface Use { kind: string; id: Id; role?: string }

/** S6, from the counting tool's log. Names don't depend on the tool. */
export interface MutCountMetrics {
  read_pairs: number;
  merged_pct: number;
  merged_mean_len: number;
  too_short: number;
  not_merged: number;
  aligned_pct: number;
  aligned_once_pct: number;
  aligned_multi_pct: number;
  not_aligned_pct: number;
  counted_reads: number;
  median_depth: number;
  median_mutation_rate: number;
}

/** What a re-fit changed from the version it replaced (§4 refit). */
export interface RefitChanges {
  from_result: Id;
  dropped: string;
  dropped_samples: Id[];
  dropped_points: number;
  median_r2_before: number;
  median_r2_after: number;
  n_sites_moved: number;
}

export interface ResultSummary {
  id: Id;
  experiment: string;
  step: Step;
  subject: { kind: "sample" | "reaction_group" | "series" | "nmr_reaction"; id: Id };
  owner: Id;
  version: number;
  task: Id;
  settings: Record<string, unknown>;
  uses: Use[];
  qc: Qc;
  pick: "picked" | "rejected" | null;
  created_at: string;
  /** S1/S2: picked, or a mut count that passed QC */
  accepted: boolean;
  is_latest: boolean;
  /** a newer version is waiting for a verdict */
  fresh: boolean;
  /** mut_count only, so the list can show depth and rate without the payload */
  metrics?: MutCountMetrics;
  changes?: RefitChanges;
}

export interface Reactivity { site: number[]; base: string; modrate: number[]; depth: number[] }
/** One bin of ShapeMapper's mutations-per-read histogram (--per-read-histograms). */
export interface MutHistBin { mutations: number; fraction: number }
export interface MutCountPayload {
  reactivity: Reactivity; metrics: MutCountMetrics;
  /** mutations per read, by value type (modrate; GAmodrate with --N7), when the run asked for them */
  histograms?: Partial<Record<"modrate" | "GAmodrate", MutHistBin[]>> | null;
}

export interface TimecourseSite {
  site: number;
  base: string;
  valtype?: string | null;
  kobs_per_s: number;
  log_kobs: number;
  log_kobs_err: number;
  r2: number;
  round: string;
  /** the fixtures' model: y = baseline + amp·(1 − exp(−kobs·t)) */
  amp?: number;
  baseline?: number;
  /** nerd's model: y = 1 − exp(−kappa·(1 − exp(−kdeg·t))) + fmod0 (see fitAt) */
  kappa?: number | null;
  fmod0?: number | null;
  kdeg_per_s?: number | null;
}
export interface Kdeg {
  value_per_s: number;
  se_per_s: number;
  half_life_s: number;
  ci95: [number, number];
  n_sites: number;
  n_sites_total: number;
  chi2_red: number;
  nmr_per_s: number;
  nmr_ratio: number;
  /** failed checks, worded (D4 thresholds) */
  flags: string[];
  checks?: { name: string; value: number | null; warn: number | null; level: string }[];
  /** the sites the global round fitted; from the fit (0.3.12 on) or worked out from its settings */
  sites_used?: { site: number; valtype: string | null }[];
  sites_used_from?: "fit" | "settings" | null;
}
export interface TimecourseRound { round_id: string; round: string; status: string | null; sites: TimecourseSite[] }
/** kdeg is null when no round estimated it (a free fit with a fixed k_deg) */
export interface TimecoursePayload { temperature_c: number; sites: TimecourseSite[]; best_round: string; kdeg: Kdeg | null; rounds?: TimecourseRound[] }

export interface MeltSite { site: number; base: string; tm_c: number; dh_kcal_per_mol: number; r2: number }
export interface ArrheniusSite { site: number; base: string; activation_energy_kcal_per_mol: number; ln_prefactor: number }
export interface TempgradPayload { series?: Record<string, unknown>; sites: (MeltSite | ArrheniusSite)[] }

/** trace is null when its data file can't be read here; fitted (the model at t_s) is null when the API can't evaluate it */
export interface NmrPayload { k_per_s: number; k_err_per_s: number; species: string | null; trace: { t_s: number[]; fraction: number[]; fitted?: number[] | null; units?: string | null } | null }

export type Payload = MutCountPayload | TimecoursePayload | TempgradPayload | NmrPayload;
export interface Result<P extends Payload = Payload> extends ResultSummary { payload: P }

export interface ResultQuery { step?: Step; subject?: Id; owner?: Id; latest?: boolean }

// ---------------------------------------------------------------- review loop (S3, S4, S5)

export interface Suggestion { sample_id: Id; site: number | null; valtype: string }
export interface Residuals {
  result_id: Id;
  times: number[];
  sites: number[];
  samples: Id[];
  /** observed − fit in SDs; null where the time point is left out */
  cells: (number | null)[][];
  left_out: Id[];
  excluded_points: string[];
  threshold_sd: number;
  /** site null = the whole time point */
  suggested: Suggestion[];
  valtype?: string;
}

export interface KdegContext {
  groups: { group_id: Id; label: string; temperature_c: number; kdeg_per_s: number; se: number; result_id: Id }[];
  nmr: { temperature_c: number; k_per_s: number; se: number }[];
  nmr_fit: { ea_kcal_per_mol: number; ln_a: number; reference: { experiment: string; label: string } } | null;
  free_round_kdeg: number[];
  /** D4 thresholds for the k_deg checks; the UI colours a card only when its check has one */
  thresholds: { ci_rel: number; coverage: number; chi2_red: number; nmr_ratio: [number, number] };
  /** D5: k_deg seeds to choose from, best match first */
  candidates?: unknown[];
}

export interface Staged {
  id: Id;
  owner: Id;
  group_id: Id;
  kind: "sample" | "point";
  sample_id: Id;
  site: number | null;
  valtype: string | null;
  reason: string;
  created_at: string;
  /** where the drop was made: the Mutation count page or the group's residual grid */
  from_step: "mut_count" | "timecourse";
}
export interface StageRequest {
  group_id?: Id;
  kind: "sample" | "point";
  sample_id: Id;
  site?: number | null;
  valtype?: string | null;
  reason: string;
  from_step?: "mut_count" | "timecourse";
}

// ---------------------------------------------------------------- running steps

export interface SpecField { type: string; default: string; description: string; "x-unit": string; "x-source": string }
export interface StepSpec { step: Step; title: string; type: "object"; properties: Record<string, SpecField> }

export interface RunRequest {
  step: Step;
  subjects: Id[];
  /** dotted keys (engine_options.global_filters.bases) to values, as --set KEY=VALUE */
  set: Record<string, unknown>;
  uses: Record<string, Id>;
  exclude: Id[];
  outliers: string[];
  executor: "local" | "quest";
  force: boolean;
  dry_run: boolean;
}
export interface DryRun { selection: Id[]; commands: string[]; makes: number }

export type TaskState = "queued" | "running" | "awaiting" | "completed" | "completed_with_warnings" | "failed";
export interface Task {
  id: Id;
  experiment: string;
  step: Step;
  owner: Id;
  executor: "local" | "quest";
  state: TaskState;
  scope: string;
  subjects: Id[];
  result_count: number;
  message: string;
  created_at: string;
  /** nerd's own state name (pending, awaiting_collection, failed_qc, …), when it differs */
  nerd_state?: string;
  /** 0–1 while running */
  progress?: number;
  results?: Id[];
  /** a submitted mut_count job: where each sample is, read from its ShapeMapper log while it runs */
  stages?: TaskStage[] | null;
  /** the mock's own mark that a task was cancelled */
  cancelled?: boolean;
}
export type SampleStage = "queued" | "waiting" | "started" | "aligning" | "counting" | "counting_n7" | "counted" | "fetching" | "done" | "failed" | "not_run";
/** message: why the sample's result failed (ShapeMapper's error lines, or that it did not run) */
/** n7: the run counts G→A too (--N7), a second set of profiles after the first */
export interface TaskStage { label: string; subject: string; stage: SampleStage; since?: string | null; message?: string | null; n7?: boolean }
/** GET /setup/quest-ssh: the aliases that reach Quest, or the Host block nerd would add */
export interface QuestSsh { config: string; login: string; reaching: string[]; suggested: { alias: string; block: string } | null }
/** GET /setup/checks: what nerd setup ends with (doctor's checks of you, the lab and Quest) */
export interface SetupChecks { summary: string[]; checks: { section: string; name: string; status: string; message: string; hint?: string | null }[]; executor: string | null }
export interface ExecutorCheck { ok: boolean; host: string; user: string; message: string; checked_at: string }
/** GET /setup/executor/NAME: defined is false until a lab (or experiment) defines the executor; lab is null with no lab joined */
export interface ExecutorSetupStatus { name: string; defined: boolean; lab: string | null; account: string | null; partition: string | null;
  /** the ShapeMapper image it uses (null: nerd pulls one); suggested_container_sif is the Lucks Lab's shared .sif */
  container_sif: string | null; suggested_container_sif: string | null; host: string | null }

/** What the SSE stream carries. */
export type ServerEvent =
  | { type: "task"; task: Task }
  | { type: "result"; result: ResultSummary }
  | { type: "event"; event: HistoryEvent }
  | { type: "staged" }
  | { type: "tree" };

// ---------------------------------------------------------------- history (S8)

export type EventKind = "run" | "accept" | "unaccept" | "reject" | "stage_drop" | "unstage_drop" | "refit" | "save" | "create";
export interface HistoryEvent {
  id: Id;
  experiment: string;
  owner: Id;
  at: string;
  kind: EventKind;
  subject_kind: string;
  subject_id: Id;
  result_id: Id | null;
  detail: Record<string, unknown>;
}

// ---------------------------------------------------------------- create (S10)

export type CellSource = "fastq" | "name" | "bulk" | "group" | "hand" | "bad" | "";
export interface Cell { value: string; source: CellSource }
export const SHEET_COLUMNS = [
  ["sample", "sample_name"], ["construct", "construct"], ["temperature", "temperature"], ["replicate", "replicate"],
  ["tp", "time point"], ["treated", "treated"], ["reaction_time", "reaction_time"], ["probe", "probe"],
  ["probe_concentration", "probe_conc"], ["buffer", "buffer"], ["RT", "RT"], ["done_by", "done_by"],
  ["sequencing_run", "sequencing_run"], ["r1", "r1_file"], ["r2", "r2_file"],
] as const;
export type SheetColumn = (typeof SHEET_COLUMNS)[number][0];
export interface DraftRow { cells: Record<SheetColumn, Cell>; pattern: number | null; uid?: number }
export interface DraftGroup {
  label: string;
  varies: "time" | "temperature";
  conditions: string;
  n_samples: number;
  n_time_points: number;
  /** index into the saved ladders, or null when not chosen */
  ladder: number | null;
  suggested_ladder: number | null;
  /** the chosen ladder's times, when it isn't one of the saved ladders */
  ladder_points?: number[] | null;
  needs_ladder?: boolean;
  key_id?: string;
}
export interface Token { name: string; help: string; color: string | null }
export interface Ladder { name: string; times_s: number[] }
export interface Draft {
  experiment: string;
  revision: number;
  owner: Id;
  saved_at: string;
  source: { kind: "local" | "quest"; dirs: { local: string; quest: string } };
  summary: { files: number; pairs: number; unpaired: number } | null;
  rows: DraftRow[];
  patterns: string[];
  /** how many rows each pattern reads, by position */
  pattern_counts: number[];
  unmatched: string[];
  overwrite_hand_edits: boolean;
  fills: { column: SheetColumn; suggested: string }[];
  groups: DraftGroup[] | null;
  created: boolean;
  /** new constructs, buffers and sequencing runs, created with the samples */
  staged: Record<EntityType, Record<string, any>[]>;
  /** per type, each value the sheet names: in the experiment or lab (db), new in this import (staged), or unknown */
  resolution: Record<EntityType, Record<string, EntityStatus>>;
}
export type EntityType = "construct" | "buffer" | "sequencing_run";
export type EntityStatus = "db" | "staged" | "missing";
/** One field of the New construct / buffer / sequencing run form (GET /entity-fields). */
export interface EntityField { name: string; label: string; required?: boolean; type?: "textarea" | "number"; help?: string }
export interface EntityFields { fields: Record<EntityType, EntityField[]>; lookup: Record<EntityType, string> }
/** A construct's numbering: site, base, and 0 (5' primer), 1 (target) or 2 (3' primer/RT). */
export interface NtRow { site: number | string; base: string; base_region: string }
export interface PatternPreview { pattern_counts: number[]; unmatched: string[]; rows: { name: string; pattern: number | null; values: Record<string, string> }[] }
export interface CheckItem { step: "source" | "names" | "details" | "groups"; ok: boolean; message: string }
export interface ImportOutcome {
  ok: boolean; counts?: { samples: number; reaction_groups: number }; errors?: string[];
  /** new constructs and buffers this import added to the lab registry */
  added_to_lab?: { kind: string; id: string; name: string }[];
}
/** Where a new construct or buffer will go: added_to_lab (new to the lab), copied (the lab has it, identical),
 *  unchanged (the experiment has it), experiment_only (no lab joined). Sequencing runs are lab entries too. */
export type RegistryStatus = "added_to_lab" | "copied" | "unchanged" | "experiment_only" | null;
/** Where a known construct is: staged in this import, this experiment, the lab, or another of your experiments. */
export interface ConstructSource { kind: "staged" | "experiment" | "lab" | "other"; experiment?: string; path?: string }
/** A construct or buffer samples may be assigned (GET .../draft/known/{type}). */
export interface KnownEntry {
  key: string; id: string | null; type: EntityType; disp_name: string | null; name: string | null; sources: ConstructSource[];
  /** the value samples will name it by: its disp_name, or its ID when another entry has that name */
  ref: string;
  /** only another experiment has it: assigning stages a copy */
  copy: boolean;
  // a construct
  family?: string | null; version?: string | null; sequence?: string; length?: number; sites?: string | null; regions?: string | null;
  // a buffer
  ph?: number | null; composition?: string | null;
}
/** The kinds "Use an existing …" assigns. */
export type AssignableType = "construct" | "buffer";
/** What staging entry files did: one line per file staged, and the files that failed. */
export interface StagedFiles {
  staged: { file: string; type: EntityType; value: string | null; registry: RegistryStatus }[];
  errors: { file: string; error: string; hint?: string | null }[];
}

// ---------------------------------------------------------------- interpret, settings, lab

/** A result accepted in another experiment, as the lab lists it. */
export interface ExternalAccepted {
  id: Id;
  experiment: string;
  step: Step;
  owner: Id;
  version: number;
  subject_label: string;
  construct: string;
  buffer: string;
  additive: string;
  probe: string;
  temperatures: string;
  accepted_at: string;
}
export interface SettingRow { key: string; value: string; source: "you" | "experiment" | "lab" | "built-in"; overrides: string }
export interface Settings { sections: { section: string; rows: SettingRow[] }[] }
