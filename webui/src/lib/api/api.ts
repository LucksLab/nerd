/** One interface over §4 of docs/design/ui-handoff-v7.md, with two adapters: MockApi and HttpApi. */
import type {
  CheckItem, Draft, EntityFields, EntityType, NtRow, RegistryStatus, KnownEntry, AssignableType, StagedFiles, DryRun, ExecutorCheck, QuestSsh, SetupChecks, ExecutorSetupStatus, ExternalAccepted, HistoryEvent, ImportOutcome, Inputs, KdegContext, Ladder, Me,
  PatternPreview, ExperimentHeader, ExperimentSummary, Registry, Residuals, Result, ResultQuery, ResultSummary, RunRequest,
  ServerEvent, Settings, Folder, NewExperiment, SheetImported, RegistryKind, SheetColumn, StageRequest, Staged, Step, StepSpec, Task, Token, Tree,
} from "./types";

export interface Api {
  readonly kind: "mock" | "http";
  // who and where
  me(): Promise<Me>;
  experiments(): Promise<ExperimentSummary[]>;
  experiment(p: string): Promise<ExperimentHeader>;
  newExperiment(body: NewExperiment): Promise<ExperimentSummary>;
  /** the native folder picker on the server's computer; null when cancelled */
  chooseFolder(): Promise<Folder | null>;
  /** a dropped folder found by its name (the browser gives no path), most recently used first */
  findFolder(name: string): Promise<Folder[]>;
  /** the native file picker; null when cancelled */
  chooseFile(): Promise<string | null>;
  /** open an experiment folder (nerd experiment open) */
  openFolder(path: string): Promise<ExperimentSummary>;
  /** nerd create samples SHEET, all or nothing */
  importSheet(p: string, path: string): Promise<SheetImported>;
  /** one Settings value; a lab change needs confirmLab (else the server refuses with LabWriteNotConfirmed) */
  /** experiment: whose defaults (an exp_ ID); null for the lab's; omitted, the open experiment's */
  saveSetting(section: string, key: string, value: string, confirmLab?: boolean, experiment?: string | null): Promise<void>;
  saveIdentity(name: string, netid: string): Promise<void>;
  joinLab(path: string): Promise<void>;
  /** whether the lab defines an executor yet (GET /setup/executor/NAME) */
  executorSetupStatus(name: string): Promise<ExecutorSetupStatus>;
  /** your SSH alias for an executor; when the lab does not define it yet, also adds it (preset, account,
   *  partition) to lab.toml (with containerSif, the ShapeMapper image), which needs confirmLab (else the server refuses with LabWriteNotConfirmed) */
  saveExecutorLogin(name: string, sshHost: string, netid?: string, lab?: { account?: string; partition?: string; containerSif?: string; confirmLab?: boolean }): Promise<void>;
  sshAliases(): Promise<string[]>;
  /** the ~/.ssh/config aliases that reach Quest, or the Host block nerd would add for netid */
  questSsh(netid: string): Promise<QuestSsh>;
  /** the lab folder nerd finds in your Dropbox, or null */
  labFolder(): Promise<string | null>;
  /** add that Host block (ControlMaster, no password) to ~/.ssh/config; its alias */
  addQuestSsh(netid: string, alias?: string): Promise<{ alias: string; message: string }>;
  /** mkdir -p the executor's task and container folders on the cluster */
  makeExecutorFolders(name: string): Promise<{ ok: boolean; message: string; hint?: string }>;
  /** the checks nerd setup ends with (can take ~30 s) */
  setupChecks(executor?: string): Promise<SetupChecks>;
  addRegistryEntry(kind: RegistryKind, fields: Record<string, string | number | string[]>): Promise<{ status: string; id: string }>;
  // tree and progress (S7)
  tree(p: string): Promise<Tree>;
  inputs(p: string): Promise<Inputs>;
  // results
  results(p: string, q?: ResultQuery): Promise<ResultSummary[]>;
  result(id: string): Promise<Result>;
  resultLog(id: string): Promise<string>;
  accept(id: string): Promise<ResultSummary>;
  unaccept(id: string): Promise<ResultSummary>;
  reject(id: string): Promise<ResultSummary>;
  // review loop
  residuals(id: string): Promise<Residuals>;
  kdegContext(id: string): Promise<KdegContext>;
  staged(p: string, group?: string): Promise<Staged[]>;
  stage(p: string, body: StageRequest): Promise<Staged[]>;
  unstage(id: string): Promise<void>;
  refit(p: string, group: string): Promise<{ task_id: string }>;
  // running steps
  spec(step: Step): Promise<StepSpec>;
  dryRun(p: string, body: RunRequest): Promise<DryRun>;
  run(p: string, body: RunRequest): Promise<{ task_id: string }>;
  tasks(p: string): Promise<Task[]>;
  task(id: string): Promise<Task>;
  taskLogs(id: string): Promise<string>;
  /** stop your own running task (scancel on Quest); a mut_count job keeps the samples it finished */
  cancelTask(id: string): Promise<Task>;
  /** the SSE stream; returns an unsubscribe */
  subscribe(p: string, cb: (e: ServerEvent) => void): () => void;
  checkExecutor(name: string): Promise<ExecutorCheck>;
  // history
  history(p: string, opts?: { before?: string; limit?: number }): Promise<HistoryEvent[]>;
  // create (S10)
  draft(p: string): Promise<Draft>;
  putDraft(p: string, d: Draft): Promise<Draft>;
  draftList(p: string, body: { source?: "local" | "quest"; dir?: string; listing?: string; names?: string }): Promise<Draft>;
  previewPatterns(p: string, patterns: string[]): Promise<PatternPreview>;
  suggestPattern(p: string, name: string): Promise<{ pattern: string; note: string } | null>;
  tokens(): Promise<Token[]>;
  fill(p: string, body: { column: SheetColumn; value: string; rows?: number[] }): Promise<Draft>;
  findGroups(p: string): Promise<Draft>;
  setLadder(p: string, label: string, ladder: number | null): Promise<Draft>;
  /** Give one group typed or pasted times (30s, 5min, 1h or bare seconds); `name` labels them (default: the group's label). */
  setLadderTimes(p: string, label: string, text: string, name?: string): Promise<Draft>;
  ladders(): Promise<Ladder[]>;
  /** Save a named time ladder (for the lab when you have one, else for you); answers the saved ladders. */
  saveLadder(name: string, text: string): Promise<Ladder[]>;
  /** what the New construct, buffer and sequencing run forms ask */
  entityFields(): Promise<EntityFields>;
  /** add a new construct, buffer or sequencing run to the draft (created with the samples); a construct takes its numbering */
  stageEntity(p: string, type: EntityType, record: Record<string, string>, ntRows?: NtRow[]): Promise<{ draft: Draft; registry: RegistryStatus }>;
  /** drop one (by the name the samples use) */
  unstageEntity(p: string, type: EntityType, value: string): Promise<Draft>;
  /** a new construct's numbering: from the sequence's case, or copied from another construct */
  ntRows(p: string, sequence: string, copyFrom?: string): Promise<{ nt_rows: NtRow[]; source: string }>;
  /** stage the entries of .construct, .buffer and .seqrun files (or folders of them); a file that fails is listed, not staged */
  stageFiles(p: string, paths: string[]): Promise<{ draft: Draft; result: StagedFiles }>;
  /** every construct or buffer samples may be assigned: staged, this experiment's, the lab's, your other experiments' */
  knownEntries(p: string, type: AssignableType): Promise<KnownEntry[]>;
  /** point the samples that name `value` at a known construct or buffer (another experiment's is staged first) */
  assignEntity(p: string, type: AssignableType, value: string, key: string): Promise<{ draft: Draft; ref: string; rows: number; staged: boolean }>;
  checkDraft(p: string): Promise<CheckItem[]>;
  importDraft(p: string): Promise<ImportOutcome>;
  writeConfig(p: string, csv: boolean): Promise<{ paths: string[] }>;
  // interpret, settings, lab
  accepted(p: string, step?: Step): Promise<ResultSummary[]>;
  externalAccepted(): Promise<ExternalAccepted[]>;
  /** experiment: whose levels (an exp_ ID); null for the lab's alone; omitted, the open experiment's */
  settings(experiment?: string | null): Promise<Settings>;
  registry(): Promise<Registry>;
}
