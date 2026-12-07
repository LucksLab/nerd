/** A sample's way through a submitted mut_count job (nerd.scheduler.progress), as the UI draws and words it. */
import type { SampleStage, Task, TaskStage } from "./api/types";

export const STEPS = ["started", "aligning", "counting", "fetching", "done"] as const;
export const STEPWORD = ["job started", "ShapeMapper aligning", "ShapeMapper counting", "fetching results", "done"];
/** [the step a stage is at (−1 before the first), whether that step is finished] */
export const AT: Record<SampleStage, [number, boolean]> = { queued: [-1, false], waiting: [-1, false], started: [0, false], aligning: [1, false], counting: [2, false], counted: [2, true], fetching: [3, false], done: [4, true], failed: [-1, false] };

export function stageWord(s: TaskStage, t: Pick<Task, "executor">): string {
  const where = t.executor === "quest" ? "Quest" : t.executor;
  switch (s.stage) {
    case "queued": return `queued on ${where}`;
    case "waiting": return "waiting for the samples before it";
    case "started": return `job started on ${where}`;
    case "counted": return "counted; waiting for the job to end";
    case "failed": return "failed";
    default: return STEPWORD[AT[s.stage]?.[0] ?? 0];
  }
}
/** A short word for a table cell. */
export function stageShort(s: TaskStage): string {
  return { queued: "queued", waiting: "waiting", started: "started", aligning: "aligning", counting: "counting", counted: "counted", fetching: "fetching", done: "done", failed: "failed" }[s.stage] ?? s.stage;
}
export function stepClass(s: TaskStage, i: number): string {
  if (s.stage === "failed") return "bad";
  const [at, finished] = AT[s.stage] ?? [-1, false];
  return i < at || (i === at && finished) ? "done" : i === at ? "now" : "";
}
/** Overall progress from each sample's stage, when the job reports them. */
export function stagedProgress(t: Task): number | undefined {
  if (!t.stages?.length) return t.progress;
  const of = (s: TaskStage) => { const [at, finished] = AT[s.stage] ?? [-1, false]; return s.stage === "failed" ? 1 : Math.max(0, (at + (finished ? 1 : 0.5)) / STEPS.length); };
  return Math.max(0.03, t.stages.reduce((a, s) => a + of(s), 0) / t.stages.length);
}
