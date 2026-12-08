/** A sample's way through a submitted mut_count job (nerd.scheduler.progress), as the UI draws and words it. */
import type { SampleStage, Task, TaskStage } from "./api/types";

/** The steps a sample goes through; with --N7 ShapeMapper makes a second, G→A-only set of profiles. */
const PLAIN = ["started", "aligning", "counting", "fetching", "done"] as const;
const N7 = ["started", "aligning", "counting", "counting_n7", "fetching", "done"] as const;
const WORD: Record<string, string> = {
  started: "job started", aligning: "ShapeMapper aligning", counting: "ShapeMapper counting",
  counting_n7: "ShapeMapper counting N7 (G→A)", fetching: "fetching results", done: "done",
};
export const stepsOf = (s: Pick<TaskStage, "n7">): readonly string[] => (s.n7 ? N7 : PLAIN);
export const stepWord = (step: string) => WORD[step] ?? step;

/** [the step a stage is at (−1 before the first), whether that step is finished] */
function at(s: TaskStage): [number, boolean] {
  const steps = stepsOf(s);
  switch (s.stage) {
    case "counted": return [steps.indexOf(s.n7 ? "counting_n7" : "counting"), true];
    case "done": return [steps.length - 1, true];
    case "queued": case "waiting": case "failed": case "not_run": return [-1, false];
    default: return [steps.indexOf(s.stage), false];
  }
}

export function stageWord(s: TaskStage, t: Pick<Task, "executor">): string {
  const where = t.executor === "quest" ? "Quest" : t.executor;
  switch (s.stage as SampleStage) {
    case "queued": return `queued on ${where}`;
    case "waiting": return "waiting for the samples before it";
    case "started": return `job started on ${where}`;
    case "counted": return "counted; waiting for the job to end";
    case "failed": return s.message ? `failed: ${s.message}` : "failed";
    case "not_run": return "not run (cancelled before its turn)";
    default: return stepWord(s.stage);
  }
}
/** A short word for a table cell. */
export function stageShort(s: TaskStage): string {
  return ({ queued: "queued", waiting: "waiting", started: "started", aligning: "aligning", counting: "counting", counting_n7: "counting N7", counted: "counted", fetching: "fetching", done: "done", failed: "failed", not_run: "not run" } as Record<string, string>)[s.stage] ?? s.stage;
}
export function stepClass(s: TaskStage, i: number): string {
  if (s.stage === "failed") return "bad";
  if (s.stage === "not_run") return "";
  const [a, finished] = at(s);
  return i < a || (i === a && finished) ? "done" : i === a ? "now" : "";
}
/** Overall progress from each sample's stage, when the job reports them. */
export function stagedProgress(t: Task): number | undefined {
  if (!t.stages?.length) return t.progress;
  const of = (s: TaskStage) => { if (s.stage === "failed" || s.stage === "not_run") return 1; const [a, finished] = at(s); return Math.max(0, (a + (finished ? 1 : 0.5)) / stepsOf(s).length); };
  return Math.max(0.03, t.stages.reduce((a, s) => a + of(s), 0) / t.stages.length);
}
