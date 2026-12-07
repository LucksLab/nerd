/**
 * The mock server's stand-in for S7 (one progress service for `nerd status`
 * and the sidebar). Lives in the mock, not the UI: the real values come from
 * the backend. Pure functions so they can be tested.
 */
import type { ProgressState, StepProgress } from "../types";

export const sp = (state: ProgressState, note: string, counts?: Partial<StepProgress>): StepProgress => ({
  state,
  note,
  n_accepted: state === "accepted" || state === "excluded" ? 1 : 0,
  n_ran: state === "ran" ? 1 : 0,
  n_total: state === "na" ? 0 : 1,
  running: state === "running",
  ...counts,
});

const SHORT: Record<ProgressState, string> = {
  accepted: "accepted", ran: "not reviewed", none: "not analysed", running: "running", excluded: "left out", na: "n/a",
};

/**
 * Sum up many items into one segment: running wins; accepted and left-out
 * count as settled; otherwise it is partly done, in proportion.
 */
export function aggregate(items: StepProgress[]): StepProgress {
  const tally: Partial<Record<ProgressState, number>> = {};
  let acc = 0, ran = 0, total = 0, running = false;
  for (const it of items) {
    tally[it.state] = (tally[it.state] || 0) + 1;
    if (it.state === "na") continue;
    acc += it.n_accepted;
    ran += it.n_ran;
    total += it.n_total;
    running ||= it.running;
  }
  const note = Object.entries(tally)
    .sort((a, b) => (b[1] as number) - (a[1] as number))
    .map(([s, n]) => `${n} ${SHORT[s as ProgressState]}`)
    .join(" · ");
  let state: ProgressState;
  if (running) state = "running";
  else if (!total) state = "na";
  else if (acc === total) state = "accepted";
  else if (ran === total) state = "ran";
  else if (!acc && !ran) state = "none";
  else state = "ran"; // partly: the tic-tac fills by the counts
  return { state, note, n_accepted: acc, n_ran: ran, n_total: total, running };
}
