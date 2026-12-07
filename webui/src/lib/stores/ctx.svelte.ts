/** Where you are, worked out from the URL and the open experiment. */
import { route } from "../router.svelte";
import { scopeOf, type Node } from "../nodes";
import { proj } from "./experiment.svelte";
import { session } from "./session.svelte";
import { ui } from "./ui.svelte";

export const STEP_TABS = ["count", "group", "series", "reaction"] as const;
const CLI: Record<string, string> = {
  count: "nerd run mut_count CONFIG --dry-run", group: "nerd run timecourse CONFIG --dry-run", series: "nerd run tempgrad CONFIG --dry-run",
  reaction: "nerd run nmr_kinetic_fit CONFIG --dry-run", interpret: "nerd query \"SELECT * FROM v_results\"", history: "nerd task list",
  import: "nerd samples infer FASTQ_DIR -o SHEET.csv", home: "nerd experiment list", settings: "nerd config show", lab: "nerd lab list", setup: "nerd setup",
};

export const ctx = {
  get experiment(): string { return route.parts[0] === "p" ? route.parts[1] ?? "" : ""; },
  get module(): string {
    if (route.parts[0] === "p") return route.parts[2] ?? "";
    return route.parts[0] || "home";
  },
  get mode(): "process" | "interpret" | null {
    if (!this.experiment) return null;
    return this.module === "interpret" ? "interpret" : this.module === "history" ? ui.mode : "process";
  },
  get loaded(): boolean { return !!proj.header?.loaded && proj.id === this.experiment; },
  get kind() { return proj.tree?.kind ?? session.experiments.find((p) => p.id === this.experiment)?.kind ?? "probing"; },
  get scope(): Node | null { return this.loaded ? scopeOf(proj.ix, route.q) : null; },
  get isStepTab(): boolean { return (STEP_TABS as readonly string[]).includes(this.module); },
  get cli(): string { return ui.cli || (CLI[this.module] ?? "nerd --help"); },
};

export const defaultTab = (exp: string) => {
  const kind = session.experiments.find((p) => p.id === exp)?.kind ?? (proj.id === exp ? proj.tree?.kind : "probing");
  return ui.lastTab[exp] || (kind === "nmr" ? "reaction" : "count");
};
