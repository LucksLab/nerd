/**
 * How the Settings page lays out the settings the API lists: which section and group each key goes in, in the order
 * a user meets them, and a plain label for each. A key the catalog does not name still shows, under its section's
 * "Advanced" group, so nothing the API lists is hidden.
 */

export interface Group {
  /** the page section: quest, or a step */
  nav: string;
  /** the API's section: "executor quest", "mut_count defaults", … */
  section: string;
  title: string;
  note?: string;
  /** shown first, in this order */
  keys: string[];
  /** shown folded, under moreTitle */
  more?: string[];
  /** every other key of the section goes in this group's folded part */
  rest?: boolean;
  /** keys of the section this group leaves out */
  skip?: string[];
  moreTitle?: string;
}

export const CATALOG: Group[] = [
  // Quest: what setup asks, then the jobs, then the image
  { nav: "quest", section: "executor quest", title: "Connection", note: "Personal: these go in your own settings, not the lab's.",
    keys: ["host", "remote_base_dir", "container_cache_dir"] },
  { nav: "quest", section: "executor quest", title: "Jobs", note: "What each Slurm job asks for. The lab sets these for everyone; a change here asks first.",
    keys: ["account", "partition", "resources.cpus", "resources.memory", "resources.time"] },
  { nav: "quest", section: "executor quest", title: "ShapeMapper on Quest",
    keys: ["container_sif", "preamble", "container_runtime"], rest: true, moreTitle: "Advanced" },

  // Mutation count
  { nav: "mut_count", section: "mut_count defaults", title: "ShapeMapper options",
    keys: ["params.dms_mode", "params.amplicon", "params.output_N7", "params.per_read_histograms", "params.unpaired_mode", "params.n_proc", "params.output_parsed_mutations"] },
  { nav: "mut_count", section: "mut_count defaults", title: "Tool", keys: ["plugin", "tool.version", "tool.execution"],
    rest: true, moreTitle: "Container (advanced)" },

  // Group fit
  { nav: "timecourse", section: "timecourse defaults", title: "Sites in the global fit",
    note: "Which sites share one k_deg in the global round. The Run dialog starts with A and C, R² ≥ 0.5.",
    keys: ["engine_options.global_filters.bases", "engine_options.global_filters.r2_threshold", "engine_options.global_selection"] },
  { nav: "timecourse", section: "timecourse defaults", title: "Fit",
    keys: ["min_points", "valtype", "rounds", "kdeg_seed", "engine_options.initial_kdeg", "engine_options.initialize_kdeg_arrhenius"] },
  { nav: "timecourse", section: "timecourse defaults", title: "Engine", keys: ["engine"], rest: true, moreTitle: "Advanced (log k_deg, constrained and profiled rounds)" },

  // Series fit
  { nav: "tempgrad", section: "tempgrad defaults", title: "Fit", keys: ["mode", "data_source", "model", "engine", "view"], rest: true },

  // Reaction fit
  { nav: "nmr_kinetic_fit", section: "nmr_kinetic_fit defaults", title: "Fit", keys: ["fit_type", "plugin", "model", "species", "substrates"], rest: true },
];

const LABELS: Record<string, string> = {
  host: "SSH alias", remote_base_dir: "Task folder on Quest", container_cache_dir: "Container folder on Quest",
  account: "Slurm account", partition: "Partition", "resources.cpus": "CPUs per job", "resources.memory": "Memory per job",
  "resources.time": "Time limit per job", container_sif: "ShapeMapper image (.sif)", preamble: "Commands before each job",
  container_runtime: "Container runtime", type: "Executor type", preset: "Preset",
  "params.dms_mode": "DMS mode", "params.amplicon": "Amplicon", "params.output_N7": "N7 (G→A) counts",
  "params.per_read_histograms": "Mutations per read", "params.unpaired_mode": "One read only", "params.n_proc": "Processes",
  "params.output_parsed_mutations": "Parsed mutations", plugin: "Counter", "tool.version": "ShapeMapper version",
  "tool.execution": "Run as", "tool.bin": "Program", "tool.container.image": "Container image", "tool.container.sif": "Container SIF",
  "engine_options.global_filters.bases": "Bases", "engine_options.global_filters.r2_threshold": "Minimum round-1 R²",
  "engine_options.global_selection": "Base preset", min_points: "Minimum time points", valtype: "Value type", rounds: "Rounds",
  kdeg_seed: "k_deg seed result", "engine_options.initial_kdeg": "Starting k_deg", "engine_options.initialize_kdeg_arrhenius": "Starting k_deg from an Arrhenius fit",
  engine: "Engine", mode: "Model", data_source: "From", model: "Model", view: "View", fit_type: "Fit type", species: "Species", substrates: "Substrates",
};

/** A plain label for a key: the catalog's, else its last part in words. */
export function labelOf(key: string): string {
  if (LABELS[key]) return LABELS[key];
  const last = key.split(".").pop() ?? key;
  const words = last.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** What an executor field does (the steps' fields take theirs from the step's spec). */
export const EXECUTOR_HELP: Record<string, string> = {
  host: "The Host in ~/.ssh/config nerd connects to Quest through (your own login).",
  remote_base_dir: "Where each task's work goes on Quest. /scratch is not backed up; nerd copies results back.",
  container_cache_dir: "Where Quest keeps the ShapeMapper image when nerd pulls one.",
  account: "The Slurm allocation jobs are charged to (b1044 for the Lucks Lab).",
  partition: "The Slurm partition jobs queue in.",
  "resources.cpus": "CPUs each job asks Slurm for.",
  "resources.memory": "Memory each job asks for, e.g. 32G.",
  "resources.time": "Each job's time limit, HH:MM:SS.",
  container_sif: "A prepared ShapeMapper image on Quest that everyone can read; empty to pull one.",
  preamble: "Run before each job, e.g. the Singularity module to load.",
  container_runtime: "How Quest runs the image (singularity).",
  type: "How nerd reaches it: ssh_slurm (Slurm over SSH), slurm or local.",
  preset: "The packaged settings it starts from.",
};
