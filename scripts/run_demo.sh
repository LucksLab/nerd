#!/usr/bin/env bash
# Run the README quick start against a fresh copy of demo_folder.
#
#   scripts/run_demo.sh            # uses `nerd` on PATH
#   NERD="python -m nerd.cli" scripts/run_demo.sh
#   KEEP_DEMO=1 scripts/run_demo.sh  # keep the temp copy for inspection
#
# ShapeMapper is replaced by scripts/demo_stubs/shapemapper, which writes the
# fixture profiles from tests/data for every sample. mut_count and the probe
# timecourse fits therefore run on stub data: they exercise the code, and
# their numbers mean nothing. Step 06 (Arrhenius on the timecourse fits) is
# skipped, because identical profiles at every time point give no
# time-dependent signal and the Arrhenius engine rightly rejects the
# resulting non-positive rate constants.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
nerd_cmd="${NERD:-nerd}"
work="$(mktemp -d "${TMPDIR:-/tmp}/nerd-demo.XXXXXX")"
if [[ -z "${KEEP_DEMO:-}" ]]; then
  trap 'rm -rf "$work"' EXIT
fi

# Copy inputs only, as `nerd demo` does: no database, outputs or task dirs.
$nerd_cmd demo "$work/demo" > /dev/null
cd "$work/demo"
export PATH="$repo/scripts/demo_stubs:$PATH"

# Each step must finish and write qc.json (and report.html) in its run
# directory. --json gives the artifact paths; the summary line is echoed.
run() {
  echo "==> nerd run $*"
  local out="$work/last-run.json"
  # shellcheck disable=SC2086
  $nerd_cmd --quiet run "$@" --json > "$out"
  python3 - "$out" <<'PY'
import json, pathlib, sys
summary = json.loads(pathlib.Path(sys.argv[1]).read_text())
paths = {a["kind"]: a["path"] for a in summary["artifacts"]}
for kind in ("qc_json", "report_html"):
    if kind not in paths or not pathlib.Path(paths[kind]).is_file():
        sys.exit("missing %s for %s" % (kind, summary["workflow"]))
qc = json.loads(pathlib.Path(paths["qc_json"]).read_text())
if qc["task_id"] != summary["task_id"]:
    sys.exit("qc.json belongs to task %s, not %s" % (qc["task_id"], summary["task_id"]))
tally = {}
for check in qc["checks"]:
    tally[check["status"]] = tally.get(check["status"], 0) + 1
print("    %s: %s (task %s); qc.json: %s" % (
    summary["workflow"], summary["status"], summary["task_id"],
    ", ".join("%s=%s" % item for item in sorted(tally.items())) or "no checks"))
PY
}

run create 01_create_samples/configs/create_meta.yaml
run create 01_create_samples/configs/create_probing_samples.yaml
run nmr_create 01_create_samples/configs/create_nmr_deg_samples.yaml
run nmr_create 01_create_samples/configs/create_nmr_add_samples.yaml
run nmr_kinetic_fit 02_nmr_kinetics/fit_deg.yaml
run nmr_kinetic_fit 02_nmr_kinetics/fit_add.yaml
run tempgrad_fit 03_nmr_arrhenius/tempgrad_deg.yaml
run tempgrad_fit 03_nmr_arrhenius/tempgrad_atp_c8.yaml

echo "==> STUB: mut_count uses scripts/demo_stubs/shapemapper (fixture profiles, not real counts)"
test "$(command -v shapemapper)" = "$repo/scripts/demo_stubs/shapemapper"
echo "==> nerd run mut_count --dry-run (selection and ShapeMapper commands; writes nothing)"
before="$(python3 -c 'import sqlite3; print(sqlite3.connect(".nerd/nerd.sqlite").execute("SELECT COUNT(*) FROM core_tasks").fetchone()[0])')"
$nerd_cmd --quiet run mut_count 04_run_mutcounts/mutcount_1.yaml --dry-run > "$work/dry-run.txt"
{ head -n 8 "$work/dry-run.txt"; echo "..."; grep -m 1 -A 1 '^commands' "$work/dry-run.txt"; } | sed 's/^/    /'
grep -q -- "--target artifacts/" "$work/dry-run.txt"
after="$(python3 -c 'import sqlite3; print(sqlite3.connect(".nerd/nerd.sqlite").execute("SELECT COUNT(*) FROM core_tasks").fetchone()[0])')"
test "$before" = "$after"
run mut_count 04_run_mutcounts/mutcount_1.yaml
echo "==> STUB DATA: the timecourse fits below are fitted to fixture profiles"
run probe_timecourse 05_probe_tc_kinetics/config.yaml
run probe_timecourse 05_probe_tc_kinetics/config_profiled.yaml
echo "==> nerd run probe_timecourse --dry-run"
$nerd_cmd --quiet run probe_timecourse 05_probe_tc_kinetics/config.yaml --dry-run | sed 's/^/    /'
echo "==> SKIPPED: tempgrad_fit 06_probe_tempgrad_fit/config.yaml needs real ShapeMapper output"
echo "    (its --dry-run still shows the series it would fit:)"
$nerd_cmd --quiet run tempgrad_fit 06_probe_tempgrad_fit/config.yaml --dry-run | sed 's/^/    /'

# Every run wrote to the demo project's database and output directory.
test -f .nerd/nerd.sqlite
test -d outputs/01_create_samples/create
echo "==> nerd status"
$nerd_cmd --quiet status
echo "Demo completed in $work/demo"
