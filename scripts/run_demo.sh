#!/usr/bin/env bash
# Run the README quick start against a fresh copy of demo_folder.
#
#   scripts/run_demo.sh            # uses `nerd` on PATH
#   NERD="python -m nerd.cli" scripts/run_demo.sh
#   KEEP_DEMO=1 scripts/run_demo.sh  # keep the temp copy for inspection
#
# Everything happens in one temp folder: the user config (NERD_CONFIG and
# HOME point there), a lab made with `nerd lab init`, and the demo project,
# so the run exercises the lab path and never touches your real home.
#
# ShapeMapper is replaced by scripts/demo_stubs/shapemapper, which writes
# fixture profiles for every sample. mut_count, the timecourse fits and the
# step-06 Arrhenius fit therefore run on stub data: they exercise the code,
# and their numbers mean nothing.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
nerd_cmd="${NERD:-nerd}"
work="$(mktemp -d "${TMPDIR:-/tmp}/nerd-demo.XXXXXX")"
if [[ -z "${KEEP_DEMO:-}" ]]; then
  trap 'rm -rf "$work"' EXIT
fi
mkdir -p "$work/home"
export HOME="$work/home"
export NERD_CONFIG="$work/home/.config/nerd/config.toml"

echo "==> nerd lab init + nerd setup (in $work)"
$nerd_cmd --quiet lab init "$work/lab" --name "Demo Lab" > /dev/null
$nerd_cmd --quiet setup --name "Demo User" --netid demo123 --lab "$work/lab" > /dev/null

# Copy inputs only, as `nerd demo` does: no stores, outputs or task dirs.
$nerd_cmd demo "$work/demo" > /dev/null
cd "$work/demo"
export PATH="$repo/scripts/demo_stubs:$PATH"

# Rows in the project's store files: the inputs store and every results file.
store_rows() {
  python3 - <<'PY'
import pathlib, sqlite3
total = 0
for path in [pathlib.Path(".nerd/inputs.sqlite"), *sorted(pathlib.Path(".nerd/results").glob("*.sqlite"))]:
    if not path.is_file():
        continue
    conn = sqlite3.connect("%s?mode=ro" % path.resolve().as_uri(), uri=True)
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    total += sum(conn.execute('SELECT COUNT(*) FROM "%s"' % t).fetchone()[0] for t in tables)
    conn.close()
print(total)
PY
}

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
if summary["status"] not in ("completed", "completed_with_warnings"):
    sys.exit("%s ended %s" % (summary["workflow"], summary["status"]))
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
run create 01_create_samples/configs/create_nmr_deg_samples.yaml
# nmr_create is an alias of create (the config holds an nmr_create: block).
run nmr_create 01_create_samples/configs/create_nmr_add_samples.yaml
# The joined lab now holds the constructs and buffers the project defined.
test -n "$(ls "$work/lab/registry/constructs")"
run nmr_kinetic_fit 02_nmr_kinetics/fit_deg.yaml
run nmr_kinetic_fit 02_nmr_kinetics/fit_add.yaml
run tempgrad 03_nmr_arrhenius/tempgrad_deg.yaml
run tempgrad 03_nmr_arrhenius/tempgrad_atp_c8.yaml

echo "==> STUB: mut_count uses scripts/demo_stubs/shapemapper (fixture profiles, not real counts)"
test "$(command -v shapemapper)" = "$repo/scripts/demo_stubs/shapemapper"
echo "==> nerd run mut_count --dry-run (selection and ShapeMapper commands; writes nothing)"
before="$(store_rows)"
$nerd_cmd --quiet run mut_count 04_run_mutcounts/mutcount_1.yaml --dry-run > "$work/dry-run.txt"
head -n 8 "$work/dry-run.txt" | sed 's/^/    /'
echo "    ..."
grep -q -- "--target artifacts/" "$work/dry-run.txt"
test "$before" = "$(store_rows)"
run mut_count 04_run_mutcounts/mutcount_1.yaml
echo "==> STUB DATA: the timecourse and step-06 fits below are fitted to fixture profiles"
run timecourse 05_probe_tc_kinetics/config.yaml
run timecourse 05_probe_tc_kinetics/config_profiled.yaml
echo "==> nerd run timecourse --dry-run (every group is now a cache hit)"
$nerd_cmd --quiet run timecourse 05_probe_tc_kinetics/config.yaml --dry-run | sed 's/^/    /'
run tempgrad 06_probe_tempgrad_fit/config.yaml

# Every run wrote to the demo project's store files and output directory.
test -f .nerd/inputs.sqlite
test -f .nerd/results/demo123.sqlite
test -d outputs/01_create_samples/create
echo "==> nerd db check"
$nerd_cmd --quiet db check | sed 's/^/    /'
echo "==> nerd status"
$nerd_cmd --quiet status
echo "==> nerd export timecourse"
$nerd_cmd --quiet export timecourse --all -o "$work/timecourse.csv" > /dev/null
echo "    $(($(wc -l < "$work/timecourse.csv") - 1)) rows"
echo "Demo completed in $work/demo"
